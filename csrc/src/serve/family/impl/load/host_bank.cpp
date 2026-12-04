#include "family/impl/load/host_bank.h"
#include "family/impl/load/host_decode.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "core/numa.h"

#include "api/ops/cpu_expert_compute.h"
#include "api/ops/expert_slot_cache.h"
#include "ops/linear/ggml/ggml_host_decode.h"
#include "ops/linear/ggml/ggml_repack.h"
#include "core/device.h"

#include <string>
#include <unordered_map>
#include <mutex>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <variant>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <future>
#include <thread>

#include <sys/mman.h>
#if defined(__linux__) && __has_include(<numa.h>) && __has_include(<numaif.h>)
#define SINFER_HOST_BANK_NUMA 1
#include <numa.h>
#include <numaif.h>
#endif

namespace sinfer::family {

namespace {

/// Bytes an object occupies once assembled, however it is stored.
std::size_t object_bytes(const HostObjectPlan& plan) {
    if (plan.q8_rows != 0) { return static_cast<std::size_t>(plan.q8_stored_bytes); }
    if (plan.q4_rows != 0) {
        // Requantised on the way in: the object is the Q4 planes, whatever it came from.
        return ops::q4_bank_planes(plan.q4_rows, plan.q4_k).total_bytes;
    }
    if (plan.q5_rows != 0) { return ops::q5_bank_planes(plan.q5_rows, plan.q5_k).total_bytes; }
    if (plan.decode_rows != 0) {
        // Decoded on the way in: the object is the W8 planes, not the blocks it came from.
        return static_cast<std::size_t>(plan.decode_rows) * plan.decode_k +
               static_cast<std::size_t>(plan.decode_rows) * (plan.decode_k / 32) * 2;
    }
    if (!plan.parts.empty()) {
        std::size_t total = 0;
        for (const auto& part : plan.parts) { total += part.size(); }
        return total;
    }
    return plan.payload.size();
}

// Opt-in (SUROGATE_SERVE_SHARED_HOST_FILES=1): the copy is removed by the last engine that stops cleanly, so an
// engine that is killed can leave it in the tmpfs directory (RAM) until it is removed by hand or the host restarts.
bool shared_host_files_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("SUROGATE_SERVE_SHARED_HOST_FILES");
        return raw != nullptr && std::string_view(raw) == "1";
    }();
    return enabled;
}

// One shared copy per host of a plain object read as it lies in a file (HostObjectPlan::shared_file:
// the artifact itself or an external file it serves from). The copy is a tmpfs file named after the source file's identity
// (device, inode, size, mtime) and the stretch; a creation lock serialises making it, so two
// processes starting together make one copy, and a copy appears under its name only once it is
// complete. Every process mapping it holds a shared flock on it for as long as it does, which is
// what tells the last one out that it may remove it.
std::string shared_host_dir() {
    const char* raw = std::getenv("SUROGATE_SERVE_SHARED_HOST_DIR");
    return raw != nullptr && *raw != '\0' ? std::string(raw) : std::string("/dev/shm");
}

// The creation lock: this user's own lock file only (another user's file could be held forever), waited for at most
// ten minutes (the first engine's copy of a 20 GB table takes about a minute); -1 means fall back to a private copy.
int lock_exclusive(const std::string& path) {
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) { return -1; }
    struct stat held {};
    if (::fstat(fd, &held) != 0 || !S_ISREG(held.st_mode) || held.st_uid != ::geteuid() ||
        (held.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        ::close(fd);
        errno = EPERM;
        return -1;
    }
    for (int waited_ms = 0; ::flock(fd, LOCK_EX | LOCK_NB) != 0; waited_ms += 100) {
        if (errno != EWOULDBLOCK || waited_ms >= 600000) {
            ::close(fd);
            return -1;
        }
        ::usleep(100000);
    }
    return fd;
}

void unlock(int fd) {
    if (fd < 0) { return; }
    (void)::flock(fd, LOCK_UN);
    ::close(fd);
}

// Under the creation lock: drop this process's hold on the copy, and remove the copy when no
// other process holds it (the name may since name a newer copy, which is left alone).
void release_shared_copy(int fd, const std::string& path, const std::string& lock_path) {
    if (fd < 0) { return; }
    const int lock = lock_exclusive(lock_path);
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
        struct stat held {};
        struct stat named {};
        if (::fstat(fd, &held) == 0 && ::stat(path.c_str(), &named) == 0 &&
            held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
            (void)::unlink(path.c_str());
        }
    }
    ::close(fd);
    unlock(lock);
}

// Copies of crashed creators (`<base>.<pid>.tmp` whose pid is gone), under the creation lock.
void remove_stale_partials(const std::string& dir, const std::string& stem) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with(stem + ".") || !name.ends_with(".tmp")) { continue; }
        const std::string middle = name.substr(stem.size() + 1, name.size() - stem.size() - 5);
        char* end = nullptr;
        const long pid = std::strtol(middle.c_str(), &end, 10);
        if (end == middle.c_str() || *end != '\0' || pid <= 0) { continue; }
        if (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) {
            (void)::unlink(entry.path().c_str());
        }
    }
}

void copy_threaded(std::byte* destination, const std::byte* source, std::size_t bytes) {
    const std::size_t workers = 16;
    const std::size_t chunk   = (bytes + workers - 1) / workers;
    std::vector<std::jthread> threads;
    threads.reserve(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        const std::size_t begin = w * chunk;
        if (begin >= bytes) { break; }
        const std::size_t count = std::min(chunk, bytes - begin);
        threads.emplace_back([=] { std::memcpy(destination + begin, source + begin, count); });
    }
}

bool map_shared_file(const HostObjectPlan& source, HostObject& object) {
    const bool plain = source.parts.empty() && source.q4_rows == 0 && source.q5_rows == 0 &&
                       source.decode_rows == 0 && source.q8_rows == 0 && !source.generic_decode &&
                       source.row_scales.empty() && source.swap_half_rows == 0;
    if (source.shared_file.empty() || !plain || !shared_host_files_enabled()) { return false; }
    const auto refuse = [&](const std::string& why) {
        std::fprintf(stderr, "host bank: %s is copied into this process's own pinned memory: %s\n",
                     source.name.c_str(), why.c_str());
        return false;
    };
    if (source.payload.size() != object.bytes) { return refuse("its mapping is not one run"); }
    struct stat file {};
    if (::stat(source.shared_file.c_str(), &file) != 0) {
        return refuse("cannot stat " + source.shared_file + ": " + std::strerror(errno));
    }
    // FNV-1a over what identifies these bytes on this host.
    std::uint64_t key = 1469598103934665603ULL;
    for (const std::uint64_t part :
         {static_cast<std::uint64_t>(file.st_dev), static_cast<std::uint64_t>(file.st_ino),
          static_cast<std::uint64_t>(file.st_size), static_cast<std::uint64_t>(file.st_mtim.tv_sec),
          static_cast<std::uint64_t>(file.st_mtim.tv_nsec), source.shared_file_offset,
          static_cast<std::uint64_t>(object.bytes)}) {
        for (int byte = 0; byte < 8; ++byte) {
            key ^= (part >> (8 * byte)) & 0xFFU;
            key *= 1099511628211ULL;
        }
    }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(key));
    const std::string dir       = shared_host_dir();
    const std::string stem      = "surogate-host-" + std::string(hex);
    const std::string path      = dir + "/" + stem + ".bin";
    const std::string lock_path = dir + "/" + stem + ".lock";

    const int lock = lock_exclusive(lock_path);
    if (lock < 0) { return refuse("cannot lock " + lock_path + ": " + std::strerror(errno)); }
    remove_stale_partials(dir, stem);
    bool created = false;
    int fd       = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd >= 0) {
        // Only a copy this user made is trusted (the directory is usually shared by every user of
        // the host): a regular file of ours that nobody else can write, of the object's size.
        struct stat existing {};
        if (::fstat(fd, &existing) != 0 || !S_ISREG(existing.st_mode) || existing.st_uid != ::geteuid() ||
            (existing.st_mode & (S_IWGRP | S_IWOTH)) != 0 ||
            static_cast<std::size_t>(existing.st_size) != object.bytes) {
            ::close(fd);
            unlock(lock);
            return refuse(path + " exists but is not this user's copy of the object");
        }
    }
    void* mem = MAP_FAILED;
    if (fd < 0) {
        struct statvfs space {};
        if (::statvfs(dir.c_str(), &space) != 0 ||
            static_cast<std::uint64_t>(space.f_bavail) * space.f_frsize < object.bytes + (1ULL << 30)) {
            unlock(lock);
            return refuse(dir + " has no room for a " + std::to_string(object.bytes >> 30) + " GiB copy");
        }
        const std::string partial = dir + "/" + stem + "." + std::to_string(::getpid()) + ".tmp";
        fd = ::open(partial.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        // Allocated up front: a tmpfs that fills up during the copy would otherwise raise SIGBUS in the copy.
        int allocated = fd < 0 ? errno : ::posix_fallocate(fd, 0, static_cast<off_t>(object.bytes));
        if (allocated != 0) {
            const std::string why = std::strerror(allocated);
            if (fd >= 0) { ::close(fd); }
            (void)::unlink(partial.c_str());
            unlock(lock);
            return refuse("cannot create " + partial + ": " + why);
        }
        mem = ::mmap(nullptr, object.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) {
            ::close(fd);
            (void)::unlink(partial.c_str());
            unlock(lock);
            return refuse(std::string("mmap of the new copy: ") + std::strerror(errno));
        }
        copy_threaded(static_cast<std::byte*>(mem), source.payload.data(), object.bytes);
        if (::rename(partial.c_str(), path.c_str()) != 0) {
            const std::string why = std::strerror(errno);
            (void)::munmap(mem, object.bytes);
            ::close(fd);
            (void)::unlink(partial.c_str());
            unlock(lock);
            return refuse("cannot publish " + path + ": " + why);
        }
        created = true;
        // The file's own pages served the copy; the cache may give them back.
        const int source_fd = ::open(source.shared_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (source_fd >= 0) {
            (void)::posix_fadvise(source_fd, static_cast<off_t>(source.shared_file_offset),
                                  static_cast<off_t>(object.bytes), POSIX_FADV_DONTNEED);
            ::close(source_fd);
        }
    }
    // Held before the creation lock is let go, so a process on its way out cannot remove the
    // copy between this open and this hold.
    (void)::flock(fd, LOCK_SH);
    unlock(lock);
    if (mem == MAP_FAILED) {
        mem = ::mmap(nullptr, object.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) {
            const std::string why = std::strerror(errno);
            release_shared_copy(fd, path, lock_path);
            return refuse("mmap of " + path + ": " + why);
        }
    }
    const auto give_back = [&](bool registered) {
        if (registered) { (void)cudaHostUnregister(mem); }
        (void)::munmap(mem, object.bytes);
        release_shared_copy(fd, path, lock_path);
        return false;
    };
    if (cudaHostRegister(mem, object.bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) !=
        cudaSuccess) {
        const cudaError_t error = cudaGetLastError();
        give_back(false);
        return refuse(std::string("cudaHostRegister of ") + path + ": " + cudaGetErrorString(error));
    }
    // A copy made by another process from another file under the same identity would serve
    // every lookup wrongly; its ends must be the bytes this artifact maps.
    const std::size_t probe = std::min<std::size_t>(object.bytes, 1U << 20);
    const auto* bytes       = static_cast<const std::byte*>(mem);
    if (std::memcmp(bytes, source.payload.data(), probe) != 0 ||
        std::memcmp(bytes + object.bytes - probe, source.payload.data() + object.bytes - probe,
                    probe) != 0) {
        give_back(true);
        return refuse(path + " does not hold the bytes the artifact maps");
    }
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, mem, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        give_back(true);
        return refuse("no device pointer for " + path);
    }
    object.host        = mem;
    object.device      = mapped;
    object.registered  = true;
    object.file_mapped = true;
    object.shared_fd   = fd;
    object.shared_path = path;
    object.shared_lock = lock_path;
    std::fprintf(stderr, "host bank: %s shared through %s (%.2f GiB, %s)\n", source.name.c_str(),
                 path.c_str(), static_cast<double>(object.bytes) / static_cast<double>(1ULL << 30),
                 created ? "made the copy" : "attached to the host's copy");
    return true;
}

} // namespace


std::size_t HostBankPlan::total_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& object : objects) { total += object_bytes(object); }
    return total;
}

// Delegation makes the bank destructor run if filling a later object throws.
HostBank::HostBank(const HostBankPlan& plan) : HostBank() {
    objects_.reserve(plan.objects.size());
    // The bank is filled object by object, and each one is a whole layer's routed experts, so
    // the byte count moves in steps a reader can see. Reported before the first copy as well,
    // so the phase appears the moment it starts rather than when its first layer lands.
    const std::uint64_t planned = plan.total_bytes();
    const auto report = [&](std::uint64_t done) {
        if (plan.progress.callback) { plan.progress.callback("expert bank", done, planned); }
    };
    report(0);
    for (const auto& source : plan.objects) {
        if (source.decode_rows != 0 && (source.decode_rows < 0 || source.decode_k <= 0 || source.decode_k % 32 != 0)) {
            throw std::invalid_argument("host bank object " + source.name +
                                        " requires positive rows and a decode width divisible by 32");
        }
        const bool q4 = source.q4_rows > 0;
        const bool q5 = source.q5_rows > 0;
        const ops::Q4BankPlanes q4_planes =
            q4 ? ops::q4_bank_planes(source.q4_rows, source.q4_k) : ops::Q4BankPlanes{};
        const ops::Q5BankPlanes q5_planes =
            q5 ? ops::q5_bank_planes(source.q5_rows, source.q5_k) : ops::Q5BankPlanes{};
        // Own each allocation before starting work so worker errors release this
        // object as well as the ones filled earlier in the same load.
        objects_.emplace_back(source.handle.index, HostObject{});
        HostObject& object = objects_.back().second;
        object.planes = q4 ? BankPlanes::Q4 : q5 ? BankPlanes::Q5
                           : source.decode_rows != 0 ? BankPlanes::W8 : BankPlanes::Native;
        object.bytes = q4 ? q4_planes.total_bytes : object_bytes(source);
        object.name  = source.name;
        if (object.bytes == 0 || (source.payload.empty() && source.parts.empty())) {
            throw std::invalid_argument("host bank object " + source.name + " is empty");
        }
        // Every host expert thread reads every expert, so the bank belongs across the nodes
        // rather than on one of them (core/numa.h). The policy has to be in place before the
        // pages exist: pinned pages cannot be moved afterwards.
        //
        // Allocation is mmap -> mbind(interleave) -> first-touch from many threads ->
        // cudaHostRegister. cudaHostAlloc pins at 1.8 GB/s and does not parallelise (measured:
        // 4 concurrent allocations take exactly as long as one — the kernel serialises them);
        // faulting the pages from 16 threads and registering the populated region runs at
        // ~10 GB/s. mbind is used rather than the caller's set_mempolicy scope because the
        // touch workers' faults, not this thread's, place the pages. cudaHostAlloc stays as
        // the fallback when any step refuses.
        object.host = nullptr;
        if (map_shared_file(source, object)) {
            total_bytes_ += object.bytes;
            report(total_bytes_);
            continue;
        }
        {
            void* mem = ::mmap(nullptr, object.bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem != MAP_FAILED) {
                const auto unmap = [bytes = object.bytes](void* pointer) { (void)::munmap(pointer, bytes); };
                std::unique_ptr<void, decltype(unmap)> mapping(mem, unmap);
#if defined(SINFER_HOST_BANK_NUMA)
                if (numa_available() >= 0 && numa_num_configured_nodes() > 1) {
                    (void)::mbind(mem, object.bytes, MPOL_INTERLEAVE, numa_all_nodes_ptr->maskp,
                                  numa_all_nodes_ptr->size + 1, 0);
                }
#endif
                {
                    const std::size_t touch_workers = std::max<std::size_t>(
                        16, std::thread::hardware_concurrency() / 2);
                    std::vector<std::jthread> touchers;
                    touchers.reserve(touch_workers);
                    const std::size_t chunk =
                        (object.bytes + touch_workers - 1) / touch_workers;
                    for (std::size_t w = 0; w < touch_workers; ++w) {
                        const std::size_t begin = w * chunk;
                        if (begin >= object.bytes) { break; }
                        const std::size_t count = std::min(chunk, object.bytes - begin);
                        touchers.emplace_back([mem, begin, count] {
                            std::memset(static_cast<std::byte*>(mem) + begin, 0, count);
                        });
                    }
                    for (auto& toucher : touchers) { toucher.join(); }
                }
                if (cudaHostRegister(mem, object.bytes,
                                     cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                    cudaSuccess) {
                    object.host       = mem;
                    object.registered = true;
                    (void)mapping.release();
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        if (object.host == nullptr) {
            const ScopedMemoryPolicy placement = ScopedMemoryPolicy::interleaved();
            CUDA_CHECK(cudaHostAlloc(&object.host, object.bytes,
                                     cudaHostAllocMapped | cudaHostAllocPortable));
        }
        void* device = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&device, object.host, 0));
        object.device = device;
        // Bank construction consumes each source run sequentially. Advise every
        // run, including GGUF objects assembled from several mapped tensors.
        const long page_size = sysconf(_SC_PAGESIZE);
        const auto advise = [&](std::span<const std::byte> payload) {
            if (payload.empty() || page_size <= 0) { return; }
            const auto address = reinterpret_cast<std::uintptr_t>(payload.data());
            const auto page = static_cast<std::uintptr_t>(page_size);
            const std::uintptr_t start = address - address % page;
            const std::size_t length = payload.size() + static_cast<std::size_t>(address - start);
            (void)madvise(reinterpret_cast<void*>(start), length, MADV_SEQUENTIAL);
            (void)madvise(reinterpret_cast<void*>(start), length, MADV_WILLNEED);
        };
        if (source.parts.empty()) { advise(source.payload); }
        else {
            for (const auto part : source.parts) { advise(part); }
        }
        std::vector<std::jthread> threads;
        if (source.q8_rows != 0) {
            // The loader rearranges this object on the way to the card, so the bank has to hold
            // what the card would have held, not what the file holds. It runs the loader's own
            // kernel to get there: the stored blocks go up into scratch, the kernel writes the
            // planes into a second scratch, and the planes come back into pinned memory. Two
            // transient device buffers the size of one object, freed before the next.
            std::vector<std::span<const std::byte>> stretches = source.parts;
            if (stretches.empty()) { stretches.push_back(source.payload); }
            std::size_t source_bytes = 0;
            for (const auto& part : stretches) { source_bytes += part.size(); }

            void* blocks = nullptr;
            void* planes = nullptr;
            std::int32_t* group_map = nullptr;
            CUDA_CHECK(cudaMalloc(&blocks, source_bytes));
            CUDA_CHECK(cudaMalloc(&planes, object.bytes));
            std::size_t at = 0;
            for (const auto& part : stretches) {
                CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(blocks) + at, part.data(),
                                      part.size(), cudaMemcpyHostToDevice));
                at += part.size();
            }
            if (!source.q8_group_map.empty()) {
                CUDA_CHECK(cudaMalloc(&group_map,
                                      source.q8_group_map.size() * sizeof(std::int32_t)));
                CUDA_CHECK(cudaMemcpy(group_map, source.q8_group_map.data(),
                                      source.q8_group_map.size() * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice));
            }
            ops::detail::ggml::q8_0_to_w8_rowsplit_launch(blocks, planes, source.q8_rows,
                                                          source.q8_columns, object.bytes,
                                                          group_map, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(object.host, planes, object.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(blocks));
            CUDA_CHECK(cudaFree(planes));
            if (group_map != nullptr) { CUDA_CHECK(cudaFree(group_map)); }
        } else if (source.generic_decode) {
            const auto rows = source.decode_rows;
            const auto k = source.decode_k;
            auto* codes = static_cast<std::int8_t*>(object.host);
            auto* scales = reinterpret_cast<std::uint16_t*>(
                static_cast<std::byte*>(object.host) + rows * k);
            const auto workers = std::max(1U, std::min(32U, std::thread::hardware_concurrency()));
            const auto chunk = (rows + workers - 1) / workers;
            std::vector<std::future<void>> jobs;
            for (unsigned worker = 0; worker < workers && worker * chunk < rows; ++worker) {
                jobs.push_back(std::async(std::launch::async, [&, worker] {
                    std::vector<float> values(k);
                    std::vector<std::int8_t> row_codes(k);
                    std::vector<std::uint16_t> row_scales(k / 32);
                    for (auto row = worker * chunk; row < std::min(rows, (worker + 1) * chunk); ++row) {
                        decode_host_row(source, row, values.data());
                        quantize_host_row(values.data(), k, row_codes.data(), row_scales.data());
                        if (q4) {
                            auto* base = static_cast<std::byte*>(object.host);
                            ops::requantise_w8_expert_groups_to_q4(
                                row_codes.data(), row_scales.data(), k / 32,
                                reinterpret_cast<std::uint8_t*>(base) + row * (k / 2),
                                reinterpret_cast<std::uint16_t*>(base + q4_planes.scales_offset) + row * (k / 32),
                                reinterpret_cast<std::uint16_t*>(base + q4_planes.mins_offset) + row * (k / 32));
                        } else {
                            std::copy(row_codes.begin(), row_codes.end(), codes + row * k);
                            std::copy(row_scales.begin(), row_scales.end(), scales + row * (k / 32));
                        }
                    }
                }));
            }
            for (auto& job : jobs) { job.get(); }
        } else if (source.decode_rows != 0) {
            // Decode while copying. The blocks arrive as stretches of the GGUF in row order,
            // each a whole number of rows; a worker owns a contiguous row range and walks the
            // stretches to find its rows. The planes it writes are the ones a converted
            // artifact stores, so nothing downstream learns the bank was decoded here.
            const std::int64_t rows   = source.decode_rows;
            const std::int32_t k      = source.decode_k;
            const std::int64_t row_in = ops::ggml_row_bytes(source.decode_type, k);
            if (row_in <= 0) {
                throw std::invalid_argument("host bank object " + source.name +
                                            " is not a block format this build decodes");
            }
            std::vector<std::span<const std::byte>> stretches = source.parts;
            if (stretches.empty()) { stretches.push_back(source.payload); }
            // Row r begins at byte r * row_in of the concatenation; a stretch that is not a
            // whole number of rows would let a row straddle two, which no source produces.
            std::vector<std::int64_t> first_row;
            first_row.reserve(stretches.size() + 1);
            std::int64_t running = 0;
            for (const auto& part : stretches) {
                if (part.size() % static_cast<std::size_t>(row_in) != 0) {
                    throw std::logic_error("host bank object " + source.name +
                                           " has a run that is not whole rows");
                }
                first_row.push_back(running);
                running += static_cast<std::int64_t>(part.size() / static_cast<std::size_t>(row_in));
            }
            first_row.push_back(running);
            if (running != rows) {
                throw std::logic_error("host bank object " + source.name +
                                       " has " + std::to_string(running) + " rows, expected " +
                                       std::to_string(rows));
            }
            // Straight to W8 planes, or -- when the bank is the Q4 one -- through a row of W8
            // scratch into the packed nibble planes, so a GGUF's blocks reach Q4G32AM by the
            // same two steps a converted artifact's W8 does, one row at a time.
            auto* codes  = reinterpret_cast<std::int8_t*>(object.host);
            auto* scales = reinterpret_cast<std::uint16_t*>(static_cast<std::byte*>(object.host) +
                                                            static_cast<std::size_t>(rows) * k);
            auto* q4_dst        = static_cast<std::byte*>(object.host);
            auto* q4_dst_codes  = reinterpret_cast<std::uint8_t*>(q4_dst);
            auto* q4_dst_scales = reinterpret_cast<std::uint16_t*>(q4_dst + q4_planes.scales_offset);
            auto* q4_dst_mins   = reinterpret_cast<std::uint16_t*>(q4_dst + q4_planes.mins_offset);
            auto* q5_dst_codes  = reinterpret_cast<std::uint8_t*>(q4_dst);
            auto* q5_dst_scales = reinterpret_cast<std::uint16_t*>(q4_dst + q5_planes.scales_offset);
            auto* q5_dst_mins   = reinterpret_cast<std::uint16_t*>(q4_dst + q5_planes.mins_offset);
            const std::size_t workers = std::max<std::size_t>(16, std::thread::hardware_concurrency());
            const std::int64_t chunk  = (rows + static_cast<std::int64_t>(workers) - 1) /
                                       static_cast<std::int64_t>(workers);
            std::vector<std::future<void>> jobs;
            jobs.reserve(workers);
            for (std::size_t w = 0; w < workers; ++w) {
                const std::int64_t begin = static_cast<std::int64_t>(w) * chunk;
                if (begin >= rows) { break; }
                const std::int64_t end = std::min(rows, begin + chunk);
                jobs.push_back(std::async(std::launch::async, [=, &source] {
                    std::vector<std::int8_t> row_codes(q4 ? static_cast<std::size_t>(k) : 0);
                    std::vector<std::uint16_t> row_scales(q4 ? static_cast<std::size_t>(k / 32) : 0);
                    std::size_t part = 0;
                    while (part + 1 < first_row.size() && first_row[part + 1] <= begin) { ++part; }
                    for (std::int64_t r = begin; r < end; ++r) {
                        while (first_row[part + 1] <= r) { ++part; }
                        const std::byte* blocks =
                            stretches[part].data() +
                            static_cast<std::size_t>(r - first_row[part]) * static_cast<std::size_t>(row_in);
                        const std::int64_t group0 = r * (k / 32);
                        // A 5-bit affine source goes to Q5G32AM directly and exactly, and only
                        // such a source is ever marked for it.
                        if (q5) {
                            if (!ops::ggml_row_to_q5g32am(source.decode_type, blocks, k,
                                                          q5_dst_codes + group0 * ops::kQ5GroupBytes,
                                                          q5_dst_scales + group0,
                                                          q5_dst_mins + group0)) {
                                throw std::runtime_error("host bank object " + source.name +
                                                         " is not a 5-bit affine type");
                            }
                            continue;
                        }
                        // A 4-bit affine source goes to Q4G32AM directly and exactly; anything
                        // wider takes the W8 row and the affine refit (a requantisation).
                        if (q4 && ops::ggml_row_to_q4g32am(source.decode_type, blocks, k,
                                                           q4_dst_codes + group0 * 16,
                                                           q4_dst_scales + group0,
                                                           q4_dst_mins + group0)) {
                            continue;
                        }
                        std::int8_t* out_codes    = q4 ? row_codes.data() : codes + r * k;
                        std::uint16_t* out_scales = q4 ? row_scales.data() : scales + r * (k / 32);
                        if (!ops::ggml_decode_row_w8(source.decode_type, blocks, k, out_codes,
                                                     out_scales)) {
                            throw std::runtime_error("host bank object " + source.name +
                                                     " failed to decode a row");
                        }
                        if (q4) {
                            ops::requantise_w8_expert_groups_to_q4(
                                out_codes, out_scales, k / 32, q4_dst_codes + group0 * 16,
                                q4_dst_scales + group0, q4_dst_mins + group0);
                        }
                    }
                }));
            }
            for (auto& job : jobs) { job.get(); }
        } else if (q4) {
            // Requantise while copying: every worker owns a contiguous group range of the
            // parallel (row, k-group) order, reading the W8 codes and scales planes and
            // writing the packed nibbles plus the FP16 scale/min planes.
            const auto* src_codes = reinterpret_cast<const std::int8_t*>(source.payload.data());
            const auto* src_scales = reinterpret_cast<const std::uint16_t*>(
                source.payload.data() + source.q4_w8_scale_offset);
            auto* dst        = static_cast<std::byte*>(object.host);
            auto* dst_codes  = reinterpret_cast<std::uint8_t*>(dst);
            auto* dst_scales = reinterpret_cast<std::uint16_t*>(dst + q4_planes.scales_offset);
            auto* dst_mins   = reinterpret_cast<std::uint16_t*>(dst + q4_planes.mins_offset);
            const auto groups = static_cast<std::int64_t>(q4_planes.groups);
            const std::size_t workers =
                std::max<std::size_t>(16, std::thread::hardware_concurrency() / 2);
            const std::int64_t chunk = (groups + static_cast<std::int64_t>(workers) - 1) /
                                       static_cast<std::int64_t>(workers);
            for (std::size_t w = 0; w < workers; ++w) {
                const std::int64_t begin = static_cast<std::int64_t>(w) * chunk;
                if (begin >= groups) { break; }
                const std::int64_t count = std::min(chunk, groups - begin);
                threads.emplace_back([=] {
                    ops::requantise_w8_expert_groups_to_q4(
                        src_codes + begin * 32, src_scales + begin, count, dst_codes + begin * 16,
                        dst_scales + begin, dst_mins + begin);
                });
            }
        } else if (!source.parts.empty()) {
            // Read in place: the bytes are stretches of the GGUF, so the copy walks them in
            // order. One worker per part keeps the same threaded fill; the parts of a fused
            // expert are large and few, not scattered singletons.
            std::size_t offset = 0;
            for (const std::span<const std::byte>& part : source.parts) {
                threads.emplace_back([dst = static_cast<std::byte*>(object.host) + offset, part] {
                    std::memcpy(dst, part.data(), part.size());
                });
                offset += part.size();
                if (threads.size() >= 32) {
                    for (auto& thread : threads) { thread.join(); }
                    threads.clear();
                }
            }
        } else {
            const std::size_t workers = 16;
            const std::size_t chunk   = (object.bytes + workers - 1) / workers;
            for (std::size_t w = 0; w < workers; ++w) {
                const std::size_t begin = w * chunk;
                if (begin >= object.bytes) { break; }
                const std::size_t count = std::min(chunk, object.bytes - begin);
                threads.emplace_back([&, begin, count] {
                    std::memcpy(static_cast<std::byte*>(object.host) + begin,
                                source.payload.data() + begin, count);
                });
            }
        }
        for (auto& thread : threads) { thread.join(); }
        total_bytes_ += object.bytes;
        report(total_bytes_);
    }
    report(planned);
}

HostBank::~HostBank() {
    for (auto& [index, object] : objects_) {
        if (object.host == nullptr) { continue; }
        if (object.registered) {
            (void)cudaHostUnregister(object.host);
            (void)::munmap(object.host, object.bytes);
            if (object.file_mapped) {
                release_shared_copy(object.shared_fd, object.shared_path, object.shared_lock);
            }
        } else {
            (void)cudaFreeHost(object.host);
        }
    }
}

const HostObject& HostBank::object(artifact::ObjectHandle handle) const {
    if (const HostObject* found = find(handle); found != nullptr) { return *found; }
    throw std::out_of_range("host bank has no object for this handle");
}

const HostObject* HostBank::find(artifact::ObjectHandle handle) const noexcept {
    for (const auto& [index, object] : objects_) {
        if (index == handle.index) { return &object; }
    }
    return nullptr;
}


std::shared_ptr<HostBank> HostBank::shared(const HostBankPlan& plan) {
    // The mutex guards only the map. Construction — pinning tens of GB and requantising the
    // planes — happens outside it, through a per-key future: callers with the same key share
    // one build, callers with different keys (the pipeline's stages, one bank per layer range)
    // build concurrently. Holding the lock across construction serialised the stages' bank
    // builds and was most of the 8-card startup.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<HostBank>> banks;
    static std::unordered_map<std::string, std::shared_future<std::shared_ptr<HostBank>>> building;
    std::string key;
    for (const auto& source : plan.objects) {
        key += std::to_string(source.artifact_instance);
        key += ':';
        key += source.name;
        key += ':';
        key += std::to_string(source.payload.size());
        if (source.q4_rows > 0) { key += ":q4"; }
        if (source.q5_rows > 0) { key += ":q5"; }
        key += ":decode=" + std::to_string(source.decode_rows) + ":q8=" +
               std::to_string(source.q8_rows);
        key += ';';
    }
    std::shared_future<std::shared_ptr<HostBank>> pending;
    std::promise<std::shared_ptr<HostBank>> promise;
    bool builder = false;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto found = banks.find(key); found != banks.end()) {
            if (auto live = found->second.lock()) { return live; }
        }
        if (auto found = building.find(key); found != building.end()) {
            pending = found->second;
        } else {
            pending       = promise.get_future().share();
            building[key] = pending;
            builder       = true;
        }
    }
    if (!builder) {
        auto bank = pending.get();
        if (bank != nullptr) { return bank; }
        // The builder failed; fall through and try to build it ourselves.
        return HostBank::shared(plan);
    }
    std::shared_ptr<HostBank> bank;
    try {
        bank = std::make_shared<HostBank>(plan);
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            building.erase(key);
        }
        promise.set_value(nullptr); // waiters retry rather than inherit our exception
        throw;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        banks[key] = bank;
        building.erase(key);
    }
    promise.set_value(bank);
    return bank;
}

// -------------------------------------------------------------------------------------------
// Binding an object into the bank instead of onto the device
// -------------------------------------------------------------------------------------------

HostBankPlan collect_host_bank(artifact::Binder& binder, const artifact::MaterializationPlan& plan,
                               LoadProgress progress) {
    HostBankPlan out;
    out.progress = std::move(progress);
    out.objects.reserve(plan.bank_objects.size());
    for (const artifact::BankMaterialization& banked : plan.bank_objects) {
        const auto* tensor =
            std::get_if<artifact::TensorDescriptor>(&binder.descriptor(banked.object));
        if (tensor == nullptr) {
            throw artifact::ArtifactError("a resource cannot be banked in host memory");
        }
        HostObjectPlan object = host_plan(binder, banked.object, std::string(tensor->name));
        if (tensor->transform == artifact::PayloadTransform::Q8ToW8RowSplit) {
            object.q8_rows          = static_cast<std::int32_t>(tensor->shape.at(0));
            object.q8_columns       = static_cast<std::int32_t>(tensor->shape.at(1));
            object.q8_stored_bytes  = tensor->bytes;
            object.q8_group_map     = tensor->group_map;
        }
        out.objects.push_back(std::move(object));
    }
    return out;
}

void HostBank::attach(artifact::MaterializedArtifact& backing) const {
    for (const auto& [index, object] : objects_) {
        backing.attach_host_object(artifact::ObjectHandle{index}, object.device);
    }
}

void HostBank::detach(artifact::MaterializedArtifact& backing) const {
    for (const auto& [index, object] : objects_) { backing.detach_host_object(artifact::ObjectHandle{index}); }
}

HostObjectPlan host_plan(artifact::Binder& binder, artifact::ObjectHandle handle,
                         const std::string& name) {
    const auto runs = binder.runs(handle);
    HostObjectPlan plan{handle, {}, name};
    plan.artifact_instance = binder.reader().instance_id();
    plan.source_tensor = std::get<artifact::TensorDescriptor>(binder.descriptor(handle));
    if (runs.size() == 1) {
        plan.payload = binder.payload(handle).data;
        return plan;
    }
    plan.parts.reserve(runs.size());
    for (const artifact::PayloadRun& run : runs) { plan.parts.push_back(binder.run_span(run)); }
    return plan;
}

artifact::ObjectHandle host_tensor(artifact::Binder& binder, HostBankPlan& bank,
                                   const std::string& name, artifact::NumericFormat format,
                                   std::initializer_list<std::uint64_t> shape) {
    const artifact::ObjectHandle handle =
        artifact::bind_tensor(binder, name, format, shape, artifact::TensorPlacement::ValidateOnly);
    bank.objects.push_back(host_plan(binder, handle, name));
    return handle;
}

artifact::LinearBinding host_linear(artifact::Binder& binder, HostBankPlan& bank,
                                    const std::string& name, std::int32_t rows,
                                    std::int32_t columns) {
    const artifact::LinearBinding binding =
        artifact::bind_linear(binder, name, rows, columns, artifact::TensorPlacement::ValidateOnly);
    bank.objects.push_back(host_plan(binder, binding.object, name));
    return binding;
}

// -------------------------------------------------------------------------------------------
// Reading the bank from a kernel
// -------------------------------------------------------------------------------------------

Weight host_ggml_weight(const HostObject& object, artifact::NumericFormat format, std::int32_t rows,
                        std::int32_t columns) {
    const auto values = static_cast<std::int32_t>(artifact::ggml_block_values(format));
    if (columns % values != 0) {
        throw std::logic_error("host bank object " + object.name +
                               " has a width that is not a whole number of blocks");
    }
    const auto* bytes = static_cast<const std::byte*>(object.device);
    Weight out{};
    out.payload       = bytes;
    out.payload_bytes = object.bytes;
    out.qtype         = artifact::qtype_for(format);
    out.layout        = QuantLayout::GgmlBlocks;
    out.qdata         = bytes;
    // A GGML block carries its own scale, so there is no separate plane and no padding: the
    // stored width is the logical width.
    out.scales          = nullptr;
    out.group_size      = static_cast<std::uint32_t>(values);
    out.group           = values;
    out.scale_dtype     = DType::FP16;
    out.ndim            = 2;
    out.n               = rows;
    out.k               = columns;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.shape[2]        = 1;
    out.shape[3]        = 1;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    out.padded_shape[2] = 1;
    out.padded_shape[3] = 1;
    return out;
}

Weight host_w8_weight(const HostObject& object, std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const artifact::RowSplitGeometry geometry =
        artifact::row_split_geometry(artifact::NumericFormat::W8G32_F16S, shape);
    const bool compact = object.planes == BankPlanes::W8;
    const auto compact_bytes = static_cast<std::uint64_t>(rows) * columns * 34 / 32;
    if ((compact ? compact_bytes : geometry.encoded_bytes) != object.bytes) {
        throw std::logic_error("host bank object " + object.name + " has an unexpected size");
    }
    const auto* bytes = static_cast<const std::byte*>(object.device);
    Weight out{};
    out.payload          = bytes;
    out.payload_bytes    = object.bytes;
    out.high_plane_bytes = geometry.high_plane_bytes;
    out.qtype            = QType::W8G32_F16S;
    out.layout           = QuantLayout::RowSplit;
    out.group_size       = static_cast<std::uint32_t>(geometry.group_size);
    out.qdata            = bytes;
    out.qhigh            = nullptr;
    out.scales           = bytes + (compact ? static_cast<std::size_t>(rows) * columns : geometry.scale_plane_offset);
    out.n                = rows;
    out.k                = columns;
    out.group            = static_cast<std::int32_t>(geometry.group_size);
    out.scale_dtype      = DType::FP16;
    out.ndim             = 2;
    out.shape[0]         = rows;
    out.shape[1]         = columns;
    out.padded_shape[0]  = rows;
    out.padded_shape[1]  = compact ? columns : static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

Weight host_q4_weight(const HostObject& object, std::int32_t rows, std::int32_t columns) {
    Weight out{};
    out.payload         = static_cast<const std::byte*>(object.device);
    out.payload_bytes   = object.bytes;
    out.qtype           = QType::W8G32_F16S; // metadata only; see the declaration
    out.layout          = QuantLayout::RowSplit;
    out.group_size      = 32;
    out.qdata           = static_cast<const std::byte*>(object.device);
    out.qhigh           = nullptr;
    out.scales          = nullptr;
    out.n               = rows;
    out.k               = columns;
    out.group           = 32;
    out.scale_dtype     = DType::FP16;
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    return out;
}

BankPlanes bank_as_planes(HostObjectPlan& plan, std::int64_t rows, std::int32_t columns,
                          QType stored, BankPlanes planes) {
    if (planes == BankPlanes::Native) {
        if (plan.source_tensor.segments.empty() && plan.source_tensor.group_map.empty()) { return planes; }
        // Native gathers use one codec and one byte stride for every expert.
        // Normalize mixed segments and permuted columns through the row decoder
        // before exposing the bank to those gathers.
        planes = BankPlanes::W8;
    }
    if (stored == QType::W8G32_F16S && columns % 128 == 0 && plan.q8_rows == 0 &&
        plan.source_tensor.group_map.empty() && plan.source_tensor.segments.empty()) {
        if (planes == BankPlanes::Q4) {
            plan.q4_rows = rows;
            plan.q4_k = columns;
            plan.q4_w8_scale_offset = artifact::row_split_geometry(
                artifact::NumericFormat::W8G32_F16S, plan.source_tensor.shape).scale_plane_offset;
            return planes;
        }
        return BankPlanes::Native;
    }
    const bool simple = (ops::detail::ggml::is_ggml_qtype(stored) || stored == QType::BF16_CTRL) &&
                         plan.source_tensor.segments.empty() && plan.source_tensor.group_map.empty();
    if (!simple) {
        if (planes == BankPlanes::Auto || planes == BankPlanes::Q5) { planes = BankPlanes::W8; }
        plan.generic_decode = true;
        plan.decode_rows = rows;
        plan.decode_k = columns;
        plan.decode_type = stored;
        plan.q8_rows = 0;
        if (planes == BankPlanes::Q4) { plan.q4_rows = rows; plan.q4_k = columns; }
        return planes;
    }
    const bool affine4 = stored == QType::Q4_K || stored == QType::Q4_0 || stored == QType::Q4_1;
    const bool affine5 = stored == QType::Q5_K || stored == QType::Q5_0 || stored == QType::Q5_1;
    if (planes == BankPlanes::Auto) {
        planes = affine4 ? BankPlanes::Q4 : affine5 ? BankPlanes::Q5 : BankPlanes::W8;
    }
    // Q5G32AM has no requantiser behind it, and needs none: it is asked for only where it is
    // exact, and a request for it elsewhere falls back to W8 rather than guessing.
    if (planes == BankPlanes::Q5 && !affine5) { planes = BankPlanes::W8; }
    plan.decode_rows = rows;
    plan.decode_k    = columns;
    plan.decode_type = stored;
    if (planes == BankPlanes::Q5) {
        plan.q5_rows = rows;
        plan.q5_k    = columns;
        return planes;
    }
    if (planes == BankPlanes::Q4) {
        // Decoded to a row of W8 and requantised from there: the two steps a converted
        // artifact's bank takes, fused per row so no W8 copy of the experts exists.
        plan.q4_rows = rows;
        plan.q4_k    = columns;
    }
    return planes;
}

const HostObjectPlan* find_plan(const HostBankPlan& bank, artifact::ObjectHandle handle) noexcept {
    for (const HostObjectPlan& object : bank.objects) {
        if (object.handle.index == handle.index) { return &object; }
    }
    return nullptr;
}

} // namespace sinfer::family
