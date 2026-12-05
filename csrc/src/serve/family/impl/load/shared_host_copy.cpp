#include "family/impl/load/shared_host_copy.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <thread>
#include <vector>

namespace sinfer::family::detail {
namespace {

// The trailer a published copy carries after its payload. Written after the payload and before
// the rename, so a file under a copy's name whose trailer is not this, complete, for this
// identity was not made by this protocol for these bytes.
constexpr std::array<char, 16> kTrailerMagic = {'s', 'u', 'r', 'o', 'g', 'a', 't', 'e',
                                                '-', 'h', 'o', 's', 't', 'c', 'p', 'y'};
constexpr std::uint64_t kTrailerVersion  = 1;
constexpr std::uint64_t kTrailerComplete = 0x45544c504d4f4321ULL; // "!COMPLETE" read little-endian

struct Trailer {
    std::array<char, 16> magic{};
    std::uint64_t version = 0;
    SharedCopyIdentity identity{};
    std::uint64_t complete = 0;
};
static_assert(sizeof(Trailer) <= kSharedCopyTrailerBytes);

Trailer trailer_for(const SharedCopyIdentity& identity) {
    Trailer t;
    t.magic    = kTrailerMagic;
    t.version  = kTrailerVersion;
    t.identity = identity;
    t.complete = kTrailerComplete;
    return t;
}

std::string error_text(int error) { return std::strerror(error); }

// A regular file of this user's that nobody else can write.
bool owned_private_file(const struct stat& held) {
    return S_ISREG(held.st_mode) && held.st_uid == ::geteuid() && (held.st_mode & (S_IWGRP | S_IWOTH)) == 0;
}

// The creation lock: this user's own lock file only, waited for at most ten minutes (the first
// engine's copy of a 20 GB table takes about a minute); -1 means fall back to a private copy.
int lock_exclusive(const std::string& path) {
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) { return -1; }
    struct stat held {};
    if (::fstat(fd, &held) != 0 || !owned_private_file(held)) {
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

// Partial copies of crashed creators (`<stem>.<pid>.tmp` whose pid is gone), under the creation
// lock. `kill(pid, 0)` only asks whether the process exists; it sends nothing.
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

// Whether `fd` holds a complete copy of the stretch `identity` names: payload + trailer long,
// the trailer this protocol's, complete, for exactly this identity.
bool published_copy_matches(int fd, const SharedCopyIdentity& identity, std::string& why) {
    struct stat held {};
    if (::fstat(fd, &held) != 0) {
        why = "fstat: " + error_text(errno);
        return false;
    }
    if (!owned_private_file(held)) {
        why = "not a regular file of this user's that only this user can write";
        return false;
    }
    if (static_cast<std::uint64_t>(held.st_size) != identity.bytes + kSharedCopyTrailerBytes) {
        why = "size " + std::to_string(held.st_size) + " is not the payload and its trailer";
        return false;
    }
    Trailer found;
    const ssize_t read = ::pread(fd, &found, sizeof(found), static_cast<off_t>(identity.bytes));
    if (read != static_cast<ssize_t>(sizeof(found))) {
        why = "cannot read its trailer";
        return false;
    }
    if (found.magic != kTrailerMagic || found.version != kTrailerVersion) {
        why = "no copy trailer";
        return false;
    }
    if (found.complete != kTrailerComplete) {
        why = "its trailer does not mark it complete";
        return false;
    }
    if (!(found.identity == identity)) {
        why = "its trailer names another file or stretch";
        return false;
    }
    return true;
}

} // namespace

std::uint64_t SharedCopyIdentity::key() const noexcept {
    std::uint64_t key = 1469598103934665603ULL;
    for (const std::uint64_t part : {device, inode, file_size, mtime_sec, mtime_nsec, offset, bytes}) {
        for (int byte = 0; byte < 8; ++byte) {
            key ^= (part >> (8 * byte)) & 0xFFU;
            key *= 1099511628211ULL;
        }
    }
    return key;
}

bool shared_copy_identity(int fd, std::uint64_t offset, std::uint64_t bytes, SharedCopyIdentity& out) {
    struct stat file {};
    if (::fstat(fd, &file) != 0) { return false; }
    out.device     = static_cast<std::uint64_t>(file.st_dev);
    out.inode      = static_cast<std::uint64_t>(file.st_ino);
    out.file_size  = static_cast<std::uint64_t>(file.st_size);
    out.mtime_sec  = static_cast<std::uint64_t>(file.st_mtim.tv_sec);
    out.mtime_nsec = static_cast<std::uint64_t>(file.st_mtim.tv_nsec);
    out.offset     = offset;
    out.bytes      = bytes;
    return true;
}

std::string shared_host_user_dir(const std::string& parent, std::string& why) {
    // Every later step names files by path under the user directory. A parent that other users can write without
    // the sticky bit would let them rename that directory away between the check below and those steps.
    struct stat above {};
    if (::stat(parent.c_str(), &above) != 0 || !S_ISDIR(above.st_mode)) {
        why = parent + " is not a directory";
        return {};
    }
    if ((above.st_mode & (S_IWGRP | S_IWOTH)) != 0 && (above.st_mode & S_ISVTX) == 0) {
        why = parent + " is writable by other users without the sticky bit";
        return {};
    }
    const std::string dir = parent + "/surogate-host-" + std::to_string(::geteuid());
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        why = "cannot make " + dir + ": " + error_text(errno);
        return {};
    }
    // Opened without following a link, then checked on the open descriptor.
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        why = dir + " is not a directory of its own (" + error_text(errno) + ")";
        return {};
    }
    struct stat held {};
    const bool ok = ::fstat(fd, &held) == 0 && S_ISDIR(held.st_mode) && held.st_uid == ::geteuid() &&
                    (held.st_mode & (S_IRWXG | S_IRWXO)) == 0;
    ::close(fd);
    if (!ok) {
        why = dir + " is not this user's private directory (it must be owned by this user, mode 0700)";
        return {};
    }
    return dir;
}

bool acquire_shared_host_copy(const std::string& parent, const SharedCopyIdentity& identity,
                              const std::byte* source, SharedHostCopy& out, std::string& why) {
    out = {};
    if (identity.bytes == 0) {
        why = "an empty stretch";
        return false;
    }
    const std::string dir = shared_host_user_dir(parent, why);
    if (dir.empty()) { return false; }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(identity.key()));
    const std::string stem      = "surogate-host-" + std::string(hex);
    const std::string path      = dir + "/" + stem + ".bin";
    const std::string lock_path = dir + "/" + stem + ".lock";
    const std::size_t bytes     = static_cast<std::size_t>(identity.bytes);

    const int lock = lock_exclusive(lock_path);
    if (lock < 0) {
        why = "cannot lock " + lock_path + ": " + error_text(errno);
        return false;
    }
    remove_stale_partials(dir, stem);
    bool created = false;
    void* mem    = MAP_FAILED;
    int fd       = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd >= 0) {
        std::string mismatch;
        if (!published_copy_matches(fd, identity, mismatch)) {
            ::close(fd);
            unlock(lock);
            why = path + " exists but is not a complete copy of this stretch: " + mismatch;
            return false;
        }
    } else if (errno != ENOENT) {
        why = "cannot open " + path + ": " + error_text(errno);
        unlock(lock);
        return false;
    } else {
        struct statvfs space {};
        if (::statvfs(dir.c_str(), &space) != 0 ||
            static_cast<std::uint64_t>(space.f_bavail) * space.f_frsize <
                identity.bytes + kSharedCopyTrailerBytes + (1ULL << 30)) {
            unlock(lock);
            why = dir + " has no room for a " + std::to_string(identity.bytes >> 30) + " GiB copy";
            return false;
        }
        const std::string partial = dir + "/" + stem + "." + std::to_string(::getpid()) + ".tmp";
        fd = ::open(partial.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
        // Allocated up front: a tmpfs that fills up during the copy would otherwise raise SIGBUS in it.
        const int allocated =
            fd < 0 ? errno : ::posix_fallocate(fd, 0, static_cast<off_t>(bytes + kSharedCopyTrailerBytes));
        const auto abandon = [&](const std::string& reason) {
            if (mem != MAP_FAILED) { (void)::munmap(mem, bytes); }
            if (fd >= 0) { ::close(fd); }
            (void)::unlink(partial.c_str());
            unlock(lock);
            why = reason;
            return false;
        };
        if (allocated != 0) { return abandon("cannot create " + partial + ": " + error_text(allocated)); }
        mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) { return abandon("mmap of the new copy: " + error_text(errno)); }
        copy_threaded(static_cast<std::byte*>(mem), source, bytes);
        // The completion marker, after the payload and before the copy has its name.
        const Trailer trailer = trailer_for(identity);
        if (::pwrite(fd, &trailer, sizeof(trailer), static_cast<off_t>(bytes)) !=
            static_cast<ssize_t>(sizeof(trailer))) {
            return abandon("cannot write the trailer of " + partial + ": " + error_text(errno));
        }
        if (::rename(partial.c_str(), path.c_str()) != 0) {
            return abandon("cannot publish " + path + ": " + error_text(errno));
        }
        created = true;
    }
    // Held before the creation lock is let go, so a process on its way out cannot remove the
    // copy between this open and this hold.
    (void)::flock(fd, LOCK_SH);
    unlock(lock);
    if (mem == MAP_FAILED) {
        mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mem == MAP_FAILED) {
            why = "mmap of " + path + ": " + error_text(errno);
            SharedHostCopy held{nullptr, bytes, fd, path, lock_path, false};
            release_shared_host_copy(held);
            return false;
        }
    }
    out.mem       = mem;
    out.bytes     = bytes;
    out.fd        = fd;
    out.path      = path;
    out.lock_path = lock_path;
    out.created   = created;
    return true;
}

void release_shared_host_copy(SharedHostCopy& copy) {
    if (copy.mem != nullptr) { (void)::munmap(copy.mem, copy.bytes); }
    if (copy.fd >= 0) {
        const int lock = lock_exclusive(copy.lock_path);
        // Without the creation lock an engine may be attaching this copy right now: leave it in place.
        if (lock >= 0 && ::flock(copy.fd, LOCK_EX | LOCK_NB) == 0) {
            struct stat held {};
            struct stat named {};
            if (::fstat(copy.fd, &held) == 0 && ::stat(copy.path.c_str(), &named) == 0 &&
                held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
                (void)::unlink(copy.path.c_str());
            }
        }
        ::close(copy.fd);
        unlock(lock);
    }
    copy = {};
}

} // namespace sinfer::family::detail
