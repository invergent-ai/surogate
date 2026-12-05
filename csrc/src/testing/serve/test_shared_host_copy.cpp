// The host-copy file protocol (family/impl/load/shared_host_copy.h), without a GPU: one copy per
// host and user for every process that banks a stretch of a file, made once, attached to, and
// removed by the last holder; refused when the directory or the file is not this user's own, when
// a published file is not complete (no trailer, or one not marked complete), or when its trailer
// names another file or stretch; partial files of dead creators removed. Everything happens in a
// fresh directory under the temp directory ($TMPDIR).

#include "family/impl/load/shared_host_copy.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace sinfer::family::detail;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) { ++g_failures; }
}

std::vector<std::byte> random_bytes(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::byte> out(count);
    for (auto& b : out) { b = static_cast<std::byte>(rng() & 0xFFU); }
    return out;
}

std::size_t count_entries(const std::string& dir, const std::string& suffix) {
    std::size_t n = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.path().filename().string().ends_with(suffix)) { ++n; }
    }
    return n;
}

} // namespace

int main() {
    std::string base_template = (fs::temp_directory_path() / "shared-host-copy-test.XXXXXX").string();
    std::vector<char> buffer(base_template.begin(), base_template.end());
    buffer.push_back('\0');
    if (::mkdtemp(buffer.data()) == nullptr) {
        std::cout << "FAIL mkdtemp: " << std::strerror(errno) << "\n";
        return 1;
    }
    const std::string parent(buffer.data());
    const std::string user_dir = parent + "/surogate-host-" + std::to_string(::geteuid());

    // The source file and the stretch a process maps (a 3 MiB stretch at offset 4096).
    const std::size_t offset = 4096, bytes = 3U << 20;
    const std::vector<std::byte> file_bytes = random_bytes(offset + bytes + 777, 1);
    const std::string source_path = parent + "/source.bin";
    {
        std::ofstream out(source_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
    }
    const int source_fd = ::open(source_path.c_str(), O_RDONLY | O_CLOEXEC);
    SharedCopyIdentity identity;
    check(source_fd >= 0 && shared_copy_identity(source_fd, offset, bytes, identity) && identity.bytes == bytes &&
              identity.file_size == file_bytes.size(),
          "identity from the open descriptor");
    const std::byte* stretch = file_bytes.data() + offset;

    // 1. First process makes the copy; a second attaches; the copy outlives the first; the last removes it.
    SharedHostCopy first, second;
    std::string why;
    const bool made = acquire_shared_host_copy(parent, identity, stretch, first, why);
    check(made && first.created && std::memcmp(first.mem, stretch, bytes) == 0,
          "the first holder makes the copy with the stretch's bytes" + (made ? std::string() : ": " + why));
    struct stat dir_status {};
    check(::lstat(user_dir.c_str(), &dir_status) == 0 && S_ISDIR(dir_status.st_mode) &&
              (dir_status.st_mode & 0777) == 0700 && dir_status.st_uid == ::geteuid(),
          "copies live in this user's 0700 directory");
    struct stat copy_status {};
    check(made && ::stat(first.path.c_str(), &copy_status) == 0 &&
              static_cast<std::size_t>(copy_status.st_size) == bytes + kSharedCopyTrailerBytes &&
              (copy_status.st_mode & 0777) == 0600,
          "the published copy is payload + trailer, mode 0600");
    const bool attached = acquire_shared_host_copy(parent, identity, stretch, second, why);
    check(attached && !second.created && second.path == first.path && std::memcmp(second.mem, stretch, bytes) == 0,
          "a second holder attaches to the same copy" + (attached ? std::string() : ": " + why));
    const std::string path = first.path;
    release_shared_host_copy(first);
    check(fs::exists(path), "the copy outlives its creator while another process holds it");
    release_shared_host_copy(second);
    check(!fs::exists(path), "the last holder removes the copy");

    // 2. A file under the copy's name that is not a complete copy of this stretch is refused.
    {
        SharedHostCopy probe;
        check(acquire_shared_host_copy(parent, identity, stretch, probe, why), "a copy is made again");
        const std::string name = probe.path;
        release_shared_host_copy(probe);
        // (a) payload-sized file with no trailer, as a copy published without a completion marker
        {
            const int fd = ::open(name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
            check(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(bytes + kSharedCopyTrailerBytes)) == 0,
                  "planted: a zero-filled file of the copy's size");
            if (fd >= 0) { ::close(fd); }
            SharedHostCopy refused;
            const bool ok = acquire_shared_host_copy(parent, identity, stretch, refused, why);
            check(!ok && refused.mem == nullptr && why.find("not a complete copy") != std::string::npos,
                  "a file without a complete trailer is refused (" + why + ")");
            ::unlink(name.c_str());
        }
        // (b) a complete copy of ANOTHER stretch renamed onto this stretch's name
        {
            SharedCopyIdentity other = identity;
            other.offset += 16;
            SharedHostCopy foreign;
            check(acquire_shared_host_copy(parent, other, stretch, foreign, why), "a copy of another stretch");
            const std::string foreign_path = foreign.path;
            // Keep the file: move it onto this stretch's name, then drop the hold without removing it.
            check(::rename(foreign_path.c_str(), name.c_str()) == 0, "moved onto this stretch's name");
            foreign.path = foreign_path; // its own name no longer exists: release removes nothing
            release_shared_host_copy(foreign);
            SharedHostCopy refused;
            const bool ok = acquire_shared_host_copy(parent, identity, stretch, refused, why);
            check(!ok && why.find("names another file or stretch") != std::string::npos,
                  "a complete copy of another stretch under this name is refused (" + why + ")");
            ::unlink(name.c_str());
        }
        // (c) a copy that others may write
        {
            SharedHostCopy made_again;
            check(acquire_shared_host_copy(parent, identity, stretch, made_again, why), "a copy is made a third time");
            check(::chmod(made_again.path.c_str(), 0620) == 0, "made group-writable");
            SharedHostCopy refused;
            const bool ok = acquire_shared_host_copy(parent, identity, stretch, refused, why);
            check(!ok, "a group-writable copy is refused (" + why + ")");
            release_shared_host_copy(made_again);
            check(!fs::exists(name), "its holder still removes it");
        }
    }

    // 3. Partial copies of dead creators are removed; a live creator's is left.
    {
        const pid_t child = ::fork();
        if (child == 0) { ::_exit(0); }
        int status = 0;
        ::waitpid(child, &status, 0);
        const std::string stem = fs::path(path).stem().string(); // surogate-host-<key>
        const std::string dead = user_dir + "/" + stem + "." + std::to_string(child) + ".tmp";
        const std::string live = user_dir + "/" + stem + "." + std::to_string(::getppid()) + ".tmp";
        std::ofstream(dead) << "partial";
        std::ofstream(live) << "partial";
        ::chmod(dead.c_str(), 0600);
        SharedHostCopy copy;
        check(acquire_shared_host_copy(parent, identity, stretch, copy, why), "a copy beside two partial files");
        check(!fs::exists(dead), "a dead creator's partial file is removed");
        check(fs::exists(live), "a live process's partial file is left alone");
        release_shared_host_copy(copy);
        ::unlink(live.c_str());
    }

    // 4. The user directory must be this user's own and private, and not a link.
    {
        check(::chmod(user_dir.c_str(), 0755) == 0, "user directory opened to others");
        SharedHostCopy refused;
        const bool open_dir = acquire_shared_host_copy(parent, identity, stretch, refused, why);
        check(!open_dir && why.find("private directory") != std::string::npos,
              "a user directory others can enter is refused (" + why + ")");
        check(::chmod(user_dir.c_str(), 0700) == 0, "user directory closed again");
        const std::string elsewhere = parent + "/elsewhere";
        fs::create_directory(elsewhere);
        ::chmod(elsewhere.c_str(), 0700);
        fs::remove_all(user_dir);
        fs::create_directory_symlink(elsewhere, user_dir);
        SharedHostCopy through_link;
        const bool linked = acquire_shared_host_copy(parent, identity, stretch, through_link, why);
        check(!linked && why.find("not a directory of its own") != std::string::npos,
              "a user directory that is a symlink is refused (" + why + ")");
        check(count_entries(elsewhere, ".bin") == 0, "nothing was written through the link");
    }

    if (source_fd >= 0) { ::close(source_fd); }
    std::error_code ec;
    fs::remove_all(parent, ec);
    std::cout << (g_failures == 0 ? "ALL PASS" : "FAILURES: " + std::to_string(g_failures)) << "\n";
    return g_failures == 0 ? 0 : 1;
}
