#pragma once

// One copy per host, per user, of a plain stretch of a file that several engine processes bank
// in host memory (Qwen4's 20 GB FP8 n-gram table): a tmpfs file every process maps and registers
// instead of a pinned copy of its own (HostObjectPlan::shared_file). Kept apart from the host
// bank so the file protocol can be tested without a GPU (test_shared_host_copy.cpp).
//
// Protocol, all of it under one creation lock per copy:
//   - copies live in `<parent>/surogate-host-<euid>/`, a directory this user owns and nobody else
//     can enter or write (made 0700, refused otherwise; no symlink);
//   - a copy is named after its identity: the source file as the mapping process opened it
//     (fstat of its open descriptor: device, inode, size, mtime) and the stretch (offset, bytes);
//   - the first process writes the payload into `<stem>.<pid>.tmp`, then a trailer after it
//     (magic, the identity, a completion word), and only then renames it into place;
//   - a process attaching checks the published file (regular, this user's, nobody else may
//     write it, payload + trailer long) and its trailer against its own identity, and refuses
//     anything else;
//   - every process mapping a copy holds a shared flock on it; the one that releases it and finds
//     no other holder removes it. Partial files of creators that died are removed on the way.

#include <cstddef>
#include <cstdint>
#include <string>

namespace sinfer::family::detail {

/// What names one stretch of one file on this host.
struct SharedCopyIdentity {
    std::uint64_t device     = 0;
    std::uint64_t inode      = 0;
    std::uint64_t file_size  = 0;
    std::uint64_t mtime_sec  = 0;
    std::uint64_t mtime_nsec = 0;
    std::uint64_t offset     = 0; ///< the stretch's first byte in the file
    std::uint64_t bytes      = 0; ///< the stretch's length

    [[nodiscard]] std::uint64_t key() const noexcept; ///< FNV-1a over the fields above
    [[nodiscard]] bool operator==(const SharedCopyIdentity&) const noexcept = default;
};

/// The identity of the file open on `fd` (fstat of the descriptor, not of a path that may since
/// name another file), for the stretch [offset, offset + bytes). False when fstat fails.
bool shared_copy_identity(int fd, std::uint64_t offset, std::uint64_t bytes, SharedCopyIdentity& out);

/// Bytes after the payload of a published copy: its trailer, one page.
inline constexpr std::size_t kSharedCopyTrailerBytes = 4096;

struct SharedHostCopy {
    void* mem         = nullptr; ///< the payload, MAP_SHARED read-write, `bytes` long
    std::size_t bytes = 0;
    int fd            = -1;      ///< holds a shared flock while the copy is mapped
    std::string path;
    std::string lock_path;
    bool created = false;        ///< this process made the copy (else attached to the host's)
};

/// This user's directory for host copies under `parent`, made 0700 when absent. Empty, with
/// `why`, when it is not a real directory of this user's that nobody else can enter or write.
std::string shared_host_user_dir(const std::string& parent, std::string& why);

/// Maps this user's host copy of the stretch `identity` names, making it from `source`
/// (`identity.bytes` long) when none is published. False, with `why`, when no copy can be used
/// (the caller keeps a private copy); `out` is then left empty.
bool acquire_shared_host_copy(const std::string& parent, const SharedCopyIdentity& identity,
                              const std::byte* source, SharedHostCopy& out, std::string& why);

/// Unmaps the copy, drops this process's hold, and removes the copy when no other process holds
/// it (the name may since name a newer copy, which is left alone). Leaves `copy` empty.
void release_shared_host_copy(SharedHostCopy& copy);

} // namespace sinfer::family::detail
