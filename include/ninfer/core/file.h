#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace ninfer::io {

enum class ReadMode { Buffered, Direct };

struct FileView {
    int descriptor               = -1;
    std::uint64_t bytes          = 0;
    ReadMode mode                = ReadMode::Buffered;
    std::size_t memory_alignment = 1;
    std::size_t offset_alignment = 1;
};

// One immutable regular-file handle. Views borrow it; all I/O completes before destruction.
class ReadOnlyFile {
public:
    ReadOnlyFile(const std::filesystem::path& path, ReadMode mode = ReadMode::Buffered);
    ~ReadOnlyFile();
    ReadOnlyFile(ReadOnlyFile&&) noexcept;
    ReadOnlyFile& operator=(ReadOnlyFile&&) noexcept;
    ReadOnlyFile(const ReadOnlyFile&)            = delete;
    ReadOnlyFile& operator=(const ReadOnlyFile&) = delete;

    [[nodiscard]] FileView view() const noexcept { return view_; }

    [[nodiscard]] std::uint64_t bytes() const noexcept { return view_.bytes; }

    // Hint sequential page-cache readahead for buffered full-file scans.
    void advise_sequential() const noexcept;

    // Buffered exact read. A missing required byte is an error.
    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    // One aligned direct read, including a possible short final block.
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;

private:
    std::filesystem::path path_;
    FileView view_;
};

struct DirectReadWindow {
    std::uint64_t offset;
    std::size_t bytes;
    std::size_t prefix;   // Requested bytes start here within the aligned buffer.
    std::size_t required; // Minimum returned byte count covering the requested range.
};

// Maps a nonempty in-file range to one enclosing aligned read. Its end may exceed EOF.
[[nodiscard]] DirectReadWindow direct_read_window(FileView file, std::uint64_t offset,
                                                  std::size_t bytes);
// Mode-aware read window: aligned direct window for Direct mode, exact range for Buffered mode.
[[nodiscard]] DirectReadWindow read_window(FileView file, std::uint64_t offset, std::size_t bytes);
void validate_direct_read(FileView file, std::uint64_t offset, std::span<std::byte> destination);

// Returns true when host/cgroup memory headroom can cache file_bytes without pressuring RAM.
[[nodiscard]] bool page_cache_can_fit(std::uint64_t file_bytes);

} // namespace ninfer::io
