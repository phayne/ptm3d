/**
 * @file memory_mapped_io.h
 * @brief Memory-mapped files and a chunked illumination cache file built on them.
 *
 * The cache file illumination_cache/illumination.mmap holds the direct solar,
 * reflected and thermal infrared flux of every facet at every time step as
 * float32 in host byte order. Its layout is a Header, num_chunks ChunkHeader
 * records, then for each chunk three face-major blocks [face][time]: direct,
 * reflected, infrared. No program in the repository calls the cache functions.
 */
#ifndef MEMORY_MAPPED_IO_H
#define MEMORY_MAPPED_IO_H

#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <atomic>
#include <mutex>

// Platform-specific includes
#ifdef _WIN32
    #include <windows.h>
#else
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <fcntl.h>
    #include <unistd.h>
    #include <errno.h>
#endif

namespace thermal {

/**
 * @brief A whole file mapped into memory (POSIX mmap or Windows file mapping).
 */
class MemoryMappedFile {
public:
    MemoryMappedFile();
    ~MemoryMappedFile();
    
    /**
     * @brief Open or create a file and map all of it.
     *
     * For writing, the file is created if needed and resized to size bytes.
     *
     * @param filename   Path of the file
     * @param size       Bytes to map, the file size when writing [bytes]
     * @param read_only  Map for reading only
     * @return true on success. Failures are reported on stderr.
     */
    bool open(const std::string& filename, size_t size, bool read_only = false);
    void close();
    
    /// Start of the mapped bytes, nullptr when closed.
    void* data() { return data_; }
    const void* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr; }
    
    /// Write the mapped bytes back to the file and wait for completion (MS_SYNC).
    bool sync();
    
private:
    void* data_;
    size_t size_;
    
#ifdef _WIN32
    HANDLE file_handle_;
    HANDLE map_handle_;
#else
    int fd_;
#endif
    
    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;
};

/**
 * @brief A file mapped one window at a time, for files larger than the
 *        address space a single mapping should take.
 *
 * At most one window is mapped. Mapping a new window unmaps the current one.
 */
class WindowedMemoryMappedFile {
public:
    WindowedMemoryMappedFile();
    ~WindowedMemoryMappedFile();
    
    /**
     * @brief Open or create a file without mapping any of it.
     *
     * For writing, the file is created if needed and resized to total_size
     * bytes (and preallocated on Linux).
     *
     * @param filename    Path of the file
     * @param total_size  File size [bytes]
     * @param read_only   Open for reading only
     * @return true on success. Failures are reported on stderr.
     */
    bool open(const std::string& filename, size_t total_size, bool read_only = false);
    void close();
    
    /**
     * @brief Map the bytes [offset, offset + window_size) of the file.
     *
     * The window is clipped at the end of the file. On POSIX systems the
     * mapping starts at the page boundary below offset and the returned
     * pointer is advanced to offset.
     *
     * @param offset       Start of the window in the file [bytes]
     * @param window_size  Length of the window [bytes]
     * @return Pointer to the byte at offset, or nullptr if the window is empty
     *         or the mapping fails.
     */
    void* mapWindow(size_t offset, size_t window_size);
    void unmapWindow();
    /// Schedule write-back of the current window (MS_ASYNC, does not wait).
    bool syncWindow();
    
    void* currentWindowData() { return current_window_data_; }
    size_t currentWindowOffset() const { return current_window_offset_; }
    size_t currentWindowSize() const { return current_window_size_; }
    bool hasWindow() const { return current_window_data_ != nullptr; }
    
    size_t totalSize() const { return total_size_; }
    bool isOpen() const { 
    #ifdef _WIN32
        return file_handle_ != INVALID_HANDLE_VALUE;
    #else
        return fd_ != -1; 
    #endif
    }
    
private:
    size_t total_size_;
    size_t current_window_offset_;
    size_t current_window_size_;
    void* current_window_data_;
    bool read_only_;
    
#ifdef _WIN32
    HANDLE file_handle_;
    HANDLE map_handle_;
#else
    int fd_;
    size_t page_size_;
#endif
    
    WindowedMemoryMappedFile(const WindowedMemoryMappedFile&) = delete;
    WindowedMemoryMappedFile& operator=(const WindowedMemoryMappedFile&) = delete;
};

/**
 * @brief On-disk records of the illumination cache file.
 *
 * Fields are written in host byte order with no conversion, so a file is
 * read correctly only on a host of the same endianness.
 */
struct MappedIlluminationData {
    /// File header, 504 bytes, at offset 0.
    struct Header {
        uint64_t magic;           // MAGIC
        uint64_t version;         // VERSION. The loaders accept only this value.
        uint64_t num_faces;       // Number of facets
        uint32_t time_steps;      // Number of time steps
        uint32_t chunk_size;      // Facets per chunk. The last chunk may hold fewer.
        uint32_t num_chunks;      // Number of chunks
        /// Start of the data area, sizeof(Header) + num_chunks sizeof(ChunkHeader) [bytes]
        uint32_t data_offset;
        /// 0 from the windowed writer. saveIlluminationMemoryMapped() stores the
        /// sum of per-chunk XOR checksums.
        uint64_t checksum;
        uint32_t window_size_mb;  // Window of the windowed writer [MiB], not read
        char padding[452];        // Pads the header to 504 bytes
    };
    
    /// Per-chunk record, 64 bytes. The records follow the Header.
    struct ChunkHeader {
        uint32_t chunk_id;        // Chunk index
        uint32_t num_faces;       // Facets in this chunk
        uint32_t start_face;      // Index of the first facet of this chunk
        uint32_t compressed;      // Always 0. No compression is implemented.
        /// Starts of the direct, reflected and infrared blocks [bytes]. The
        /// windowed writer counts them from the start of the data area,
        /// saveIlluminationMemoryMapped() from the start of the chunk.
        /// loadIlluminationMemoryMappedWindowed() assumes the first convention.
        uint64_t data_offsets[3];
        uint64_t data_sizes[3];   // Lengths of the three blocks [bytes]
    };
    
    /// File identifier. The hex digits spell "MAPILLUM" in ASCII. On a
    /// little-endian host the bytes on disk read "MULLIPAM".
    static constexpr uint64_t MAGIC = 0x4D4150494C4C554D;
    static constexpr uint64_t VERSION = 2; ///< Format version written and required
};

/// Settings of the windowed illumination cache functions.
struct MemoryMappedConfig {
    size_t window_size_mb = 1024;      // Window size [MiB]. 0 selects optimizeForSystem().
    size_t chunk_size = 10000;         // Facets per chunk (writer)
    bool use_huge_pages = true;        // Not read. MAP_HUGETLB is tried wherever it exists.
    bool prefault_pages = false;       // Not read
    int num_threads = 0;               // OpenMP threads of the writer, 0 = all available
    
    /**
     * @brief Set the window to a quarter of the free memory, within 512 MiB to
     *        2 GiB, and num_threads to the OpenMP maximum if it is 0.
     *
     * Free memory is free plus buffer RAM on Linux, free plus inactive pages on
     * macOS, and 4 GiB where neither query is available.
     */
    void optimizeForSystem();
};

/**
 * @brief Write the illumination cache file through a sliding window.
 *
 * Writes output_dir/illumination_cache/illumination.mmap, converting each
 * flux to float32. The three inputs are face-major: value (f, t) is at
 * index f time_steps + t.
 *
 * @param output_dir                Run output directory
 * @param direct_solar_values       Direct solar flux [W m^-2], num_faces x time_steps
 * @param primary_reflected_values  Reflected flux [W m^-2], same shape
 * @param primary_ir_values         Thermal infrared flux [W m^-2], same shape
 * @param num_faces                 Number of facets
 * @param time_steps                Number of time steps
 * @param config                    Window size, chunk size and thread count
 * @return true on success.
 * @note A chunk must fit in one window (chunk_size x time_steps x 12 bytes at
 *       most window_size_mb MiB). This is not checked.
 */
bool saveIlluminationMemoryMappedWindowed(
    const std::string& output_dir,
    const std::vector<double>& direct_solar_values,
    const std::vector<double>& primary_reflected_values,  
    const std::vector<double>& primary_ir_values,
    size_t num_faces,
    int time_steps,
    const MemoryMappedConfig& config = MemoryMappedConfig());

/**
 * @brief Read the illumination cache file written by
 *        saveIlluminationMemoryMappedWindowed().
 *
 * The outputs are resized to num_faces x time_steps, face-major, and filled
 * with the stored float32 values. The checksum is not verified.
 *
 * @param output_dir                Run output directory
 * @param direct_solar_values       Output: direct solar flux [W m^-2]
 * @param primary_reflected_values  Output: reflected flux [W m^-2]
 * @param primary_ir_values         Output: thermal infrared flux [W m^-2]
 * @param num_faces                 Output: number of facets
 * @param time_steps                Output: number of time steps
 * @param config                    Window size
 * @return false if the file is missing, its magic or version differs, or a
 *         window cannot be mapped.
 */
bool loadIlluminationMemoryMappedWindowed(
    const std::string& output_dir,
    std::vector<double>& direct_solar_values,
    std::vector<double>& primary_reflected_values,
    std::vector<double>& primary_ir_values,
    size_t& num_faces,
    int& time_steps,
    const MemoryMappedConfig& config = MemoryMappedConfig());

} // namespace thermal

#endif // MEMORY_MAPPED_IO_H