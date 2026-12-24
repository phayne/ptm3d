/**
 * @file host_total_memory.h
 * @brief Total host memory, for the memory budgets of the sparse and H-matrix
 *        view-factor builders (view_factor.cpp, hmatrix_view_factor.cpp).
 *
 * Internal to the radiation module. The function is static, so each source
 * file that includes this header has its own copy.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace radiation {

/// Total host memory [bytes], 0 if it cannot be read.
static size_t getTotalMemory() {
#ifdef __APPLE__
    int64_t memsize;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        return static_cast<size_t>(memsize);
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return info.totalram * info.mem_unit;
    }
    return 0;
#else
    return 0;
#endif
}

}  // namespace radiation
