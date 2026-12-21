/**
 * @file gpu_dispatch_log.h
 * @brief Optional one-line log of each GPU dispatch (PTM_LOG_GPU_DISPATCH=1).
 *
 * The GPU batch and pause settings are sized against how long one command
 * buffer may run (the macOS OpenCL runtime on AMD GPUs can kill a client
 * whose command buffer runs for a few seconds). The thermal path times its own
 * sub-dispatches (PTM_LOG_SUBDISPATCH). This switch does the same for the
 * illumination (BVH) and radiosity paths and records how long each
 * inter-batch pause slept. Off by default.
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace gpu {

/// True when PTM_LOG_GPU_DISPATCH is set to a nonempty value other than "0".
/// Read once per process.
inline bool gpuDispatchLogOn() {
    static const bool on = [] {
        const char* e = std::getenv("PTM_LOG_GPU_DISPATCH");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return on;
}

/// Write `line` to stderr with the prefix "[gpu-dispatch] ". The whole line
/// goes out in one fputs, so lines from concurrent devices do not interleave.
inline void gpuDispatchLog(const std::string& line) {
    const std::string s = "[gpu-dispatch] " + line + "\n";
    std::fputs(s.c_str(), stderr);
}

}  // namespace gpu
