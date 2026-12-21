/**
 * @file embree_isa_report.h
 * @brief One-line report of the SIMD instruction set of the Embree traversal kernels in use.
 *
 * Embree compiles one BVH traversal kernel per SIMD instruction set, up to the EMBREE_MAX_ISA of its
 * own build, and at run time uses the widest one that is both compiled in and supported by the CPU.
 * Packaged builds (Homebrew, for example) are often limited to SSE2, which leaves AVX and AVX-512
 * unused. Ray traversal is most of the illumination phase, so the report makes the instruction set
 * visible in every run. It casts no ray and changes no result. CMakeLists.txt prints the library path
 * and its EMBREE_MAX_ISA at configure time (see INSTALL.md, "Embree ISA (performance)").
 */
#pragma once

#include <embree4/rtcore.h>

#include <atomic>
#include <cstdlib>
#include <iostream>

namespace ptm {

/**
 * @brief Print the Embree version and traversal instruction set to stderr, once per process.
 *
 * Call after creating any RTCDevice. Every Embree user (illumination, view factors, camera,
 * viewshed) may call it, and only the first call prints. A warning follows if the CPU supports
 * AVX or AVX-512 and the library has no kernels for it. With PTM_EMBREE_VERBOSE set to a value
 * other than 0, Embree's own device report follows on stdout.
 *
 * @param device  Any Embree device. A null device prints nothing.
 * @note The function is inline, not static, so that its function-local flag is one object in the
 *       whole program and "once" means once per process, not once per translation unit.
 */
inline void reportEmbreeIsaOnce(RTCDevice device) {
    // Atomic exchange: several devices can be created concurrently, and a plain
    // static bool would race and could print the report twice.
    static std::atomic<bool> done{false};
    if (!device || done.exchange(true)) return;

    const bool ray4  = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY4_SUPPORTED)  != 0;
    const bool ray8  = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED)  != 0;
    const bool ray16 = rtcGetDeviceProperty(device, RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED) != 0;

    // The widest native packet width identifies the instruction set in use:
    // 16-wide needs AVX-512 kernels, 8-wide AVX or AVX2, 4-wide only SSE2 or
    // SSE4.2. These properties describe what this run resolved to, the
    // intersection of the library build and the CPU. Embree also reports no
    // packet width at all when it was built with EMBREE_RAY_PACKETS=OFF, even
    // though single-ray traversal (rtcOccluded1, the path used here) may still
    // run AVX-512. Every instruction set build has native 4-wide packets, so
    // all widths absent means the instruction set cannot be read this way.
    const bool packets_off = !ray4 && !ray8 && !ray16;
    const char* tier = packets_off ? "cannot determine (built without ray packets)"
                     : ray16       ? "AVX-512 (16-wide)"
                     : ray8        ? "AVX/AVX2 (8-wide)"
                                   : "SSE (4-wide)";

    // Query the CPU at run time. The __AVX__ macros follow PTM3D's own -march
    // flags and would hide AVX on a machine that has it.
    bool cpu_has_avx = false, cpu_has_avx512 = false;
    // __builtin_cpu_supports exists in GCC and Clang only, not in MSVC
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    cpu_has_avx    = __builtin_cpu_supports("avx");
    cpu_has_avx512 = __builtin_cpu_supports("avx512f");
#endif

    std::cerr << "[Embree] " << RTC_VERSION_STRING
              << "  traversal kernels: " << tier
              << "  (native packets 4=" << (ray4 ? "yes" : "no")
              << " 8=" << (ray8 ? "yes" : "no")
              << " 16=" << (ray16 ? "yes" : "no") << ")"
              << std::endl;

    if (packets_off) {
        std::cerr << "[Embree] NOTE: this Embree was built EMBREE_RAY_PACKETS=OFF, so its"
                  << " SIMD ISA\n         cannot be read from device properties. Check the"
                  << " configure-time\n         \"Embree: ... max ISA ...\" line, or"
                  << " provenance.txt, instead." << std::endl;
    } else if (cpu_has_avx && !ray8) {
        std::cerr
            << "[Embree] WARNING: this CPU has AVX but this Embree has no AVX kernels.\n"
            << "         Ray traversal is running SSE2 BVH4 and is ~83 % of the\n"
            << "         illumination phase. A multi-ISA build of the SAME Embree\n"
            << "         version measured -7.0 % on the illumination phase of this\n"
            << "         project's calib120 arm (18 paired repeats, 18/18 same sign,\n"
            << "         2026-08-15). This is the Homebrew embree default.\n"
            << "         Speed only -- but NOT result-neutral: on a lunar polar DEM\n"
            << "         patch the ISA swap moved 75 of 260 output files, worst\n"
            << "         face-frame |dT| 0.0091 K, because grazing occlusion verdicts\n"
            << "         differ between ISA kernels. See INSTALL.md,\n"
            << "         \"Embree ISA (performance)\"." << std::endl;
    } else if (cpu_has_avx512 && !ray16) {
        std::cerr << "[Embree] NOTE: this CPU has AVX-512 but this Embree has no"
                  << " AVX-512 kernels; running " << tier << "." << std::endl;
    }

    // Optional: Embree's own report of compiled and supported targets, from a
    // separate device so the engine's device is untouched. Embree writes it to
    // stdout, so the announcement goes there too. stderr is flushed first so the
    // line above comes before both.
    const char* v = std::getenv("PTM_EMBREE_VERBOSE");
    if (v && *v && *v != '0') {
        std::cerr.flush();
        std::cout << "[Embree] PTM_EMBREE_VERBOSE=1: Embree's own device report follows."
                  << std::endl;
        RTCDevice probe = rtcNewDevice("verbose=1");
        if (probe) rtcReleaseDevice(probe);
    }
}

}  // namespace ptm
