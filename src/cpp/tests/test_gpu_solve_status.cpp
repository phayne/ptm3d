/**
 * @file test_gpu_solve_status.cpp
 * @brief The GPU thermal solves report failure to their caller. Needs no OpenCL device.
 *
 * Checks that both persistent solves return false, and set lastSolveOk() false,
 * on a solver that was never initialized, and that the logging form of CL_CHECK
 * counts each failed call in cl_check_failures, which the solves read to fail
 * a call whose error was only logged. Pass: exit 0.
 */

#define PTM_OPENCL_NO_THROW
#include "gpu/opencl_config.h"
#include "gpu/thermal_opencl.h"

#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++g_failures;
}

}  // namespace

int main() {
    using gpu::opencl::ThermalOpenCLSolver;

    // A solver that was never initialized has no device, kernels or buffers
    ThermalOpenCLSolver solver(4, 8, gpu::opencl::ThermalOpenCLConfig{});
    std::vector<float> flux(4 * 3, 1.0f), out;

    const bool all_ok = solver.solvePersistentAllTimesteps(flux, out, 3, 60.0f);
    check(!all_ok, "solvePersistentAllTimesteps returns false without a device");
    check(!solver.lastSolveOk(), "lastSolveOk() is false after it");

    const bool cyc_ok = solver.solvePersistentMultipleCycles(flux, out, 3, 60.0f, 1);
    check(!cyc_ok, "solvePersistentMultipleCycles returns false without a device");
    check(!solver.lastSolveOk(), "lastSolveOk() is false after it");

    // The logging CL_CHECK counts failures and leaves successes uncounted
    const unsigned long before = gpu::opencl::cl_check_failures;
    CL_CHECK(CL_SUCCESS);
    check(gpu::opencl::cl_check_failures == before, "CL_CHECK(CL_SUCCESS) is not counted");
    CL_CHECK(CL_INVALID_VALUE);
    CL_CHECK(CL_OUT_OF_RESOURCES);
    check(gpu::opencl::cl_check_failures == before + 2, "two failed CL_CHECK calls are counted");

    std::cout << (g_failures == 0 ? "ALL PASS" : "FAILURES") << "\n";
    return g_failures == 0 ? 0 : 1;
}
