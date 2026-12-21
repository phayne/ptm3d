/**
 * @file test_gpu_pool_cpu_equivalence.cpp
 * @brief Test that the multi-device GPU thermal pool gives the single-device result bit for bit,
 *        run on the OpenCL CPU device only.
 *
 * The GPU thermal driver splits a mesh into batches and hands them round-robin to a pool of
 * per-device solvers (ThermalGPUDevicePool). A device's solver is reused for its next batch,
 * narrowed to that batch with setActiveFaceCount. The single-device path makes a new solver per
 * batch. Both must give the same result, bit for bit, for any device count, for the float32
 * column and the compensated column (thermal.gpu_column_precision: compensated), including an
 * uneven last batch.
 *
 * The test lists the OpenCL CPU device N times, one context per entry as the pool makes one per
 * GPU, so it needs no GPU and never selects one. For N = 1..8 and 3000, 3001 and 4801 facets in
 * batches of 1000 it checks that
 * 1. the pool writes every facet exactly once (a write counter, not a recomputation of the split),
 * 2. the output frames and the final column (T, and T_lo when compensated) equal
 *    those of the serial path bit for bit,
 * 3. (3001 facets) a session split into launches of at most 7 output steps equals the default
 *    split.
 * It does not test GPU hardware or drivers. A device operation that is correct on the CPU device
 * and wrong on a GPU passes here. Device-count equivalence on GPUs is part of the validation
 * suite (docs/dev/validation-baselines.md).
 *
 * Exit 0 PASS, 1 FAIL (including check 3 not run because PTM_MAX_TIMESTEPS_PER_DISPATCH is set),
 * 77 SKIPPED (no OpenCL CPU device, or a build without OpenCL, with a message).
 */
#ifndef PTM_GPU_OPENCL
#include <cstdio>
int main() {
    std::printf("SKIPPED (exit 77): this build has no OpenCL backend; the multi-device thermal pool equivalence "
                "gate did NOT run.\n");
    return 77;
}
#else
#include "gpu/opencl_config.h"
#include "gpu/thermal_gpu_pool.h"
#include "gpu/thermal_opencl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <vector>

using gpu::opencl::OpenCLDeviceInfo;
using gpu::opencl::ThermalOpenCLSolver;

namespace {

/// First OpenCL CPU device on any platform. False if there is none or it also reports a GPU type.
bool cpuDevice(OpenCLDeviceInfo& d) {
    cl_uint np = 0;
    if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) return false;
    std::vector<cl_platform_id> ps(np);
    clGetPlatformIDs(np, ps.data(), nullptr);
    for (auto p : ps) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> ds(nd);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_CPU, nd, ds.data(), nullptr);
        d.device_id = ds[0];
        d.platform_id = p;
        char buf[256] = {0};
        clGetDeviceInfo(ds[0], CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
        d.name = buf;
        clGetDeviceInfo(ds[0], CL_DEVICE_TYPE, sizeof(d.type), &d.type, nullptr);
        clGetDeviceInfo(ds[0], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(d.global_mem_size), &d.global_mem_size, nullptr);
        d.available = true;
        return (d.type & CL_DEVICE_TYPE_CPU) && !(d.type & CL_DEVICE_TYPE_GPU);
    }
    return false;
}

/// A small lunar problem. Density and contact conductivity grade with depth over H = 0.06 m between
/// the surface and deep values of Hayne et al. (2017), Table A1, on 23 nodes (top layer 3.3 mm,
/// growth 1.3). Absorbed flux is amp max(0, cos(2 pi t/P + phase)) with P = 29.53 d and per-facet
/// amp of 120-320 W m^-2 and phase. Every seventh facet has zero flux, so only the interior heat
/// flow (0.016 W m^-2) heats it. The solve has two phases as in the driver: 24 steps of P/24, then
/// 60 output steps of P/60.
struct Problem {
    size_t nf = 0, nl = 0;
    int eq_steps = 24, out_steps = 60;
    float eq_dt = 106310.1f, out_dt = 42524.0f;
    std::vector<float> z, rho, kc, T0, flux;   // [l*nf+f], flux [t*nf+f]
};

Problem makeProblem(size_t nf) {
    Problem P;
    P.nf = nf;
    P.z.push_back(0.0f);
    double dz = 3.308e-3, zz = 0.0;
    while (P.z.size() < 23) { zz += dz; P.z.push_back(static_cast<float>(zz)); dz *= 1.30; }
    P.nl = P.z.size();
    P.rho.resize(P.nl * nf); P.kc.resize(P.nl * nf); P.T0.resize(P.nl * nf);
    const int nt = P.eq_steps + P.out_steps;
    P.flux.resize(static_cast<size_t>(nt) * nf);
    for (size_t f = 0; f < nf; ++f) {
        const double amp = (f % 7 == 0) ? 0.0 : 120.0 + 200.0 * static_cast<double>((f * 2654435761u) % 1000) / 1000.0;
        const double ph = 2.0 * M_PI * static_cast<double>((f * 40503u) % 997) / 997.0;
        const double Tm = std::pow((0.5 * amp + 0.016) / (0.95 * 5.670374419e-8), 0.25);
        for (size_t l = 0; l < P.nl; ++l) {
            const double e = std::exp(-P.z[l] / 0.06);
            P.rho[l * nf + f] = static_cast<float>(1800.0 + (1100.0 - 1800.0) * e);
            P.kc[l * nf + f] = static_cast<float>(3.4e-3 + (7.4e-4 - 3.4e-3) * e);
            P.T0[l * nf + f] = static_cast<float>(std::max(25.0, Tm * 0.75 + 5.0 * P.z[l]));
        }
        for (int t = 0; t < nt; ++t) {
            const double tt = (t < P.eq_steps) ? t * P.eq_dt
                                               : P.eq_steps * P.eq_dt + (t - P.eq_steps) * P.out_dt;
            const double c = std::cos(2.0 * M_PI * tt / 2551442.8 + ph);
            P.flux[static_cast<size_t>(t) * nf + f] = static_cast<float>(c > 0 ? amp * c : 0.0);
        }
    }
    return P;
}

/// Facets [s, s + n) of a layer-major array [l*nf + f], as a layer-major array of n facets.
std::vector<float> slice(const std::vector<float>& a, size_t nf, size_t nl, size_t s, size_t n) {
    std::vector<float> o(n * nl);
    for (size_t l = 0; l < nl; ++l)
        for (size_t f = 0; f < n; ++f) o[l * n + f] = a[l * nf + s + f];
    return o;
}

/// Output frames [t*nf + f], final column T and its compensation term T_lo [l*nf + f], and
/// write counts.
struct Result {
    std::vector<float> out, T, T_lo;
    std::vector<int> writes;   // per face: how many batches wrote it
};

/// A Result filled with NaN and zero write counts.
Result alloc(const Problem& P) {
    Result R;
    R.out.assign(static_cast<size_t>(P.out_steps) * P.nf, NAN);
    R.T.assign(P.nl * P.nf, NAN);
    R.T_lo.assign(P.nl * P.nf, NAN);
    R.writes.assign(P.nf, 0);
    return R;
}

/// Solve facets [start, start + n) on solver s and store the results in R, with the calls in the
/// driver's order (run_batch_on_solver, two-phase branch). Emissivity 0.95, heat flow
/// 0.016 W m^-2, Hayne et al. (2017) heat capacity polynomial, chi = 2.7.
bool runBatch(ThermalOpenCLSolver& s, const Problem& P, size_t start, size_t n, Result& R, bool comp) {
    const size_t nf = P.nf, nl = P.nl;
    std::vector<float> em(n, 0.95f), Td(n, 250.0f), Qb(n, 0.016f);
    s.uploadMeshData(P.z, slice(P.rho, nf, nl, start, n), slice(P.kc, nf, nl, start, n), em, Td, Qb);
    s.setMaterialParams(-3.6125f, {2.7431f, 2.3616e-3f, -1.2340e-5f, 8.9093e-9f},
                        2.7f / (350.0f * 350.0f * 350.0f), 5.670374419e-8f, 0);
    s.uploadInitialTemperature(slice(P.T0, nf, nl, start, n));
    std::vector<float> feq(static_cast<size_t>(P.eq_steps) * n), fout(static_cast<size_t>(P.out_steps) * n);
    for (int t = 0; t < P.eq_steps; ++t)
        for (size_t f = 0; f < n; ++f) feq[t * n + f] = P.flux[static_cast<size_t>(t) * nf + start + f];
    for (int t = 0; t < P.out_steps; ++t)
        for (size_t f = 0; f < n; ++f) fout[t * n + f] = P.flux[static_cast<size_t>(P.eq_steps + t) * nf + start + f];
    const std::vector<float> fnext(fout.begin(), fout.begin() + static_cast<std::ptrdiff_t>(n));
    std::vector<float> discard, out;
    s.solvePersistentMultipleCycles(feq, discard, P.eq_steps, P.eq_dt, 0, nullptr, 0, -1, nullptr, nullptr,
                                    nullptr, &fnext);
    if (!s.lastSolveOk()) return false;
    s.solvePersistentMultipleCycles(fout, out, P.out_steps, P.out_dt, 0);
    if (!s.lastSolveOk()) return false;
    std::vector<float> Tall, Tlo;
    s.downloadAllTemps(Tall);
    if (comp) s.downloadAllTempsLo(Tlo);
    const size_t act = s.activeFaceCount();
    if (act != n || Tall.size() != act * nl || (comp && Tlo.size() != act * nl)) {
        std::fprintf(stderr, "  batch at %zu: active %zu != batch %zu or download size wrong\n", start, act, n);
        return false;
    }
    for (int t = 0; t < P.out_steps; ++t)
        for (size_t f = 0; f < n; ++f) R.out[static_cast<size_t>(t) * nf + start + f] = out[t * n + f];
    for (size_t l = 0; l < nl; ++l)
        for (size_t f = 0; f < n; ++f) {
            R.T[l * nf + start + f] = Tall[l * act + f];
            R.T_lo[l * nf + start + f] = comp ? Tlo[l * act + f] : 0.0f;
        }
    for (size_t f = 0; f < n; ++f) ++R.writes[start + f];   // batches never overlap, so no race on a face
    return true;
}

/// True if two arrays have the same size and bytes. NaN compares equal to the same NaN.
bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int g_fail = 0;
/// Print one check result and count a failure.
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// The single-device reference: a new solver for each batch, batches in order.
Result serial(const OpenCLDeviceInfo& dev, const Problem& P, size_t batch, bool comp) {
    gpu::opencl::ThermalOpenCLConfig sc;
    sc.work_group_size = 1;   // CPU device limit for this kernel
    Result R = alloc(P);
    for (size_t s = 0; s < P.nf; s += batch) {
        const size_t n = std::min(batch, P.nf - s);
        ThermalOpenCLSolver solver(n, P.nl, sc);
        if (!solver.initialize(dev) || !runBatch(solver, P, s, n, R, comp)) {
            check(false, "serial reference batch at face " + std::to_string(s));
            break;
        }
    }
    return R;
}

}  // namespace

int main() {
    OpenCLDeviceInfo dev;
    if (!cpuDevice(dev)) {
        std::printf("SKIPPED (exit 77): no OpenCL CPU device on this host; the multi-device pool equivalence gate "
                    "did NOT run.\n");
        return 77;
    }
    std::printf("test_gpu_pool_cpu_equivalence: OpenCL CPU device '%s' (type CPU; no GPU is selected)\n",
                dev.name.c_str());
    const size_t batch = 1000;
    gpu::opencl::ThermalOpenCLConfig sc;
    sc.work_group_size = 1;
    for (const bool comp : {false, true}) {
        gpu::opencl::setColumnCompensated(comp);   // read when a solver builds its program
        for (const size_t nf : {size_t{3000}, size_t{3001}, size_t{4801}}) {
            const Problem P = makeProblem(nf);
            const size_t nb = (nf + batch - 1) / batch;
            std::printf("%s column, %zu faces, batch %zu (%zu batches, last %zu):\n", comp ? "compensated" : "float32",
                        nf, batch, nb, nf - (nb - 1) * batch);
            const Result ref = serial(dev, P, batch, comp);
            if (nf == 3001) {
                // 3. Launch boundaries change no value: the same serial run with every session cut
                // into launches of at most 7 output steps. By default the first launch has at most
                // 50 steps and later ones are sized from the timed cost per step.
                const char* pin = std::getenv("PTM_MAX_TIMESTEPS_PER_DISPATCH");
                if (pin && *pin) {
                    std::printf("  [SKIP] split-inertness check: PTM_MAX_TIMESTEPS_PER_DISPATCH=%s pins the ceiling, "
                                "so the 7-step override cannot apply. Unset it to run this check.\n", pin);
                    ++g_fail;   // a check that cannot run counts as a failure
                } else {
                    gpu::opencl::setDispatchCeilingOverride(7);
                    const Result split = serial(dev, P, batch, comp);
                    gpu::opencl::setDispatchCeilingOverride(0);   // back to the profile / default ceiling
                    check(sameBits(split.out, ref.out) && sameBits(split.T, ref.T) && sameBits(split.T_lo, ref.T_lo),
                          "7-step sub-dispatches byte-identical to the default split");
                }
            }
            for (int nd = 1; nd <= 8; ++nd) {
                gpu::opencl::ThermalGPUPoolConfig pc;
                pc.devices.assign(static_cast<size_t>(nd), dev);
                pc.max_n_faces = batch;
                pc.n_layers = P.nl;
                pc.solver_config = sc;
                Result r = alloc(P);
                bool ran = true;
                {
                    gpu::opencl::ThermalGPUDevicePool pool(pc);
                    std::vector<std::future<bool>> fut;
                    for (size_t s = 0; s < nf; s += batch) {
                        const size_t n = std::min(batch, nf - s);
                        fut.push_back(pool.submit(n, [&P, &r, s, n, comp](ThermalOpenCLSolver& so, size_t) {
                            return runBatch(so, P, s, n, r, comp);
                        }));
                    }
                    for (auto& f : fut) ran = f.get() && ran;
                }
                size_t not_once = 0;
                for (int w : r.writes) not_once += (w != 1);
                const std::string tag = "N=" + std::to_string(nd) + ": ";
                check(ran, tag + "every batch ran");
                check(not_once == 0, tag + "each face written exactly once (" + std::to_string(not_once) +
                                         " faces written 0 or >1 times)");
                check(sameBits(r.out, ref.out) && sameBits(r.T, ref.T) && sameBits(r.T_lo, ref.T_lo),
                      tag + "frames, T and T_lo byte-identical to the serial path");
            }
        }
    }
    std::printf("%s (%d failed check(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
#endif  // PTM_GPU_OPENCL
