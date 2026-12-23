/**
 * @file test_pool_batch_size.cpp
 * @brief Unit test of radiation::planPoolBatchSize, the rule that sets the
 *        number of timesteps per multi-GPU radiosity dispatch
 *        (radiation.gpu_batch_size).
 *
 * The function is pure, so no GPU, file or environment is used. Covered:
 * host-RAM tiers (ample, tight, below the reserve), the host cost of 72 bytes
 * per face and step, rounding to a multiple of the device count (1-4 devices),
 * the sweep cap and the split into two batches, the floor, an explicit value
 * and the warning when it is raised to the floor, the environment budget, the
 * fallback when host memory is unknown, and invariants over a grid of inputs.
 * Exit status 0 when every check passes.
 */
#include "radiation_exchange.h"

#include <cstdio>
#include <string>

using radiation::PoolBatchInputs;
using radiation::PoolBatchPlan;
using radiation::planPoolBatchSize;

static int g_fail = 0, g_pass = 0;
// Count a pass, or print the condition and a formatted message and count a failure
#define CHECK(cond, ...) do { if (cond) { ++g_pass; } else { ++g_fail; \
    std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr size_t GiB = size_t{1} << 30;

/// Inputs for the automatic rule (no configured value), with avail_gib of
/// total_gib host memory free [GiB].
static PoolBatchInputs autoIn(int n_steps, int dev, size_t faces, size_t avail_gib,
                              size_t total_gib = 384) {
    PoolBatchInputs in;
    in.configured = 0; in.n_steps = n_steps; in.n_devices = dev; in.n_faces = faces;
    in.host_available_bytes = avail_gib * GiB; in.host_total_bytes = total_gib * GiB;
    return in;
}

/// True if any warning of the plan contains needle.
static bool hasWarning(const PoolBatchPlan& p, const char* needle) {
    for (const auto& w : p.warnings) if (w.find(needle) != std::string::npos) return true;
    return false;
}

int main() {
    const size_t kAGT = 1797542;   // a 1.8 M-face mesh
    // A 4,990-face mesh
    const size_t kW6h = 4990;

    // Host cost per timestep: 9 doubles (72 bytes) per face, not below the
    // 63 bytes per face the batch buffers occupy on a 1.8 M-face mesh
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 4, kAGT, 300));
        CHECK(p.bytes_per_step == 72 * kAGT, "bytes_per_step %zu", p.bytes_per_step);
        CHECK(radiation::kPoolHostBytesPerFaceStep >= 63,
              "per-step cost must cover the 63 B per face of the batch buffers");
    }

    // RAM tier ample, 312 steps: the whole sweep fits, so it is split into two
    // batches of 156, each at least kPoolOverlapMinSteps (150). The reserve is
    // 10% of 384 GiB.
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 4, kAGT, 300));
        CHECK(p.batch == 156 && p.n_dispatch == 2, "batch %d dispatch %d", p.batch, p.n_dispatch);
        CHECK(p.budget_source == "host RAM", "%s", p.budget_source.c_str());
        CHECK(p.reserve_bytes == static_cast<size_t>(0.10 * 384.0 * GiB), "reserve %zu", p.reserve_bytes);
        CHECK(p.warnings.empty(), "unexpected warning");
    }
    // 975 steps, same host: the budget 0.25 (300 - 38.4) GiB = 65.4 GiB affords
    // 542 steps, so two batches of 488 (975/2 rounded up to a multiple of 4)
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(975, 4, kAGT, 300));
        CHECK(p.affordable == 542, "affordable %lld", p.affordable);
        CHECK(p.batch == 488 && p.n_dispatch == 2, "batch %d dispatch %d", p.batch, p.n_dispatch);
        CHECK(p.batch * p.bytes_per_step <= p.budget_bytes, "over budget");
    }
    // RAM tier tight, 60 GiB free of 384: the budget 5.4 GiB affords 44 steps.
    // 312 steps need 8 batches of 39, rounded up to 40 (a multiple of 4, <= 44).
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 4, kAGT, 60));
        CHECK(p.affordable == 44, "affordable %lld", p.affordable);
        CHECK(p.batch == 40 && p.n_dispatch == 8, "batch %d dispatch %d", p.batch, p.n_dispatch);
        CHECK(p.batch % 4 == 0, "not a device multiple");
        CHECK(p.warnings.empty(), "unexpected warning");
    }
    // Below the reserve (30 GiB free, 38.4 GiB reserve): the floor 4 x 4 = 16
    // is used, with a warning
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 4, kAGT, 30));
        CHECK(p.affordable == 0, "affordable %lld", p.affordable);
        CHECK(p.batch == 16, "batch %d", p.batch);
        CHECK(hasWarning(p, "below the floor"), "floor use must warn");
    }
    // 64 GiB host, 40 GiB free: the reserve is 10% (6.4 GiB), and the budget
    // 8.4 GiB affords 69 steps, so 5 batches of 63, rounded up to 64
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 4, kAGT, 40, 64));
        CHECK(p.affordable == 69, "affordable %lld", p.affordable);
        CHECK(p.batch == 64 && p.n_dispatch == 5, "batch %d dispatch %d", p.batch, p.n_dispatch);
    }
    // The 4 GiB reserve minimum applies on a 16 GiB host
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(312, 2, kAGT, 10, 16));
        CHECK(p.reserve_bytes == 4 * GiB, "reserve %zu", p.reserve_bytes);
    }

    // Sweep cap and split rule on the 4,990-face mesh, 1080 steps: two batches of 540
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(1080, 4, kW6h, 300));
        CHECK(p.batch == 540 && p.n_dispatch == 2, "batch %d dispatch %d", p.batch, p.n_dispatch);
    }
    {   // fewer than 2 x 150 steps: whole sweep, one dispatch
        PoolBatchPlan p = planPoolBatchSize(autoIn(200, 4, kW6h, 300));
        CHECK(p.batch == 200 && p.n_dispatch == 1, "batch %d dispatch %d", p.batch, p.n_dispatch);
    }
    {   // 299 steps: halves of 150, so split, and 150 rounds up to 152 (a multiple of 4)
        PoolBatchPlan p = planPoolBatchSize(autoIn(299, 4, kW6h, 300));
        CHECK(p.batch == 152 && p.n_dispatch == 2, "batch %d dispatch %d", p.batch, p.n_dispatch);
    }
    {   // 298 steps: halves of 149, so the whole sweep in one batch
        PoolBatchPlan p = planPoolBatchSize(autoIn(298, 4, kW6h, 300));
        CHECK(p.batch == 298 && p.n_dispatch == 1, "batch %d dispatch %d", p.batch, p.n_dispatch);
    }

    // Device counts 1-4 at 975 steps: 488, or 489 for 3 devices
    {
        const int expect[5] = {0, 488, 488, 489, 488};
        for (int d = 1; d <= 4; ++d) {
            PoolBatchPlan p = planPoolBatchSize(autoIn(975, d, kAGT, 300));
            CHECK(p.batch == expect[d] && p.batch % d == 0 && p.n_dispatch == 2,
                  "d=%d batch %d dispatch %d", d, p.batch, p.n_dispatch);
        }
        // Tight tier, 3 devices: 44 affordable steps give 23 batches of 43. The
        // next multiple of 3, 45, exceeds the budget, so 43 is kept (uneven, with
        // the remainder rotated). 42 would need a 24th batch.
        PoolBatchPlan p = planPoolBatchSize(autoIn(975, 3, kAGT, 60));
        CHECK(p.affordable == 44 && p.batch == 43 && p.n_dispatch == 23,
              "batch %d aff %lld dispatch %d", p.batch, p.affordable, p.n_dispatch);
    }

    // Explicit values: used as given without consulting RAM, clamped to the
    // sweep, and raised to the floor (16) with a warning when below it
    {
        PoolBatchInputs in = autoIn(312, 4, kAGT, 300); in.configured = 96;
        PoolBatchPlan p = planPoolBatchSize(in);
        CHECK(p.batch == 96 && p.warnings.empty(), "batch %d", p.batch);
        CHECK(p.why == "radiation.gpu_batch_size", "%s", p.why.c_str());
        in.configured = 5000; p = planPoolBatchSize(in);
        CHECK(p.batch == 312 && p.n_dispatch == 1, "clamp to sweep: %d", p.batch);
        in.configured = 49; in.host_available_bytes = 1;   // explicit ignores RAM
        p = planPoolBatchSize(in);
        CHECK(p.batch == 49 && p.warnings.empty(), "explicit must not consult RAM: %d", p.batch);
        in.configured = 7; p = planPoolBatchSize(in);
        CHECK(p.batch == 16, "floor raise: %d", p.batch);
        CHECK(hasWarning(p, "below the pool floor"), "a raise to the floor must warn");
        CHECK(p.why.find("RAISED") != std::string::npos, "announce must not credit the config: %s", p.why.c_str());
        in.n_steps = 10; p = planPoolBatchSize(in);
        CHECK(p.batch == 10 && hasWarning(p, "below the pool floor"), "floor = sweep: %d", p.batch);
    }

    // Shape: whole steps per device only when that keeps the batch count and
    // the budget
    {   // The budget affords 49 of 312 steps on 4 devices: 7 batches, evened to
        // 45, rounded up to 48 (whole steps per device, same count, <= 49)
        PoolBatchInputs in = autoIn(312, 4, kAGT, 300); in.env_budget_mb = 6048;
        PoolBatchPlan p = planPoolBatchSize(in);
        CHECK(p.affordable == 49 && p.batch == 48 && p.n_dispatch == 7,
              "aff %lld batch %d dispatch %d", p.affordable, p.batch, p.n_dispatch);
        CHECK(p.why.find("whole steps per device") != std::string::npos, "%s", p.why.c_str());
        // Affords 45: rounding up to 48 would exceed the budget, so 45 is kept,
        // uneven, in 7 batches (44 would need 8). solveBatch rotates the remainder.
        in.env_budget_mb = 5555; p = planPoolBatchSize(in);
        CHECK(p.affordable == 45 && p.batch == 45 && p.n_dispatch == 7,
              "aff %lld batch %d dispatch %d", p.affordable, p.batch, p.n_dispatch);
        CHECK(p.why.find("uneven") != std::string::npos, "%s", p.why.c_str());
    }

    // Budget sources: PTM_RAD_POOL_BATCH_BUDGET_MB, and the fixed 4096 MiB
    // fallback, with a warning, when host memory is unknown
    {
        PoolBatchInputs in = autoIn(312, 4, kAGT, 300); in.env_budget_mb = 4096;
        PoolBatchPlan p = planPoolBatchSize(in);
        CHECK(p.budget_source == "PTM_RAD_POOL_BATCH_BUDGET_MB", "%s", p.budget_source.c_str());
        // 4096 MiB / (72 B x 1,797,542 faces) = 33 steps, so 10 batches of 32
        CHECK(p.affordable == 33 && p.batch == 32, "aff %lld batch %d", p.affordable, p.batch);
        PoolBatchInputs u = autoIn(312, 4, kAGT, 0, 0);   // query failed
        p = planPoolBatchSize(u);
        CHECK(p.budget_source == "fixed fallback" && hasWarning(p, "fixed 4096 MiB"),
              "unknown memory must warn: %s", p.budget_source.c_str());
    }

    // Edge cases: empty sweep, tiny sweep, zero faces
    {
        PoolBatchPlan p = planPoolBatchSize(autoIn(0, 4, kAGT, 300));
        CHECK(p.batch == 1, "empty sweep batch %d", p.batch);
        p = planPoolBatchSize(autoIn(3, 4, 10, 300));
        CHECK(p.batch == 3 && p.n_dispatch == 1, "tiny sweep %d", p.batch);
        p = planPoolBatchSize(autoIn(1000, 4, 0, 300));   // zero faces: no division by 0
        CHECK(p.batch >= 1 && p.batch <= 1000, "zero faces %d", p.batch);
    }

    // Invariants over a grid of inputs: the batch lies between the floor and the
    // sweep and the dispatch count matches it. Unless the floor was forced, the
    // batch fits the budget in the fewest batches it allows, and it is the whole
    // sweep or a multiple of the device count, unless rounding up would exceed
    // the budget or add a batch.
    {
        const int steps[] = {1, 5, 16, 17, 100, 149, 300, 301, 312, 720, 975, 1080, 8760};
        const size_t faces[] = {100, 4990, 509337, kAGT, 2400000, 12000000};
        const size_t avail[] = {0, 2, 8, 40, 60, 120, 300};
        int n = 0;
        for (int N : steps) for (size_t F : faces) for (size_t A : avail) for (int D = 1; D <= 4; ++D) {
            PoolBatchPlan p = planPoolBatchSize(autoIn(N, D, F, A));
            const int fl = std::min(N, 4 * D);
            bool ok = p.batch >= fl && p.batch <= N && p.n_dispatch == (N + p.batch - 1) / p.batch;
            const bool floored = hasWarning(p, "below the floor");
            if (!floored) ok = ok && (static_cast<size_t>(p.batch) * p.bytes_per_step <= p.budget_bytes);
            if (!floored) {   // fewest batches the budget allows (one more only for the split)
                const long long mb = std::min<long long>(N, p.affordable);
                long long nb = (N + mb - 1) / mb;
                if (nb == 1 && (N + 1) / 2 >= radiation::kPoolOverlapMinSteps) nb = 2;
                ok = ok && (p.n_dispatch == nb || p.batch == fl);
                // a device multiple unless rounding up would break the budget
                const int up = ((p.batch + D - 1) / D) * D;
                if (p.batch != N && p.batch % D != 0)
                    ok = ok && (static_cast<long long>(up) > p.affordable
                                || (N + up - 1) / up != p.n_dispatch);
            }
            if (!ok) { CHECK(ok, "N=%d F=%zu A=%zu D=%d -> batch %d", N, F, A, D, p.batch); }
            ++n;
        }
        CHECK(n > 0, "grid ran");
        std::printf("invariants checked over %d input combinations\n", n);
    }

    std::printf("test_pool_batch_size: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
