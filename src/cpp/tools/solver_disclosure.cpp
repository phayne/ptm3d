/**
 * @file solver_disclosure.cpp
 * @brief Records and reports the thermal solver path (see solver_disclosure.h).
 */

#include "solver_disclosure.h"

#include <fstream>
#include <iostream>

namespace ptm {
namespace {

/// The disclosed whole-mesh and re-thermal solver paths of this run.
struct Record {
    ThermalSolverPath   path   = ThermalSolverPath::Unset;
    ThermalSolverReason reason = ThermalSolverReason::Unset;
    std::string         detail;
    bool                simd_batch_requested = false;
    bool                mixed = false;   // more than one path ran

    RethermalPath rethermal        = RethermalPath::NotRun;
    std::string   rethermal_detail;
    bool          rethermal_mixed  = false;
};

/**
 * @brief The process-wide record.
 *
 * Global because the dispatch and the provenance writer are far apart in
 * main() with no shared object. Not thread-safe: every call is made from
 * main() outside any parallel region.
 *
 * @return The record, created on first use.
 */
Record& record() {
    static Record r;
    return r;
}

/// Separator line of the banner
const char* kRule =
    "=======================================================================";

}  // namespace

const char* thermalSolverPathId(ThermalSolverPath p) {
    switch (p) {
        case ThermalSolverPath::CpuScalar:        return "cpu_scalar";
        case ThermalSolverPath::CpuSimdBatch:     return "cpu_simd_batch";
        case ThermalSolverPath::CpuStreamed:      return "cpu_streamed";
        case ThermalSolverPath::CpuStreamedBatch: return "cpu_streamed_simd_batch";
        case ThermalSolverPath::GpuPersistent:    return "gpu_persistent";
        case ThermalSolverPath::Unset:            break;
    }
    return "none";
}

const char* thermalSolverEntryPoint(ThermalSolverPath p) {
    switch (p) {
        case ThermalSolverPath::CpuScalar:     return "runThermalModelsForAllFaces";
        case ThermalSolverPath::CpuSimdBatch:  return "runThermalModelsForAllFacesBatchSoA";
        case ThermalSolverPath::CpuStreamed:   return "runThermalModelsForAllFacesStreamed";
        case ThermalSolverPath::CpuStreamedBatch:
            return "runThermalModelsForAllFacesBatchSoA(streamed)";
        case ThermalSolverPath::GpuPersistent: return "runThermalModelsForAllFaces_GPU_Persistent";
        case ThermalSolverPath::Unset:         break;
    }
    return "none";
}

const char* thermalSolverCoreId(ThermalSolverPath p) {
    switch (p) {
        // The scalar streamed path reads flux on demand and loops the same
        // runThermalModelWithMatchedTimes as the scalar path
        case ThermalSolverPath::CpuStreamed:
        case ThermalSolverPath::CpuScalar:     return "cpu_scalar";
        // The streamed SIMD batch path fills a flux tile per batch through the
        // same AbsorbedFluxComposer and runs the same ThermalBatchSoA integrator
        case ThermalSolverPath::CpuStreamedBatch:
        case ThermalSolverPath::CpuSimdBatch:  return "cpu_simd_batch";
        case ThermalSolverPath::GpuPersistent: return "gpu_opencl_float32";
        case ThermalSolverPath::Unset:         break;
    }
    return "none";
}

const char* thermalSolverReasonId(ThermalSolverReason r) {
    switch (r) {
        case ThermalSolverReason::ConfigFlag:      return "config_flag";
        case ThermalSolverReason::Default:         return "default";
        case ThermalSolverReason::MemoryThreshold: return "memory_threshold";
        case ThermalSolverReason::Unset:           break;
    }
    return "none";
}

const char* rethermalPathId(RethermalPath p) {
    switch (p) {
        case RethermalPath::GpuSelectedFaces: return "gpu_selected_faces";
        case RethermalPath::CpuScalarFaces:   return "cpu_scalar_selected_faces";
        case RethermalPath::CpuSimdBatchFaces: return "cpu_simd_batch_selected_faces";
        case RethermalPath::NotRun:           break;
    }
    return "not_run";
}

const char* thermalSolverCaveats(ThermalSolverPath p, bool simd_batch_requested) {
    // A scalar integrator in place of a requested SIMD batch solver. The engine
    // sends that request to CpuStreamedBatch, so this pair is not produced
    // today. The check stays so that a new caller cannot make the substitution
    // without it being reported. Every other path runs the integrator asked for.
    if (p == ThermalSolverPath::CpuStreamed && simd_batch_requested) {
        return "cpu_scalar_integrator_substituted_for_requested_simd_batch";
    }
    return "none";
}

/// Banner label of a path, from the table in solver_disclosure.h.
static const char* pathLabel(ThermalSolverPath p) {
    return thermalSolverPathName(p);
}

void discloseThermalSolverPath(ThermalSolverPath path,
                               ThermalSolverReason reason,
                               const std::string& detail,
                               bool simd_batch_requested) {
    Record& r = record();

    if (r.path != ThermalSolverPath::Unset) {
        if (r.path == path) return;   // repeat solve with the equilibration indirect flux
        // A second, different path: warn and record both
        std::cerr << "\n[thermal-solver] WARNING: this run dispatched MORE THAN ONE "
                     "whole-mesh thermal solver:\n"
                  << "[thermal-solver]   first: " << pathLabel(r.path)
                  << " (" << thermalSolverEntryPoint(r.path) << ")\n"
                  << "[thermal-solver]   then:  " << pathLabel(path)
                  << " (" << thermalSolverEntryPoint(path) << ")\n"
                  << "[thermal-solver]   Two solvers contributed to the output field, so "
                     "no single path id describes it and any comparison against a "
                     "single-path run is unattributable.\n"
                  << "[thermal-solver]   provenance.txt will record this as 'mixed'."
                  << std::endl;
        r.mixed = true;
        r.detail += "; then " + std::string(thermalSolverPathId(path)) + ": " + detail;
        return;
    }

    r.path   = path;
    r.reason = reason;
    r.detail = detail;
    r.simd_batch_requested = simd_batch_requested;

    std::cout << "\n" << kRule << "\n"
              << "[thermal-solver] PATH:   " << pathLabel(path)
              << "  (" << thermalSolverEntryPoint(path) << ")\n"
              << "[thermal-solver] REASON: " << detail << "\n";

    if (path == ThermalSolverPath::CpuStreamed) {
        // The streamed path applies the configured angular albedo, writes the
        // effective_albedo statistic and includes the equilibration indirect
        // flux, as the scalar path does. The note states the equivalence.
        std::cout
            << "[thermal-solver] NOTE:   this is the CPU SCALAR path with an on-demand flux\n"
            << "[thermal-solver]         getter in front of it. It composes absorbed flux through\n"
            << "[thermal-solver]         the same AbsorbedFluxComposer and loops the same integrator\n"
            << "[thermal-solver]         (runThermalModelWithMatchedTimes), and its output is\n"
            << "[thermal-solver]         BYTE-IDENTICAL to a --no-simd-batch run of the same config.\n";
        if (simd_batch_requested) {
            // Not produced by the engine's dispatch. Kept for the reason given
            // in thermalSolverCaveats().
            std::cout
                << "[thermal-solver] WARNING: use_simd_batch is true for this run, but this\n"
                << "[thermal-solver]         streamed entry point does not honor it. The SIMD\n"
                << "[thermal-solver]         batch solver was NOT used. Raise the streaming\n"
                << "[thermal-solver]         threshold (PTM_RAM_ILLUM_MAX_GB) above the\n"
                << "[thermal-solver]         estimate above to keep the SIMD batch solver.\n";
        }
    }
    if (path == ThermalSolverPath::CpuStreamedBatch) {
        // Crossing the memory threshold changes the source of the flux, not the integrator
        std::cout
            << "[thermal-solver] NOTE:   the illumination is streamed, the SOLVER is NOT\n"
            << "[thermal-solver]         substituted. This is runThermalModelsForAllFacesBatchSoA --\n"
            << "[thermal-solver]         the same SIMD batch integrator, seed, surface BC and\n"
            << "[thermal-solver]         bottom BC a non-streamed default run uses -- reading its\n"
            << "[thermal-solver]         forcing from one 8-face x N-step tile per batch, composed\n"
            << "[thermal-solver]         on demand through the same AbsorbedFluxComposer, instead\n"
            << "[thermal-solver]         of from a materialized face x timestep array. Identical by\n"
            << "[thermal-solver]         construction; measured byte-identical (whole run directory)\n"
            << "[thermal-solver]         to the non-streamed run on two configs -- the 12,800-face\n"
            << "[thermal-solver]         80N crater and a 81,920-face lunar ico6. To check it here,\n"
            << "[thermal-solver]         re-run with PTM_RAM_ILLUM_MAX_GB above the estimate above\n"
            << "[thermal-solver]         and diff the output directories.\n";
    }
    // Printed for every path, from the function the provenance key uses
    std::cout << "[thermal-solver] CAVEATS: "
              << thermalSolverCaveats(path, simd_batch_requested) << "\n";
    std::cout << kRule << "\n" << std::endl;
}

void discloseRethermalPath(RethermalPath path, const std::string& detail) {
    Record& r = record();
    if (r.rethermal != RethermalPath::NotRun) {
        if (r.rethermal == path) return;
        std::cerr << "[thermal-solver] WARNING: the radiation-coupling re-thermal changed "
                     "solver mid-run: " << rethermalPathId(r.rethermal) << " -> "
                  << rethermalPathId(path) << " (" << detail << ").\n"
                  << "[thermal-solver]   provenance.txt will record this as 'mixed'."
                  << std::endl;
        r.rethermal_mixed = true;
        r.rethermal_detail += "; then " + std::string(rethermalPathId(path)) + ": " + detail;
        return;
    }
    r.rethermal        = path;
    r.rethermal_detail = detail;
    std::cout << "[thermal-solver] RE-THERMAL (radiation coupling): "
              << rethermalPathId(path) << " -- " << detail << std::endl;
}

ThermalSolverPath   recordedThermalSolverPath()   { return record().path; }
ThermalSolverReason recordedThermalSolverReason() { return record().reason; }
std::string         recordedThermalSolverDetail() { return record().detail; }
RethermalPath       recordedRethermalPath()       { return record().rethermal; }

bool appendThermalSolverProvenance(const std::string& output_dir) {
    const Record& r = record();

    if (r.path == ThermalSolverPath::Unset) {
        // A solve ran without a disclosure: a solver entry point lacks the call.
        // The keys are still written, as "none".
        std::cerr << "[thermal-solver] WARNING: no thermal solver disclosed its path; "
                     "provenance.txt will say 'none'.\n"
                     "  A solver entry point was probably added without a "
                     "discloseThermalSolverPath() call."
                  << std::endl;
    }

    const std::string path = output_dir + "/provenance.txt";
    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::cerr << "[thermal-solver] WARNING: cannot append the solver record to "
                  << path << "; this run's directory will not say which solver ran."
                  << std::endl;
        return false;
    }

    auto kv = [&out](const char* k, const std::string& v) { out << k << '=' << v << '\n'; };

    kv("thermal_solver_path",
       r.mixed ? "mixed" : thermalSolverPathId(r.path));
    kv("thermal_solver_entry_point",
       r.mixed ? "mixed" : thermalSolverEntryPoint(r.path));
    kv("thermal_solver_core",
       r.mixed ? "mixed" : thermalSolverCoreId(r.path));
    kv("thermal_solver_selected_by",
       r.mixed ? "mixed" : thermalSolverReasonId(r.reason));
    kv("thermal_solver_reason", r.detail.empty() ? "none" : r.detail);
    kv("thermal_solver_simd_batch_requested", r.simd_batch_requested ? "true" : "false");
    // Same function as the banner. See thermalSolverCaveats().
    kv("thermal_solver_caveats",
       r.mixed ? "mixed"
               : thermalSolverCaveats(r.path, r.simd_batch_requested));
    kv("thermal_rethermal_path",
       r.rethermal_mixed ? "mixed" : rethermalPathId(r.rethermal));
    kv("thermal_rethermal_reason",
       r.rethermal_detail.empty() ? "none" : r.rethermal_detail);

    out.close();
    if (!out) {
        std::cerr << "[thermal-solver] WARNING: " << path
                  << " failed to close cleanly after the solver record." << std::endl;
        return false;
    }
    return true;
}

void resetThermalSolverDisclosureForTest() { record() = Record(); }

}  // namespace ptm
