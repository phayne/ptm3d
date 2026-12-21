/**
 * @file solver_disclosure.h
 * @brief Records which whole-mesh thermal solver ran and why, in the log and in provenance.txt.
 *
 * The streamed solver paths are chosen by an estimate of the illumination
 * memory, not by a configuration key. With chunked illumination storage, and
 * with radiation exchange and the GPU thermal solver off, the engine streams
 * when faces x steps x 8 bytes x 3 arrays exceeds 10 GiB (PTM_RAM_ILLUM_MAX_GB
 * overrides the threshold). Streaming changes where the absorbed flux comes
 * from, not the integrator: with use_simd_batch true the streamed path runs the
 * SIMD batch solver on flux composed per batch, and with use_simd_batch false
 * (--no-simd-batch) it runs the scalar solver. The caller computes the path
 * once, discloses it, and dispatches on the same value, so the record cannot
 * disagree with the branch taken.
 */

#ifndef PTM_SOLVER_DISCLOSURE_H
#define PTM_SOLVER_DISCLOSURE_H

#include <string>

namespace ptm {

/// Whole-mesh thermal solvers the engine can dispatch to, by entry point.
enum class ThermalSolverPath {
    Unset,            ///< Nothing disclosed yet
    CpuScalar,        ///< runThermalModelsForAllFaces
    CpuSimdBatch,     ///< runThermalModelsForAllFacesBatchSoA (default)
    CpuStreamed,      ///< runThermalModelsForAllFacesStreamed (scalar core)
    CpuStreamedBatch, ///< runThermalModelsForAllFacesBatchSoA with streamed flux (SIMD batch core)
    GpuPersistent     ///< runThermalModelsForAllFaces_GPU_Persistent
};

/**
 * @brief Human-readable label of a solver path, as printed in the banner.
 *
 * The location column recorder writes the same label into locations/<name>_depths.csv,
 * so that file and the log name the path from one table.
 *
 * @param p  Solver path
 * @return The label, or "none" for Unset.
 */
inline const char* thermalSolverPathName(ThermalSolverPath p) {
    switch (p) {
        case ThermalSolverPath::CpuScalar:        return "CPU scalar";
        case ThermalSolverPath::CpuSimdBatch:     return "CPU SIMD batch";
        case ThermalSolverPath::CpuStreamed:      return "CPU streamed (scalar core)";
        case ThermalSolverPath::CpuStreamedBatch: return "CPU streamed SIMD batch";
        case ThermalSolverPath::GpuPersistent:    return "GPU persistent";
        case ThermalSolverPath::Unset:            break;
    }
    return "none";
}

/// Why a solver path was taken.
enum class ThermalSolverReason {
    Unset,            ///< Nothing disclosed yet
    ConfigFlag,       ///< An explicit request (thermal.use_gpu, --no-simd-batch)
    Default,          ///< No request, the default applied
    MemoryThreshold   ///< The illumination memory estimate exceeded the streaming threshold
};

/**
 * @brief Solver of the selective re-thermal in radiation coupling.
 *
 * The re-thermal solves a subset of faces again after each radiosity pass, so
 * it sets the final temperatures of those faces. It has its own dispatch and
 * its own fallback from GPU to CPU.
 */
enum class RethermalPath {
    NotRun,           ///< No radiation coupling, or no face selected
    GpuSelectedFaces, ///< runThermalForSelectedFaces_GPU
    CpuScalarFaces,   ///< runThermalModelWithMatchedTimes, per selected face
    CpuSimdBatchFaces ///< runThermalModelsForAllFacesBatchSoA on the selected faces
};

/**
 * @brief Record the whole-mesh thermal solver and print the banner on the first call.
 *
 * solveWholeMeshThermal runs more than once when the equilibration indirect
 * flux is used, so a repeat with the same path prints nothing. A repeat with a
 * different path prints a warning, and the record becomes "mixed".
 *
 * @param path                  The value the dispatch switches on
 * @param reason                How the path was chosen
 * @param detail                One line naming the deciding quantity (estimate and
 *                              threshold, flag name). Written to provenance.txt as is,
 *                              so it must not contain a newline.
 * @param simd_batch_requested  The effective use_simd_batch setting
 */
void discloseThermalSolverPath(ThermalSolverPath path,
                               ThermalSolverReason reason,
                               const std::string& detail,
                               bool simd_batch_requested);

/**
 * @brief Record the solver of the radiation-coupling re-thermal.
 *
 * A repeat with the same path prints nothing. A different path, such as a
 * fallback from GPU to CPU between coupling iterations, prints a warning and
 * the record becomes "mixed".
 *
 * @param path    Re-thermal solver
 * @param detail  One line on why it was chosen
 */
void discloseRethermalPath(RethermalPath path, const std::string& detail);

/// Stable identifier of a solver path for provenance.txt ("cpu_simd_batch", "cpu_streamed", ...).
const char* thermalSolverPathId(ThermalSolverPath p);
/// Name of the function a solver path calls.
const char* thermalSolverEntryPoint(ThermalSolverPath p);
/**
 * @brief Identifier of the time integrator a path runs.
 *
 * CpuStreamed reports "cpu_scalar" and CpuStreamedBatch reports
 * "cpu_simd_batch", the integrators of the corresponding non-streamed paths.
 * GpuPersistent reports "gpu_opencl_float32".
 *
 * @param p  Solver path
 * @return "cpu_scalar", "cpu_simd_batch", "gpu_opencl_float32", or "none" for Unset.
 */
const char* thermalSolverCoreId(ThermalSolverPath p);
/// Stable identifier of a selection reason ("config_flag", "default", "memory_threshold").
const char* thermalSolverReasonId(ThermalSolverReason r);
/// Stable identifier of a re-thermal path ("gpu_selected_faces", ..., "not_run").
const char* rethermalPathId(RethermalPath p);

/**
 * @brief Caveat token for a solver path, or "none".
 *
 * The only caveat is a scalar integrator run in place of a requested SIMD
 * batch solver (CpuStreamed with simd_batch_requested true). The engine's
 * dispatch does not produce that pair. The banner and provenance.txt both call
 * this function, so they report the same token.
 *
 * @param p                     Solver path
 * @param simd_batch_requested  The effective use_simd_batch setting
 * @return "cpu_scalar_integrator_substituted_for_requested_simd_batch" for that
 *         pair, otherwise "none".
 */
const char* thermalSolverCaveats(ThermalSolverPath p, bool simd_batch_requested);

// Recorded values, for the provenance writer and for checks by callers
/// First whole-mesh solver path disclosed (Unset if none).
ThermalSolverPath   recordedThermalSolverPath();
/// Reason recorded with it.
ThermalSolverReason recordedThermalSolverReason();
/// Detail line recorded with it, with the detail of any later path appended.
std::string         recordedThermalSolverDetail();
/// First re-thermal path disclosed (NotRun if none).
RethermalPath       recordedRethermalPath();

/**
 * @brief Append the thermal-solver record to <output_dir>/provenance.txt.
 *
 * The rest of provenance.txt is written before the solve, so that a run that
 * fails in the solver still has one, and the solver path is known only after
 * dispatch. If no path was disclosed, a warning names the likely cause (a
 * solver entry point without a discloseThermalSolverPath() call) and the keys
 * are written as "none".
 *
 * @param output_dir  Run directory holding provenance.txt
 * @return False, with a warning, if the file cannot be appended to or closed.
 */
bool appendThermalSolverProvenance(const std::string& output_dir);

/// Clear the record, for tests that exercise more than one path in one process.
void resetThermalSolverDisclosureForTest();

}  // namespace ptm

#endif  // PTM_SOLVER_DISCLOSURE_H
