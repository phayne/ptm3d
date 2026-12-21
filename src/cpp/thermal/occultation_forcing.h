/**
 * @file occultation_forcing.h
 * @brief Absorbed solar flux during an occultation of the Sun, for the thermal solvers.
 *
 * Holds the occultation plan, built once per run from the ephemeris
 * (buildOccultationPlan in ptm_thermal_sim.cpp), and the per-face forcing applied
 * inside a flagged interval [t_k, t_k+1], with alpha = (t - t_k)/Delta.
 * At the frames, Q'(k) = Q(k) - P(k) + D_abs(k) E(k). Q is the absorbed flux,
 * P = d (1 - A(d)) its direct part with d the ray-traced direct flux,
 * D_abs = D (1 - A(D)) with D the direct flux without the occultation, and E the
 * analytic visible fraction of the solar disk (illumination/occultation.h).
 * Between frames, Q(t) = linear(Q'(k), Q'(k+1)) + D~(t) [E(t) - E~(t)], with D~
 * and E~ the linear interpolants of D_abs and E. A substep [a, b] takes the linear
 * interpolant at its midpoint plus (1/(b - a)) Int_a^b D~ (E - E~) dt.
 * Unflagged intervals and inactive faces take the standard path.
 *
 * @note Header-only and free of engine state, so CPU unit tests use the same
 *       definitions and a GPU kernel can mirror them (docs/dev/occultation-gpu-design.md).
 */
#ifndef PTM_OCCULTATION_FORCING_H
#define PTM_OCCULTATION_FORCING_H

#include "../illumination/occultation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace ptm {
namespace occ {

/// One occultation: its flagged intervals and the times it enters and leaves the band.
struct OccultationEvent {
    int first_iv = -1, last_iv = -1;   // flagged intervals [first_iv, last_iv]
    double t_in = 0.0, t_out = 0.0;    // ephemeris time [s] at which the body-center separation enters and leaves the band
};

/// Occultation intervals, positions and per-face forcing for one run.
struct OccultationPlan {
    bool active = false;               // illumination.resolve_occultations on and at least one interval flagged
    bool requested = false;            // illumination.resolve_occultations on
    std::string primary;               // occulting body
    double r_sun_km = 0.0;             // solar radius [km]
    HiddenFractionTable table;
    OcculterFigure figure;             // a == c is a sphere
    bool figure_from_spice = false;
    std::vector<Vec3> face_km;         // face centers, body-fixed [km]

    // Intervals: index t is [times[t], times[t+1]], size total_time_steps - 1.
    std::vector<int> iv_track;         // -1: not flagged, else index into tracks
    std::vector<int> iv_event;         // event of a flagged or settling interval, -1 otherwise
    std::vector<char> iv_settle;       // legacy column step only: an unflagged interval within settle_s after an event
    std::vector<PositionTrack> tracks;
    std::vector<OccultationEvent> events;

    // Frames that bracket flagged intervals, size total_time_steps: -1 or a slot.
    std::vector<int> frame_slot;
    std::vector<Vec3> slot_sun, slot_occ;   // Sun and occulter positions at the frame [km]
    std::vector<double> slot_reff;          // occulter limb radius at the frame [km]
    // Direct flux without the occultation at the frame, all faces. Empty: the frame's own
    // direct flux is used.
    std::vector<std::vector<double>> slot_D_raw;   // [W m^-2]
    // Per slot and face, filled by the frame pass of the thermal driver over the whole mesh
    std::vector<std::vector<double>> slot_D_abs, slot_E;

    // Legacy column step: substep length inside the event span and settling time after it [s]
    bool legacy_event_substeps = false;
    double event_substep_s = 60.0;
    double settle_s = 3600.0;

    // Diagnostics for the log and provenance
    size_t n_intervals = 0, n_flagged = 0, n_settle = 0, n_retraced_frames = 0;
    std::string summary;

    /// Slot of a frame, or -1 if the frame brackets no flagged interval.
    int slotOf(int frame) const {
        return (frame >= 0 && static_cast<size_t>(frame) < frame_slot.size()) ? frame_slot[frame] : -1;
    }
    /// Position track of interval iv, or null if the interval is not flagged.
    const PositionTrack* trackOf(int iv) const {
        if (!active || iv < 0 || static_cast<size_t>(iv) >= iv_track.size() || iv_track[iv] < 0) return nullptr;
        return &tracks[static_cast<size_t>(iv_track[iv])];
    }
    /// Visible fraction of the solar disk from face f at frame slot s.
    double frameE(int s, size_t f) const {
        return visibleFraction(faceGeometry(face_km[f], slot_sun[s], slot_occ[s], r_sun_km, slot_reff[s]), table);
    }
    /// Legacy column step: the span [lo, hi] (ephemeris time [s]) of interval [t0, t1] that
    /// takes event substeps. Returns false when there is none.
    bool eventSpan(int iv, double t0, double t1, double& lo, double& hi) const {
        if (!legacy_event_substeps || iv < 0 || static_cast<size_t>(iv) >= iv_event.size()) return false;
        const int e = iv_event[iv];
        if (e < 0) return false;
        lo = std::max(t0, events[e].t_in);
        hi = std::min(t1, events[e].t_out + settle_s);
        return hi > lo;
    }
};

/// Substep edges of interval [t0, t1] [s], with edges.front() == t0 and edges.back() == t1.
/// Without an event span there are n_default equal substeps. With a span [lo, hi] (legacy
/// column step only), the parts outside it take substeps of about target_dt and the span
/// takes substeps of at most h_event.
inline void substepEdges(double t0, double t1, int n_default, bool has_span, double lo, double hi,
                         double target_dt, double h_event, std::vector<double>& edges) {
    edges.clear();
    edges.push_back(t0);
    if (!has_span) {
        for (int s = 1; s < n_default; ++s) edges.push_back(t0 + (t1 - t0) * s / n_default);
        edges.push_back(t1);
        return;
    }
    auto addPiece = [&](double a, double b, double h) {
        if (!(b > a)) return;
        const int n = std::max(1, static_cast<int>(std::ceil((b - a) / h - 1e-9)));
        for (int s = 1; s < n; ++s) edges.push_back(a + (b - a) * s / n);
        edges.push_back(b);
    };
    addPiece(t0, lo, target_dt);
    addPiece(lo, hi, h_event);
    addPiece(hi, t1, target_dt);
    if (edges.back() != t1) edges.back() = t1;
}

/// Correction to the absorbed flux of face f in each substep of a flagged interval,
/// avg[s] = (1/h_s) Int D~ (E - E~) dt over substep s [W m^-2]. D0, D1 [W m^-2] and E0, E1
/// are D_abs and E at the bracketing frames. Returns false and leaves avg unchanged when
/// the face needs no correction: no sunlight at either frame, or a phase that stays clear
/// or total over the interval.
inline bool faceSubstepCorrections(const OccultationPlan& P, const PositionTrack& tr, size_t f,
                                   double D0, double D1, double E0, double E1,
                                   const std::vector<double>& edges, double* avg) {
    if (!(D0 > 0.0) && !(D1 > 0.0)) return false;
    const Vec3& fk = P.face_km[f];
    const std::vector<double> con = faceContacts(tr, fk, P.r_sun_km);
    if (con.empty()) {
        const Phase ph = phaseOf(faceGeometryAt(tr, fk, P.r_sun_km, 0.5 * (tr.t0 + tr.t1)));
        if (ph != Phase::Partial) return false;   // E is 0 or 1 throughout and equal at both frames
    }
    const int n = static_cast<int>(edges.size()) - 1;
    for (int s = 0; s < n; ++s) {
        const double a = edges[s], b = edges[s + 1];
        avg[s] = correctionIntegral(tr, fk, P.r_sun_km, P.table, con, D0, D1, E0, E1, a, b) / (b - a);
    }
    return true;
}

/// Integral of the correction over the whole interval [J m^-2], for the cycle mean used by
/// the spin-up seed.
inline double faceIntervalIntegral(const OccultationPlan& P, const PositionTrack& tr, size_t f,
                                   double D0, double D1, double E0, double E1) {
    if (!(D0 > 0.0) && !(D1 > 0.0)) return 0.0;
    const Vec3& fk = P.face_km[f];
    const std::vector<double> con = faceContacts(tr, fk, P.r_sun_km);
    if (con.empty() && phaseOf(faceGeometryAt(tr, fk, P.r_sun_km, 0.5 * (tr.t0 + tr.t1))) != Phase::Partial)
        return 0.0;
    return correctionIntegral(tr, fk, P.r_sun_km, P.table, con, D0, D1, E0, E1, tr.t0, tr.t1);
}

}  // namespace occ
}  // namespace ptm

#endif  // PTM_OCCULTATION_FORCING_H
