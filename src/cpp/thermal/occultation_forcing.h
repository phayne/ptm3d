// occultation_forcing.h -- the thermal side of illumination.resolve_occultations.
//
// The plan (built once per run from the ephemeris, see buildOccultationPlan in ptm_thermal_sim.cpp)
// and the per-face arithmetic the thermal solvers apply inside a flagged interval. Header-only and
// free of engine state so the same definitions can be exercised by CPU unit tests and mirrored by a
// GPU kernel (docs/dev/occultation-gpu-design.md).
//
// Forcing inside a flagged interval [t_k, t_k+1] (alpha = (t - t_k)/Delta):
//   frames:   Q'(k) = Q(k) - P(k) + D_abs(k) E(k)
//             Q = the composed absorbed flux, P = its direct-absorbed part d (1 - A(d)) with d the
//             ray-traced direct flux, D_abs = D (1 - A(D)) with D the eclipse-free direct flux,
//             E = the analytic visible fraction (occultation.h).
//   between:  Q(t) = linear(Q'(k), Q'(k+1)) + D~(t) [E(t) - E~(t)]
//   substep [a, b]: linear interpolant at the midpoint + (1/(b - a)) Int_a^b D~ (E - E~) dt.
// Unflagged intervals and inactive faces take the existing code path untouched.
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

struct OccultationEvent {
    int first_iv = -1, last_iv = -1;   // flagged intervals [first_iv, last_iv]
    double t_in = 0.0, t_out = 0.0;    // ET at which the body-center separation enters/leaves the band
};

struct OccultationPlan {
    bool active = false;               // key ON and at least one interval flagged
    bool requested = false;            // key ON
    std::string primary;
    double r_sun_km = 0.0;
    HiddenFractionTable table;
    OcculterFigure figure;             // a == c: sphere
    bool figure_from_spice = false;
    std::vector<Vec3> face_km;         // face centers, km, body-fixed

    // Intervals (index t = [times[t], times[t+1]]), size total_time_steps - 1.
    std::vector<int> iv_track;         // -1: not flagged; else index into tracks
    std::vector<int> iv_event;         // event of a flagged or settle interval, -1 otherwise
    std::vector<char> iv_settle;       // legacy column step only: an unflagged interval inside 1 h of a contact
    std::vector<PositionTrack> tracks;
    std::vector<OccultationEvent> events;

    // Bracket frames of flagged intervals, size total_time_steps: -1 or a slot.
    std::vector<int> frame_slot;
    std::vector<Vec3> slot_sun, slot_occ;   // positions at the frame (km)
    std::vector<double> slot_reff;          // occulter limb radius at the frame (km)
    std::vector<std::vector<double>> slot_D_raw;   // eclipse-free direct flux (all faces); empty = the frame's own
    // Filled by the thermal driver's frame pass (whole mesh): per slot, per face.
    std::vector<std::vector<double>> slot_D_abs, slot_E;

    // Legacy column step: substep length inside the event span and the settling time after it.
    bool legacy_event_substeps = false;
    double event_substep_s = 60.0;
    double settle_s = 3600.0;

    // Diagnostics for the log/provenance.
    size_t n_intervals = 0, n_flagged = 0, n_settle = 0, n_retraced_frames = 0;
    std::string summary;

    int slotOf(int frame) const {
        return (frame >= 0 && static_cast<size_t>(frame) < frame_slot.size()) ? frame_slot[frame] : -1;
    }
    const PositionTrack* trackOf(int iv) const {
        if (!active || iv < 0 || static_cast<size_t>(iv) >= iv_track.size() || iv_track[iv] < 0) return nullptr;
        return &tracks[static_cast<size_t>(iv_track[iv])];
    }
    // Visible fraction of face f at bracket-frame slot s.
    double frameE(int s, size_t f) const {
        return visibleFraction(faceGeometry(face_km[f], slot_sun[s], slot_occ[s], r_sun_km, slot_reff[s]), table);
    }
    // Legacy column step: the time span inside interval iv that takes event substeps, [lo, hi] (ET);
    // false when none.
    bool eventSpan(int iv, double t0, double t1, double& lo, double& hi) const {
        if (!legacy_event_substeps || iv < 0 || static_cast<size_t>(iv) >= iv_event.size()) return false;
        const int e = iv_event[iv];
        if (e < 0) return false;
        lo = std::max(t0, events[e].t_in);
        hi = std::min(t1, events[e].t_out + settle_s);
        return hi > lo;
    }
};

// Substep edges of interval [t0, t1]. Default: n_default equal substeps. With an event span [lo, hi]
// (legacy column step only): the parts outside keep the default target length, the span takes
// substeps no longer than h_event. Returns absolute ETs, edges.front() == t0, edges.back() == t1.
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

// Per-face substep corrections for one flagged interval: avg[s] = (1/h_s) Int C dt over substep s.
// Returns false (and leaves avg untouched) when the face needs no correction in this interval: no
// sunlight at either frame, or an occultation phase that is constant (clear or total) throughout.
inline bool faceSubstepCorrections(const OccultationPlan& P, const PositionTrack& tr, size_t f,
                                   double D0, double D1, double E0, double E1,
                                   const std::vector<double>& edges, double* avg) {
    if (!(D0 > 0.0) && !(D1 > 0.0)) return false;
    const Vec3& fk = P.face_km[f];
    const std::vector<double> con = faceContacts(tr, fk, P.r_sun_km);
    if (con.empty()) {
        const Phase ph = phaseOf(faceGeometryAt(tr, fk, P.r_sun_km, 0.5 * (tr.t0 + tr.t1)));
        if (ph != Phase::Partial) return false;   // E constant (0 or 1) and equal at both frames
    }
    const int n = static_cast<int>(edges.size()) - 1;
    for (int s = 0; s < n; ++s) {
        const double a = edges[s], b = edges[s + 1];
        avg[s] = correctionIntegral(tr, fk, P.r_sun_km, P.table, con, D0, D1, E0, E1, a, b) / (b - a);
    }
    return true;
}

// Integral of the correction over a whole interval (the spin-up seed's cycle mean).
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
