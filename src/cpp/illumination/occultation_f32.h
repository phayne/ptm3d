/**
 * @file occultation_f32.h
 * @brief Float32 copy of the occultation light curve of occultation.h, for a GPU port of the thermal kernel.
 *
 * Written in the subset of C++ that ports line by line to OpenCL C: float arithmetic, fixed-size
 * arrays, no allocation and no exceptions (design: docs/dev/occultation-gpu-design.md). occultation.h
 * is the definition, and tools/test_occultation_f32 compares this copy with it on the CPU. No engine
 * code calls it yet.
 *
 * Track layout per flagged interval: K + 1 nodes of 7 floats, Sun xyz and occulter xyz (target
 * body-fixed [km]) and the limb radius [km]. Times are seconds from the interval's first frame, so a
 * one-day interval is resolved to about 4 ms in float.
 *
 * @note Change together with occultation.h. It differs in these ways. The table lookup clamps
 *       rho to the table range instead of falling back to the ring integral, so the host must
 *       size the range. trackAt() needs n >= 4 nodes. faceContacts() needs n <= kMaxNodes nodes,
 *       does not test the two end nodes for an extremum, keeps at most kMaxContacts contacts and
 *       does not merge near-duplicates.
 */
#ifndef PTM_OCCULTATION_F32_H
#define PTM_OCCULTATION_F32_H

#include <cmath>

namespace ptm {
namespace occ {
namespace f32 {

static const int kMaxContacts = 8;   // contacts kept per face and interval
static const int kMaxNodes = 512;    // size of the node buffer in faceContacts(), n must not exceed it

inline float len3(const float* a) { return std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]); }

// Angle between two vectors [rad], 2 asin(|u_hat - v_hat|/2), as occultation.h angleBetween()
inline float angleBetween(const float* u, const float* v) {
    const float nu = len3(u), nv = len3(v);
    if (!(nu > 0.0f) || !(nv > 0.0f)) return 0.0f;
    const float d0 = u[0]/nu - v[0]/nv, d1 = u[1]/nu - v[1]/nv, d2 = u[2]/nu - v[2]/nv;
    const float h = 0.5f * std::sqrt(d0*d0 + d1*d1 + d2*d2);
    return 2.0f * std::asin(h < 1.0f ? h : 1.0f);
}

// Hidden fraction of a uniform disk, the band-coordinate lens of occultation.h hiddenFractionUniform()
inline float hiddenFractionUniform(float x, float rho) {
    if (!(rho > 0.0f)) return 0.0f;
    x = std::fabs(x);
    if (x >= 1.0f + rho) return 0.0f;
    if (x <= std::fabs(rho - 1.0f)) return (rho >= 1.0f) ? 1.0f : rho * rho;
    const float z = x - rho, s = x + rho;
    const float omz2 = (1.0f - z) * (1.0f + z);
    float c1 = (z * s + 1.0f) / (2.0f * x);
    c1 = c1 < -1.0f ? -1.0f : (c1 > 1.0f ? 1.0f : c1);
    float q = omz2 / (4.0f * x * rho);
    q = q < 0.0f ? 0.0f : q;
    float sq = std::sqrt(q);
    const float theta2 = 2.0f * std::asin(sq < 1.0f ? sq : 1.0f);
    float k = omz2 * (s * s - 1.0f);
    k = k < 0.0f ? 0.0f : k;
    const float area = std::acos(c1) + rho * rho * theta2 - 0.5f * std::sqrt(k);
    float B = area / 3.14159265358979f;
    return B < 0.0f ? 0.0f : (B > 1.0f ? 1.0f : B);
}

// Hidden fraction from the limb-darkened table, in the layout of HiddenFractionTable: n_rho rows of n_u
// values over u = (x - max(0, rho - 1)) / (rho + 1 - max(0, rho - 1)). t.v == nullptr selects the
// uniform law.
struct Table { const float* v = nullptr; int n_u = 0, n_rho = 0; float rho_lo = 0.0f, rho_hi = 0.0f; };
inline float hiddenFraction(float x, float rho, const Table& t) {
    if (!t.v) return hiddenFractionUniform(x, rho);
    x = std::fabs(x);
    if (x >= 1.0f + rho) return 0.0f;
    if (rho >= 1.0f && x <= rho - 1.0f) return 1.0f;
    float r = rho < t.rho_lo ? t.rho_lo : (rho > t.rho_hi ? t.rho_hi : rho);   // clamped, see the file note
    const float fj = (r - t.rho_lo) / (t.rho_hi - t.rho_lo) * (float)(t.n_rho - 1);
    int j = (int)fj; if (j >= t.n_rho - 1) j = t.n_rho - 2;
    const float wj = fj - (float)j;
    const float xlo = rho - 1.0f > 0.0f ? rho - 1.0f : 0.0f, xhi = rho + 1.0f;
    float u = (x - xlo) / (xhi - xlo);
    u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
    const float fi = u * (float)(t.n_u - 1);
    int i = (int)fi; if (i >= t.n_u - 1) i = t.n_u - 2;
    const float wi = fi - (float)i;
    const float* a = t.v + j * t.n_u;
    const float* b = t.v + (j + 1) * t.n_u;
    const float va = (1.0f - wi) * a[i] + wi * a[i + 1];
    const float vb = (1.0f - wi) * b[i] + wi * b[i + 1];
    return (1.0f - wj) * va + wj * vb;
}

// Geometry seen from one face, as occultation.h FaceGeom and faceGeometry()
struct Geom { float x, rho; int valid; };
inline Geom faceGeometry(const float* face, const float* sun, const float* occ, float r_sun, float r_occ) {
    Geom g; g.x = 0.0f; g.rho = 0.0f; g.valid = 0;
    // Face-relative vectors are formed before anything else: |sun| is 1e8-1e9 km and |face| about 1e3 km
    const float u[3] = {sun[0] - face[0], sun[1] - face[1], sun[2] - face[2]};
    const float v[3] = {occ[0] - face[0], occ[1] - face[1], occ[2] - face[2]};
    const float du = len3(u), dv = len3(v);
    if (!(du > r_sun) || !(dv > r_occ) || dv >= du) return g;
    if (u[0]*v[0] + u[1]*v[1] + u[2]*v[2] <= 0.0f) return g;
    const float a_s = std::asin(r_sun / du), a_j = std::asin(r_occ / dv);
    g.x = angleBetween(u, v) / a_s;
    g.rho = a_j / a_s;
    g.valid = 1;
    return g;
}
inline float visibleFraction(const Geom& g, const Table& t) { return g.valid ? 1.0f - hiddenFraction(g.x, g.rho, t) : 1.0f; }

// Positions at tau [s] from the first node by cubic Lagrange on n uniform nodes over span [s]. n >= 4.
inline void trackAt(const float* nodes, int n, float span, float tau, float* sun, float* occ, float* r) {
    const float h = span / (float)(n - 1);
    float f = tau / h;
    int j0;
    if (f <= 0.0f) { f = 0.0f; }
    if (f >= (float)(n - 1)) { f = (float)(n - 1); }
    j0 = (int)f - 1;
    if (j0 < 0) j0 = 0;
    if (j0 > n - 4) j0 = n - 4;
    const float u = f - (float)j0;
    float L[4];
    for (int a = 0; a < 4; ++a) {
        float l = 1.0f;
        for (int b = 0; b < 4; ++b) if (b != a) l *= (u - (float)b) / (float)(a - b);
        L[a] = l;
    }
    for (int c = 0; c < 3; ++c) { sun[c] = 0.0f; occ[c] = 0.0f; }
    *r = 0.0f;
    for (int a = 0; a < 4; ++a) {
        const float* p = nodes + 7 * (j0 + a);
        for (int c = 0; c < 3; ++c) { sun[c] += L[a] * p[c]; occ[c] += L[a] * p[3 + c]; }
        *r += L[a] * p[6];
    }
}

// Face geometry at tau [s]
inline Geom geomAt(const float* nodes, int n, float span, const float* face, float r_sun, float tau) {
    float s[3], o[3], r;
    trackAt(nodes, n, span, tau, s, o, &r);
    return faceGeometry(face, s, o, r_sun, r);
}
inline float bandS(const Geom& g) { return g.valid ? g.x - g.rho : 1e9f; }   // x - rho, large if invalid

// Contact times [s from the interval start], sorted, at most kMaxContacts, written to out. Returns the
// count. The algorithm of occultation.h faceContacts(): node scan, bisection (40 halvings), and
// golden-section search at interior extrema.
inline int faceContacts(const float* nodes, int n, float span, const float* face, float r_sun, float* out) {
    int nc = 0;
    const float h = span / (float)(n - 1);
    float ss[kMaxNodes];
    int any_ge1 = 0;
    for (int j = 0; j < n && j < kMaxNodes; ++j) {
        const Geom g = geomAt(nodes, n, span, face, r_sun, (j == n - 1) ? span : h * (float)j);
        ss[j] = bandS(g);
        if (g.valid && g.rho >= 1.0f) any_ge1 = 1;
    }
    const float levels[2] = {1.0f, -1.0f};
    for (int li = 0; li < (any_ge1 ? 2 : 1); ++li) {
        const float L = levels[li];
        for (int j = 0; j + 1 < n; ++j) {
            const float fa = ss[j] - L, fb = ss[j + 1] - L;
            if ((fa > 0.0f) != (fb > 0.0f) && nc < kMaxContacts) {
                float a = h * (float)j, b = (j + 1 == n - 1) ? span : h * (float)(j + 1);
                float va = fa;
                for (int it = 0; it < 40; ++it) {
                    const float m = 0.5f * (a + b);
                    const float vm = bandS(geomAt(nodes, n, span, face, r_sun, m)) - L;
                    if ((va > 0.0f) == (vm > 0.0f)) { a = m; va = vm; } else { b = m; }
                }
                out[nc++] = 0.5f * (a + b);
            }
        }
        for (int j = 1; j + 1 < n; ++j) {
            const int is_min = ss[j] <= ss[j - 1] && ss[j] <= ss[j + 1];
            const int is_max = ss[j] >= ss[j - 1] && ss[j] >= ss[j + 1];
            if (!is_min && !is_max) continue;
            const float sg = is_min ? 1.0f : -1.0f;
            float a = h * (float)(j - 1), b = h * (float)(j + 1);
            const float gr = 0.618033988f;
            float c = b - gr * (b - a), d = a + gr * (b - a);
            float fc = sg * bandS(geomAt(nodes, n, span, face, r_sun, c));
            float fd = sg * bandS(geomAt(nodes, n, span, face, r_sun, d));
            for (int it = 0; it < 40; ++it) {
                if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = sg * bandS(geomAt(nodes, n, span, face, r_sun, c)); }
                else         { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = sg * bandS(geomAt(nodes, n, span, face, r_sun, d)); }
            }
            const float te = 0.5f * (a + b);
            const float se = bandS(geomAt(nodes, n, span, face, r_sun, te)) - L;
            const float sa = ss[j - 1] - L, sb = ss[j + 1] - L;
            if ((se > 0.0f) != (sa > 0.0f) && (sa > 0.0f) == (sb > 0.0f) && nc + 2 <= kMaxContacts) {
                for (int side = 0; side < 2; ++side) {
                    float p = side ? te : h * (float)(j - 1), q = side ? h * (float)(j + 1) : te;
                    float vp = bandS(geomAt(nodes, n, span, face, r_sun, p)) - L;
                    for (int it = 0; it < 40; ++it) {
                        const float m = 0.5f * (p + q);
                        const float vm = bandS(geomAt(nodes, n, span, face, r_sun, m)) - L;
                        if ((vp > 0.0f) == (vm > 0.0f)) { p = m; vp = vm; } else { q = m; }
                    }
                    out[nc++] = 0.5f * (p + q);
                }
            }
        }
    }
    for (int i = 1; i < nc; ++i) { const float v = out[i]; int k = i - 1; while (k >= 0 && out[k] > v) { out[k + 1] = out[k]; --k; } out[k + 1] = v; }
    return nc;
}

// Integral over [a, b] [s from the interval start] of D~ (E - E~), with the pieces and rules of
// occultation.h correctionIntegral() and two smoothstep-mapped 8-point Gauss-Legendre panels per
// partial piece
inline float correctionIntegral(const float* nodes, int n, float span, const float* face, float r_sun, const Table& t,
                                const float* con, int nc, float D0, float D1, float E0, float E1, float a, float b) {
    static const float gx[8] = {-0.9602898565f, -0.7966664774f, -0.5255324099f, -0.1834346425f,
                                 0.1834346425f,  0.5255324099f,  0.7966664774f,  0.9602898565f};
    static const float gw[8] = {0.1012285363f, 0.2223810345f, 0.3137066459f, 0.3626837834f,
                                0.3626837834f, 0.3137066459f, 0.2223810345f, 0.1012285363f};
    if (!(b > a)) return 0.0f;
    const float inv = 1.0f / span;
    float acc = 0.0f, lo = a;
    int k = 0;
    while (k < nc && con[k] < a) ++k;
    while (lo < b) {
        float hi = b;
        const int cut = (k < nc && con[k] < b);
        if (cut) hi = con[k] > lo ? con[k] : lo;
        if (hi > lo) {
            const Geom gm = geomAt(nodes, n, span, face, r_sun, 0.5f * (lo + hi));
            const float sm = bandS(gm);
            const int partial = gm.valid && sm < 1.0f && !(gm.rho >= 1.0f && sm <= -1.0f);
            if (partial) {
                for (int q = 0; q < 2; ++q) {
                    const float s0 = 0.5f * (float)q, s1 = s0 + 0.5f;
                    for (int g = 0; g < 8; ++g) {
                        const float s = 0.5f * (s0 + s1) + 0.5f * (s1 - s0) * gx[g];
                        const float tt = lo + (hi - lo) * s * s * (3.0f - 2.0f * s);
                        const float w = (hi - lo) * 6.0f * s * (1.0f - s) * 0.5f * (s1 - s0) * gw[g];
                        const float al = tt * inv;
                        const float E = visibleFraction(geomAt(nodes, n, span, face, r_sun, tt), t);
                        acc += w * ((1.0f - al) * D0 + al * D1) * (E - ((1.0f - al) * E0 + al * E1));
                    }
                }
            } else {
                const float Ec = (gm.valid && gm.rho >= 1.0f && sm <= -1.0f) ? 0.0f : 1.0f;
                const float g1 = 0.5773502692f, c = 0.5f * (lo + hi), r = 0.5f * (hi - lo);
                const float ta = (c - r * g1) * inv, tb = (c + r * g1) * inv;
                acc += r * (((1.0f - ta) * D0 + ta * D1) * (Ec - ((1.0f - ta) * E0 + ta * E1)) +
                            ((1.0f - tb) * D0 + tb * D1) * (Ec - ((1.0f - tb) * E0 + tb * E1)));
            }
        }
        if (cut) { lo = hi; ++k; } else break;
    }
    return acc;
}

}  // namespace f32
}  // namespace occ
}  // namespace ptm

#endif  // PTM_OCCULTATION_F32_H
