#pragma once
/**
 * @file face_orientation.h
 * @brief Which side of each facet is the surface, shared by the engine and the
 *        offline view-factor tool mc_ref_pp.
 *
 * A mesh may be wound into the body. A view-factor matrix traced along the raw
 * winding then describes the underside of the terrain, and the matrix's mesh
 * hash (built from facet areas) cannot detect it. Both programs therefore take
 * the facet sides from this header.
 *
 * The two rules are those of the illumination model:
 * radial_per_face (default) reverses a facet when c . n < 0, with c the facet
 * centroid and n the winding normal, as MeshUtils::ensureOutwardNormals does.
 * winding_majority (environment PTM_ILLUM_TRUE_NORMALS) keeps the winding and
 * chooses one sign per edge-connected component by a majority vote of c . n >= 0.
 * It falls back to radial_per_face when the number of edges traversed in the same
 * direction by two facets exceeds 1% of the facet count.
 *
 * @note The union-find, the edge consistency count and the vote are copies of the
 *       code in IlluminationModel. Change both together.
 */
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ptm { namespace orient {

/**
 * @brief Facet sides relative to the raw winding, and their digest.
 *
 * The digest is recorded by mc_ref_pp, copied into the provenance of the
 * assembled matrix, and compared with the engine's own digest before the engine
 * uses a matrix supplied through PTM_HMATRIX_VF_REPLACE.
 */
struct FaceOrientation {
    std::string rule;             // rule applied: "radial_per_face" or "winding_majority"
    std::string rule_requested;   // rule asked for by the caller
    std::vector<int8_t> sign;     // +1 keep raw winding, -1 reverse it
    size_t n_faces = 0;
    size_t n_reversed = 0;        // faces with sign -1
    size_t inconsistent = 0;      // same-direction edge pairs (winding_majority only)
    bool fell_back = false;       // winding_majority asked for, radial_per_face used
    uint64_t digest = 0;          // signDigest() over n_faces bytes (1 = keep, 0 = reverse)
};

/// True if PTM_ILLUM_TRUE_NORMALS starts with 1, t, T, y or Y, the parsing used by
/// the illumination model.
inline bool trueNormalsRequestedFromEnv() {
    if (const char* tn = std::getenv("PTM_ILLUM_TRUE_NORMALS"))
        return tn[0]=='1'||tn[0]=='t'||tn[0]=='T'||tn[0]=='y'||tn[0]=='Y';
    return false;
}

/// 64-bit FNV-1a hash of the signs, one byte per facet (1 keep, 0 reverse), with offset basis
/// 1469598103934665603 instead of the standard 14695981039346656037. Digests stored in matrix
/// provenance files use this value, so it must not change.
inline uint64_t signDigest(const std::vector<int8_t>& s) {
    uint64_t h = 1469598103934665603ULL;
    for (int8_t v : s) { h ^= static_cast<uint64_t>(v > 0 ? 1 : 0); h *= 1099511628211ULL; }
    return h;
}

/// The value as 16 lowercase hexadecimal digits.
inline std::string hex16(uint64_t v) {
    char b[17]; std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v));
    return std::string(b);
}

/**
 * @brief Side of every facet under the radial_per_face or winding_majority rule.
 *
 * @param V  Vertex positions in the body-centered frame. The radial test needs the
 *           body center at the origin.
 * @param F  Triangles, each indexable as F[i][0..2]
 * @param want_winding_majority  Ask for winding_majority, else radial_per_face
 * @return Per-facet signs relative to the raw winding, the rule used and the digest.
 */
template <class VArr, class FArr>
FaceOrientation computeFaceOrientation(const VArr& V, const FArr& F, bool want_winding_majority) {
    FaceOrientation r;
    const size_t nfc = F.size();
    r.n_faces = nfc;
    r.rule_requested = want_winding_majority ? "winding_majority" : "radial_per_face";
    r.sign.assign(nfc, 1);
    // Centroid and unit winding normal (v1 - v0) x (v2 - v0) of every facet
    std::vector<std::array<double,3>> nwv(nfc), ctr(nfc);
    for (size_t i = 0; i < nfc; ++i) {
        const auto& a = V[F[i][0]]; const auto& b = V[F[i][1]]; const auto& c = V[F[i][2]];
        ctr[i] = {{ (a[0]+b[0]+c[0])/3.0, (a[1]+b[1]+c[1])/3.0, (a[2]+b[2]+c[2])/3.0 }};
        const double e1[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
        const double e2[3] = { c[0]-a[0], c[1]-a[1], c[2]-a[2] };
        std::array<double,3> n = {{ e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2],
                                    e1[0]*e2[1]-e1[1]*e2[0] }};
        const double L = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        if (L > 0) { n[0]/=L; n[1]/=L; n[2]/=L; }
        nwv[i] = n;
    }
    bool use_majority = want_winding_majority;
    if (use_majority) {
        std::vector<int> parent(nfc);
        for (size_t i = 0; i < nfc; ++i) parent[i] = static_cast<int>(i);
        auto uf_find = [&parent](int x){ while (parent[x]!=x){ parent[x]=parent[parent[x]]; x=parent[x]; } return x; };
        auto uf_union = [&](int a,int b){ int ra=uf_find(a), rb=uf_find(b); if (ra!=rb) parent[ra]=rb; };
        // Join facets that share an edge into components. Two facets with a
        // consistent winding traverse their shared edge in opposite directions.
        // For an edge with more than two facets each is compared with the last.
        std::unordered_map<uint64_t,std::pair<int,int>> emap;
        emap.reserve(nfc*3);
        size_t inconsistent = 0;
        for (size_t i = 0; i < nfc; ++i) {
            const int vv[3] = { static_cast<int>(F[i][0]), static_cast<int>(F[i][1]), static_cast<int>(F[i][2]) };
            for (int e = 0; e < 3; ++e) {
                int s = vv[e], d = vv[(e+1)%3];
                int dir = (s < d) ? 1 : -1;
                uint32_t lo = static_cast<uint32_t>(s < d ? s : d);
                uint32_t hi = static_cast<uint32_t>(s < d ? d : s);
                uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
                auto it = emap.find(key);
                if (it == emap.end()) { emap.emplace(key, std::make_pair(static_cast<int>(i), dir)); }
                else {
                    uf_union(static_cast<int>(i), it->second.first);
                    if (it->second.second == dir) ++inconsistent;
                    it->second.first = static_cast<int>(i);
                }
            }
        }
        r.inconsistent = inconsistent;
        if (inconsistent > nfc / 100) {
            r.fell_back = true;            // the illumination model also uses the radial flip here
            use_majority = false;
        } else {
            // One sign per component, by majority vote of c . n >= 0
            std::unordered_map<int,long> vote;
            for (size_t i = 0; i < nfc; ++i) {
                const auto& c = ctr[i];
                double dr = c[0]*nwv[i][0] + c[1]*nwv[i][1] + c[2]*nwv[i][2];
                vote[uf_find(static_cast<int>(i))] += (dr >= 0.0) ? 1 : -1;
            }
            for (size_t i = 0; i < nfc; ++i)
                r.sign[i] = (vote[uf_find(static_cast<int>(i))] >= 0) ? 1 : -1;
        }
    }
    // radial_per_face: reverse every facet whose winding normal points toward the origin
    if (!use_majority) {
        for (size_t i = 0; i < nfc; ++i) {
            const auto& c = ctr[i];
            r.sign[i] = (c[0]*nwv[i][0] + c[1]*nwv[i][1] + c[2]*nwv[i][2] < 0.0) ? -1 : 1;
        }
    }
    r.rule = use_majority ? "winding_majority" : "radial_per_face";
    for (int8_t s : r.sign) if (s < 0) ++r.n_reversed;
    r.digest = signDigest(r.sign);
    return r;
}

}}  // namespace ptm::orient
