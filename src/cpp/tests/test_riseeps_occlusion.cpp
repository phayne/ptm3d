/**
 * @file test_riseeps_occlusion.cpp
 * @brief Test of the rise-epsilon shadow test against the offset ray origin on a sunlit wall.
 *
 * The rise-epsilon test of IlluminationModel (traceOccludedRiseEps, riseEpsMarch) is copied here
 * and run on a small Embree scene. The ray starts at the centroid of the source facet with
 * tnear = 0 and no offset. A hit counts as an occluder only if it rises
 * dz = (P_hit - c_src) . n_src >= h_eps = rise_keps * edge above the source facet plane. Lower
 * hits are taken as relief of the facet's own surface and the march continues past them.
 *
 * Scene: a vertical source wall (normal +x, edges about 2 mm) lit by a Sun 6.8 deg above the
 * horizon toward +x, so the incidence on the wall is near normal. Parallel walls at x = X rise
 * exactly X out of the source plane. h_eps = 0.2 x 2.5 mm = 0.5 mm. Checks:
 * (A) The offset origin (fc + 2 cm n + 1 cm s, tnear 1 cm) starts about 30 mm off the wall, past a
 *     rim that rises 2.47 mm, so the wall is lit where it should be shadowed.
 * (B) A neighbor rising 0.12 mm (dz < h_eps) is skipped, so a bare wall shows no self-shadowing.
 * (C) The 2.47 mm rim (dz >= h_eps) is found and the wall is shadowed.
 * (D) A real occluder rising only 0.10 mm (dz < h_eps) is skipped and the wall is lit. A test on
 *     the rise of one hit point cannot tell such an occluder from relief of the facet's own
 *     surface. This is a limitation of the method, and the test records it as the expected result.
 * (E) The multi-hit refinement (PTM_ILLUM_RISE_EPS2): a tilted occluder entered near its low edge
 *     (hit-point rise about 0.2 mm) but with a vertex 3 mm above the plane blocks the ray when the
 *     float64 crossing is inside the triangle. It still finds the rim and adds no self-shadowing.
 * Pass: every check passes (exit 0).
 *
 * The test has no CMake target and does not link the engine. With Embree 4 in /usr/local:
 *   DEVELOPER_DIR=/Library/Developer/CommandLineTools clang++ -std=c++17 -O2 -I/usr/local/include \
 *       src/cpp/tests/test_riseeps_occlusion.cpp /usr/local/lib/libembree4.dylib \
 *       -o /tmp/test_riseeps_occlusion && /tmp/test_riseeps_occlusion
 * @note The rise tests here are copies of the engine's. Change them together.
 */
#include <embree4/rtcore.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>

using V3 = std::array<float,3>;

/// Unit vector to the Sun at azimuth +x and elevation el_deg [deg], with up = +z. A wall with
/// normal +x sees it at incidence cos(i) = cos(el), near 1.
static std::array<double,3> sunDir(double el_deg) {
    double e = el_deg * M_PI / 180.0;
    return {{ std::cos(e), 0.0, std::sin(e) }};
}

/// Vertices of each primitive of the last scene built, g_tri[prim] = {A, B, C}, for the
/// multi-hit test (the engine keeps face_verts_local_ for the same purpose).
static std::vector<std::array<std::array<double,3>,3>> g_tri;

/// Scene of the source wall (prim 0, plane x = 0, normal +x) and one parallel wall at each x in
/// wall_x [m], two triangles each, in that order. A hit on the wall at x = X has
/// dz = t (d . n) = X.
static RTCScene buildScene(RTCDevice dev, const std::vector<double>& wall_x) {
    RTCScene scene = rtcNewScene(dev);
    rtcSetSceneFlags(scene, RTC_SCENE_FLAG_ROBUST);
    RTCGeometry geom = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);

    std::vector<V3> verts;
    std::vector<std::array<unsigned,3>> tris;
    g_tri.clear();
    auto addTri = [&](V3 a, V3 b, V3 c) {
        unsigned i0 = (unsigned)verts.size(); verts.push_back(a);
        unsigned i1 = (unsigned)verts.size(); verts.push_back(b);
        unsigned i2 = (unsigned)verts.size(); verts.push_back(c);
        tris.push_back({i0,i1,i2});
        g_tri.push_back({{ {{a[0],a[1],a[2]}}, {{b[0],b[1],b[2]}}, {{c[0],c[1],c[2]}} }});
    };
    // prim 0: source wall at x = 0, centroid (0,0,0), normal +x, edges 2-3.2 mm
    addTri({0,-0.001f,-0.001f}, {0,0.001f,-0.001f}, {0,0,0.002f});
    // Each wall spans +/-5 mm in y and z, so the ray from the centroid, which reaches x = X at
    // z = X tan(el) < 0.3 mm, hits it
    for (double x : wall_x) {
        float xf = (float)x;
        addTri({xf,-0.005f,-0.005f}, {xf,0.005f,-0.005f}, {xf,0.005f,0.005f});
        addTri({xf,-0.005f,-0.005f}, {xf,0.005f,0.005f}, {xf,-0.005f,0.005f});
    }
    V3* vb = (V3*)rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                                          sizeof(V3), verts.size());
    for (size_t i=0;i<verts.size();++i) vb[i]=verts[i];
    unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                                                      sizeof(unsigned)*3, tris.size());
    for (size_t i=0;i<tris.size();++i){ ib[i*3]=tris[i][0]; ib[i*3+1]=tris[i][1]; ib[i*3+2]=tris[i][2]; }
    rtcCommitGeometry(geom);
    rtcAttachGeometry(scene, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(scene);
    return scene;
}

/// Scene of the source wall (prim 0) and one tilted occluder (prim 1) that the ray from the
/// centroid crosses near its low edge (hit-point rise about 0.2 mm, below h_eps) while its far
/// vertex rises 3 mm. The single-hit test skips it and the multi-hit refinement blocks on it.
static RTCScene buildSceneTilted(RTCDevice dev) {
    RTCScene scene = rtcNewScene(dev);
    rtcSetSceneFlags(scene, RTC_SCENE_FLAG_ROBUST);
    RTCGeometry geom = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    std::vector<V3> verts; std::vector<std::array<unsigned,3>> tris;
    g_tri.clear();
    auto addTri = [&](V3 a, V3 b, V3 c) {
        unsigned i0=(unsigned)verts.size(); verts.push_back(a);
        unsigned i1=(unsigned)verts.size(); verts.push_back(b);
        unsigned i2=(unsigned)verts.size(); verts.push_back(c);
        tris.push_back({i0,i1,i2});
        g_tri.push_back({{ {{a[0],a[1],a[2]}}, {{b[0],b[1],b[2]}}, {{c[0],c[1],c[2]}} }});
    };
    addTri({0,-0.001f,-0.001f}, {0,0.001f,-0.001f}, {0,0,0.002f});            // prim 0: source wall
    // prim 1: low edge AB at x = 0.2 mm (z = 0), far vertex C at x = 3 mm (z = 10 mm). The ray from
    // the origin, 6.8 deg above +x, crosses it near AB at x of about 0.21 mm.
    addTri({0.0002f,-0.005f,0.0f}, {0.0002f,0.005f,0.0f}, {0.003f,0.0f,0.010f});
    V3* vb=(V3*)rtcSetNewGeometryBuffer(geom,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,sizeof(V3),verts.size());
    for(size_t i=0;i<verts.size();++i) vb[i]=verts[i];
    unsigned* ib=(unsigned*)rtcSetNewGeometryBuffer(geom,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,sizeof(unsigned)*3,tris.size());
    for(size_t i=0;i<tris.size();++i){ ib[i*3]=tris[i][0]; ib[i*3+1]=tris[i][1]; ib[i*3+2]=tris[i][2]; }
    rtcCommitGeometry(geom); rtcAttachGeometry(scene,geom); rtcReleaseGeometry(geom); rtcCommitScene(scene);
    return scene;
}

/// Closest hit of a ray: whether it hit, the primitive, and the distance [m].
struct Hit { bool hit; unsigned prim; float t; };
/// Closest hit along d (normalized here) from o, beyond tnear [m].
static Hit nearestHit(RTCScene s, std::array<double,3> o, std::array<double,3> d, float tnear) {
    double dl = std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    RTCRayHit rh{};
    rh.ray.org_x=(float)o[0]; rh.ray.org_y=(float)o[1]; rh.ray.org_z=(float)o[2];
    rh.ray.dir_x=(float)(d[0]/dl); rh.ray.dir_y=(float)(d[1]/dl); rh.ray.dir_z=(float)(d[2]/dl);
    rh.ray.tnear=tnear; rh.ray.tfar=1e30f; rh.ray.mask=0xFFFFFFFFu;
    rh.hit.geomID=RTC_INVALID_GEOMETRY_ID; rh.hit.primID=RTC_INVALID_GEOMETRY_ID;
    RTCIntersectArguments a; rtcInitIntersectArguments(&a); a.flags=RTC_RAY_QUERY_FLAG_INCOHERENT;
    rtcIntersect1(s, &rh, &a);
    return { rh.hit.geomID!=RTC_INVALID_GEOMETRY_ID, rh.hit.primID, rh.ray.tfar };
}

/// Offset-origin shadow test of the illumination model with its 1 cm floor: origin
/// fc + 2 cm n + 1 cm s, tnear 1 cm, occluded if anything is hit.
static bool occludedBuggy(RTCScene s, std::array<double,3> fc, std::array<double,3> n,
                          std::array<double,3> sd) {
    double dl = std::sqrt(sd[0]*sd[0]+sd[1]*sd[1]+sd[2]*sd[2]);
    std::array<double,3> shat = {sd[0]/dl, sd[1]/dl, sd[2]/dl};
    const double eps_n = 0.02, eps_d = 0.01;   // 2x and 1x the 1 cm floor [m]
    std::array<double,3> o = { fc[0]+n[0]*eps_n+shat[0]*eps_d,
                               fc[1]+n[1]*eps_n+shat[1]*eps_d,
                               fc[2]+n[2]*eps_n+shat[2]*eps_d };
    return nearestHit(s, o, sd, 0.01f).hit;
}

/// Rise-epsilon test as in riseEpsMarch: march from the centroid with tnear = 0, skipping the
/// source primitive and every hit with dz = t (d . n_src) < h_eps. The first hit with
/// dz >= h_eps is an occluder. Reports its primitive and dz and the largest dz skipped [m].
/// At most 64 steps, and a step that does not advance tnear ends the march as lit.
static bool occludedRiseEps(RTCScene s, std::array<double,3> fc, std::array<double,3> sd,
                            std::array<double,3> ns, unsigned src, double h_eps,
                            unsigned& occ_prim, double& occ_dz, double& max_skip_dz) {
    double dl = std::sqrt(sd[0]*sd[0]+sd[1]*sd[1]+sd[2]*sd[2]);
    std::array<double,3> dh = {sd[0]/dl, sd[1]/dl, sd[2]/dl};
    double dir_dot_n = dh[0]*ns[0]+dh[1]*ns[1]+dh[2]*ns[2];
    float tnear = 0.0f; occ_prim = RTC_INVALID_GEOMETRY_ID; occ_dz = 0.0; max_skip_dz = 0.0;
    for (int it=0; it<64; ++it) {
        Hit h = nearestHit(s, fc, sd, tnear);
        if (!h.hit) return false;                       // clear to the sun
        double dz = (double)h.t * dir_dot_n;
        if (h.prim==src || dz < h_eps) {                // source facet or its relief: march past it
            if (h.prim != src) max_skip_dz = std::max(max_skip_dz, dz);
            float tn = h.t + std::max(h.t*1e-4f, 1e-6f);
            if (!(tn > tnear)) return false;
            tnear = tn; continue;
        }
        occ_prim = h.prim; occ_dz = dz; return true;    // occluder, rises >= h_eps out of the plane
    }
    return false;
}

/// Rise-epsilon test with the multi-hit refinement (PTM_ILLUM_RISE_EPS2), as in riseEpsMarch.
/// The same march, but a low hit on another primitive (dz < h_eps) still blocks if the triangle
/// has a vertex at least h_eps above the source plane and the float64 crossing
/// (Moller-Trumbore) has smallest barycentric coordinate > bary_eps.
static bool occludedRiseEps2(RTCScene s, std::array<double,3> fc, std::array<double,3> sd,
                             std::array<double,3> ns, unsigned src, double h_eps, double bary_eps) {
    double dl = std::sqrt(sd[0]*sd[0]+sd[1]*sd[1]+sd[2]*sd[2]);
    std::array<double,3> dh = {sd[0]/dl, sd[1]/dl, sd[2]/dl};
    double dir_dot_n = dh[0]*ns[0]+dh[1]*ns[1]+dh[2]*ns[2];
    float tnear = 0.0f;
    for (int it=0; it<64; ++it) {
        Hit h = nearestHit(s, fc, sd, tnear);
        if (!h.hit) return false;
        double dz = (double)h.t * dir_dot_n;
        bool self_or_low = (h.prim==src) || (dz < h_eps);
        if (self_or_low && h.prim!=src && h.prim < g_tri.size()) {
            const auto& tv = g_tri[h.prim];
            double tri_max = -1e300;
            for (int k=0;k<3;++k){
                double rk=(tv[k][0]-fc[0])*ns[0]+(tv[k][1]-fc[1])*ns[1]+(tv[k][2]-fc[2])*ns[2];
                if(rk>tri_max) tri_max=rk;
            }
            if (tri_max >= h_eps) {
                const auto&A=tv[0]; const auto&B=tv[1]; const auto&C=tv[2];
                double e1x=B[0]-A[0],e1y=B[1]-A[1],e1z=B[2]-A[2];
                double e2x=C[0]-A[0],e2y=C[1]-A[1],e2z=C[2]-A[2];
                double px=dh[1]*e2z-dh[2]*e2y, py=dh[2]*e2x-dh[0]*e2z, pz=dh[0]*e2y-dh[1]*e2x;
                double det=e1x*px+e1y*py+e1z*pz;
                if (std::fabs(det)>1e-30){
                    double invd=1.0/det;
                    double sx=fc[0]-A[0],sy=fc[1]-A[1],sz=fc[2]-A[2];
                    double u=(sx*px+sy*py+sz*pz)*invd;
                    double qx=sy*e1z-sz*e1y, qy=sz*e1x-sx*e1z, qz=sx*e1y-sy*e1x;
                    double vv=(dh[0]*qx+dh[1]*qy+dh[2]*qz)*invd;
                    double bmin=std::min(u,std::min(vv,1.0-u-vv));
                    if (bmin > bary_eps) self_or_low = false;   // interior crossing: occluder
                }
            }
        }
        if (self_or_low) {
            float tn=h.t+std::max(h.t*1e-4f,1e-6f); if(!(tn>tnear)) return false; tnear=tn; continue;
        }
        return true;
    }
    return false;
}

/// dz [m] of the first hit on a primitive other than the source, to check the rise of each wall.
static bool firstNonSrcDz(RTCScene s, std::array<double,3> fc, std::array<double,3> sd,
                          std::array<double,3> ns, unsigned src, double& dz_out) {
    double dl = std::sqrt(sd[0]*sd[0]+sd[1]*sd[1]+sd[2]*sd[2]);
    std::array<double,3> dh = {sd[0]/dl, sd[1]/dl, sd[2]/dl};
    double dir_dot_n = dh[0]*ns[0]+dh[1]*ns[1]+dh[2]*ns[2];
    float tnear=0.0f;
    for (int it=0; it<64; ++it) {
        Hit h = nearestHit(s, fc, sd, tnear);
        if (!h.hit) return false;
        if (h.prim==src) { float tn=h.t+std::max(h.t*1e-4f,1e-6f); if(!(tn>tnear)) return false; tnear=tn; continue; }
        dz_out = (double)h.t * dir_dot_n; return true;
    }
    return false;
}

int main() {
    RTCDevice dev = rtcNewDevice("");

    const std::array<double,3> fc = {0,0,0};              // source centroid, the ray origin
    const std::array<double,3> n  = {1,0,0};              // wall normal, toward the Sun
    const auto sd = sunDir(6.8);                          // low Sun, near-normal on the wall
    const unsigned src = 0;                               // source wall primID
    // h_eps = rise_keps * local_edge, with the default k = 0.2 and a 2.5 mm facet edge
    const double local_edge = 0.0025;                     // 2.5 mm facet
    const double rise_keps  = 0.2;
    const double h_eps = rise_keps * local_edge;          // 0.5 mm

    // Wall rises: relief of the source surface 0.12 mm, rim 2.47 mm, near-coplanar occluder 0.10 mm
    const double X_SELF = 0.00012, X_RIM = 0.00247, X_NEAR = 0.00010;

    RTCScene sRim   = buildScene(dev, {X_SELF, X_RIM});   // relief and rim
    RTCScene sSelf  = buildScene(dev, {X_SELF});          // relief only (self-shadowing check)
    RTCScene sNear  = buildScene(dev, {X_NEAR});          // near-coplanar occluder, below h_eps
    RTCScene sOpen  = buildScene(dev, {});                // bare wall
    RTCScene sRimO  = buildScene(dev, {X_RIM});           // rim only (dz check)

    int pass=0, fail=0;
    auto check=[&](const char* name, bool got, bool want){
        if(got==want){++pass; printf("  PASS %-56s (%s)\n",name,got?"SHADOWED":"lit");}
        else {++fail; printf("  FAIL %-56s got %s want %s\n",name,got?"SHADOWED":"lit",want?"SHADOWED":"lit");}
    };
    auto checkd=[&](const char* name, double got, double lo, double hi){
        if(got>=lo && got<=hi){++pass; printf("  PASS %-56s (%.4f mm in [%.3f,%.3f])\n",name,got*1000,lo*1000,hi*1000);}
        else {++fail; printf("  FAIL %-56s got %.4f mm want [%.3f,%.3f]\n",name,got*1000,lo*1000,hi*1000);}
    };

    printf("Rise-epsilon occlusion test (steep sunward wall, 6.8deg sun; h_eps = %.1f x %.1f mm = %.2f mm)\n",
           rise_keps, local_edge*1000, h_eps*1000);

    // The rise dz of the relief and of the rim, on either side of h_eps
    double dz_self=0, dz_rim=0;
    firstNonSrcDz(sSelf, fc, sd, n, src, dz_self);
    firstNonSrcDz(sRimO, fc, sd, n, src, dz_rim);
    printf("-- out-of-plane rise dz (the physical discriminator; self-relief << h_eps << real rim) --\n");
    checkd("self-relief neighbor rise dz (expect ~0.12 mm, < h_eps)", dz_self, 0.00008, 0.00016);
    checkd("real rim occluder rise dz (expect ~2.47 mm, >= h_eps)",   dz_rim,  0.00230, 0.00260);

    // Rim present: the wall is in shadow
    printf("-- rim occluder PRESENT (correct = SHADOWED) --\n");
    // (A) The offset origin starts past the 2.47 mm rim, so the wall is wrongly lit
    bool leak = occludedBuggy(sRim, fc, n, sd);
    check("BUGGY offset (2cm n + 1cm s, tnear 1cm) -> LEAK (lit)", leak, false);
    printf("     [buggy offset lifts the origin ~29 mm off the wall plane -> above the 2.47 mm rim: %s]\n",
           leak?"SHADOWED":"lit (the diagnosed leak)");
    // (B) and (C) Rise epsilon skips the 0.12 mm relief and blocks on the 2.47 mm rim
    unsigned op; double odz, msdz;
    bool ss = occludedRiseEps(sRim, fc, sd, n, src, h_eps, op, odz, msdz);
    check("RISE-EPS skips 0.12mm self-relief, detects 2.47mm rim", ss, true);
    printf("     [rise-eps skipped self-relief up to %.3f mm (< %.2f mm), then blocked on rim primID=%u at dz=%.3f mm]\n",
           msdz*1000, h_eps*1000, op, odz*1000);

    // No rim: the wall is lit, and relief must not shadow it
    printf("-- self-relief ONLY, no rim (correct = lit; acne check) --\n");
    // (B) Rise epsilon stays lit with the 0.12 mm relief
    bool acne = occludedRiseEps(sSelf, fc, sd, n, src, h_eps, op, odz, msdz);
    check("RISE-EPS open wall + 0.12mm self-relief stays lit (no acne)", acne, false);
    // Bare wall, both tests lit
    check("RISE-EPS bare wall lit", occludedRiseEps(sOpen, fc, sd, n, src, h_eps, op, odz, msdz), false);
    check("BUGGY offset bare wall lit", occludedBuggy(sOpen, fc, n, sd), false);

    // (D) An occluder rising 0.10 mm (< h_eps) is skipped and the wall is lit, a limitation
    // of the method
    printf("-- near-coplanar 0.10 mm REAL occluder (dz < h_eps): DOCUMENTED ~10%% residual --\n");
    bool nearres = occludedRiseEps(sNear, fc, sd, n, src, h_eps, op, odz, msdz);
    check("RISE-EPS near-coplanar 0.10mm occluder SKIPPED (residual, lit)", nearres, false);
    printf("     [KNOWN LIMITATION, NOT a bug: a single-hit dz test cannot separate a %.2f mm-rise\n"
           "      genuine occluder from self-relief; ~10%% of real occluders rise < 0.15 mm. The\n"
           "      per-face horizon/skyline integral is the more robust cure for this near-coplanar tail.]\n",
           X_NEAR*1000);

    // (E) Multi-hit refinement: the tilted occluder skipped by the single-hit test
    printf("-- OPTION 3 (rise-eps2): tilted occluder crossed near its low edge (dz~0.2mm < h_eps) but\n"
           "   rising to ~3mm at a far vertex; single-hit dz MISSES it, the hit-TRIANGLE rise CATCHES it --\n");
    const double bary_eps = 0.0;   // engine default: the crossing must be strictly inside
    { // each scene is built immediately before its query, since g_tri holds the last scene built
        RTCScene sT = buildSceneTilted(dev);
        double dz_t=0; firstNonSrcDz(sT, fc, sd, n, src, dz_t);
        checkd("tilted occluder hit-POINT rise dz (expect ~0.2 mm, < h_eps)", dz_t, 0.00010, 0.00045);
        check("BASE rise-eps SKIPS the tilted occluder (dz<h_eps) -> LEAK (lit)",
              occludedRiseEps(sT, fc, sd, n, src, h_eps, op, odz, msdz), false);
        check("rise-eps2 CATCHES it via interior hit-TRIANGLE rise -> SHADOWED",
              occludedRiseEps2(sT, fc, sd, n, src, h_eps, bary_eps), true);
        rtcReleaseScene(sT);
    }
    { RTCScene sSb = buildScene(dev, {X_SELF});                     // relief only: tri_max < h_eps
      check("rise-eps2 open wall + 0.12mm self-relief stays lit (NO acne)",
            occludedRiseEps2(sSb, fc, sd, n, src, h_eps, bary_eps), false); rtcReleaseScene(sSb); }
    { RTCScene sOb = buildScene(dev, {});
      check("rise-eps2 bare wall lit (NO acne)",
            occludedRiseEps2(sOb, fc, sd, n, src, h_eps, bary_eps), false); rtcReleaseScene(sOb); }
    { RTCScene sRb = buildScene(dev, {X_SELF, X_RIM});             // rim still found
      check("rise-eps2 still detects the 2.47mm rim (superset of base) -> SHADOWED",
            occludedRiseEps2(sRb, fc, sd, n, src, h_eps, bary_eps), true); rtcReleaseScene(sRb); }

    rtcReleaseScene(sRim); rtcReleaseScene(sSelf); rtcReleaseScene(sNear);
    rtcReleaseScene(sOpen); rtcReleaseScene(sRimO); rtcReleaseDevice(dev);
    printf("\n%d passed, %d failed\n", pass, fail);
    printf("Summary: the offset (distance) hops the 2.47 mm rim (LEAK); rise-epsilon separates the\n"
           "0.12 mm self-relief (skipped, no acne) from the 2.47 mm real rim (detected, shadowed) by\n"
           "out-of-plane RISE. The near-coplanar 0.10 mm occluder is the documented ~10%% residual.\n");
    return fail==0 ? 0 : 1;
}
