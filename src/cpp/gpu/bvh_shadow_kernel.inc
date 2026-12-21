/**
 * @file bvh_shadow_kernel.inc
 * @brief Text of the OpenCL BVH shadow-ray kernel, compiled for the device and for the host.
 *
 * bvh_opencl.cpp includes this file twice. The first include defines PTM_BVH_KERNEL(...) as
 * #__VA_ARGS__ and stringizes the macro argument into kBVHKernelText, which
 * getBVHKernelSource() returns after the OpenCL FP_CONTRACT OFF pragma. The second, in the
 * host_kernel namespace, expands it as C++ for the reference path selected by
 * PTM_BVH_HOST_KERNEL=1. Device and host therefore run the same kernel text.
 *
 * A preprocessor directive inside the macro argument would break the macro, so the
 * argument holds none. Comments inside it are block comments. Comments are removed before
 * stringizing, but each counts as whitespace, so a comment between two tokens with no space
 * changes the program text. Keep comments on their own lines or after a space.
 */
PTM_BVH_KERNEL(

/**
 * @brief Any-hit shadow-ray test through a binary BVH, one work item per ray.
 *
 * Each work item walks the BVH depth first, nearer child first, and stops at the first
 * triangle hit with ray_tmin <= t <= ray_tmax that the rise-epsilon filter keeps.
 * Boxes use the slab test with each exit distance enlarged by 1 + 2 gamma(3)
 * (Ize, 2013), and triangles use the watertight test of Woop, Benthin and Wald (2013),
 * so float32 rounding opens no gap in a box or between triangles that share an edge.
 * The kernel is written without helper functions, for the macOS OpenCL compiler.
 * Lengths are in mesh units (m or km), in the frame of the uploaded vertices.
 *
 * @param node_min_x,node_min_y,node_min_z,node_max_x,node_max_y,node_max_z
 *        Bounding box of each node [mesh units], float32, indexed by node. Node 0 is the root.
 * @param node_left,node_right  Child node indices of an internal node, 0 for none.
 * @param node_tri_start,node_tri_count  Range of a leaf in tri_indices. A count of 0 marks
 *        an internal node.
 * @param tri_v0_x,tri_v0_y,tri_v0_z,tri_v1_x,tri_v1_y,tri_v1_z,tri_v2_x,tri_v2_y,tri_v2_z
 *        Vertices of each triangle [mesh units], float32, indexed by triangle (facet) index.
 * @param tri_indices  Triangle index of each leaf entry.
 * @param ray_org_x,ray_org_y,ray_org_z  Ray origin [mesh units].
 * @param ray_dir_x,ray_dir_y,ray_dir_z  Ray direction. t is in multiples of it, so in mesh
 *        units for a unit direction. IlluminationModel normalizes it in float64 before the
 *        float32 cast.
 * @param ray_inv_dir_x,ray_inv_dir_y,ray_inv_dir_z  1 / direction per component, computed
 *        on the host after a component with magnitude below 1e-8 is replaced by +-1e-8
 *        (+1e-8 for zero), so the slab products stay finite. For such a component the
 *        slab exit distance is shortened, so the Ize factor covers rounding only, not
 *        this substitution.
 * @param ray_tmax_in  Far limit of t. IlluminationModel passes 1e30. The overloads without
 *        a far limit pass 1e10.
 * @param ray_tmin_in  Near limit of t, >= 0. IlluminationModel passes the
 *        tnearForLocalOrigin value, or 0 for rise-epsilon rays, which start at the facet.
 * @param ray_skip_prim  Triangle index of the source facet, whose hits are ignored, or -1.
 * @param ray_dir_dot_n  Unit direction dotted with the unit normal of the source facet.
 * @param ray_h_eps  Minimum rise of a blocking hit above the source plane [mesh units].
 *        A negative value disables the rise test.
 * @param occluded  Result per ray: 0 visible, 1 blocked, 2 traversal stack overflow,
 *        on which the host throws.
 * @param num_rays  Number of rays. The global size is rounded up to a multiple of the
 *        work-group size, and work items past num_rays return at once.
 * @note The blocking rules (the t interval, the source-facet skip, the rise test) are those
 *       of the CPU Embree path in IlluminationModel (riseEpsOcclusionFilter,
 *       tnearForLocalOrigin), which evaluates the rise in float64. Change both together.
 *       The triangle tests differ (the CPU uses Embree's own triangle test), so CPU and GPU
 *       can disagree for rays through shared edges and vertices.
 */
__kernel void shadow_ray_kernel(
    /* BVH nodes (SoA) */
    __global const float* node_min_x,
    __global const float* node_min_y,
    __global const float* node_min_z,
    __global const float* node_max_x,
    __global const float* node_max_y,
    __global const float* node_max_z,
    __global const uint* node_left,
    __global const uint* node_right,
    __global const uint* node_tri_start,
    __global const uint* node_tri_count,
    /* Triangle vertices (SoA) */
    __global const float* tri_v0_x,
    __global const float* tri_v0_y,
    __global const float* tri_v0_z,
    __global const float* tri_v1_x,
    __global const float* tri_v1_y,
    __global const float* tri_v1_z,
    __global const float* tri_v2_x,
    __global const float* tri_v2_y,
    __global const float* tri_v2_z,
    /* Leaf triangle list */
    __global const uint* tri_indices,
    /* Rays (SoA) */
    __global const float* ray_org_x,
    __global const float* ray_org_y,
    __global const float* ray_org_z,
    __global const float* ray_dir_x,
    __global const float* ray_dir_y,
    __global const float* ray_dir_z,
    __global const float* ray_inv_dir_x,
    __global const float* ray_inv_dir_y,
    __global const float* ray_inv_dir_z,
    /* Per-ray t interval and rise-epsilon filter */
    __global const float* ray_tmax_in,
    __global const float* ray_tmin_in,
    __global const int* ray_skip_prim,
    __global const float* ray_dir_dot_n,
    __global const float* ray_h_eps,
    /* Output */
    __global uchar* occluded,
    /* Ray count */
    int num_rays)
{
    int ray_id = get_global_id(0);
    if (ray_id >= num_rays) return;

    float org_x = ray_org_x[ray_id];
    float org_y = ray_org_y[ray_id];
    float org_z = ray_org_z[ray_id];
    float dir_x = ray_dir_x[ray_id];
    float dir_y = ray_dir_y[ray_id];
    float dir_z = ray_dir_z[ray_id];
    float inv_x = ray_inv_dir_x[ray_id];
    float inv_y = ray_inv_dir_y[ray_id];
    float inv_z = ray_inv_dir_z[ray_id];

    /* Ray setup of the watertight test. kz is the axis of the direction */
    /* component largest in magnitude, kx and ky follow it cyclically and swap */
    /* when dir[kz] < 0 to keep the triangle winding. Sx, Sy, Sz shear and scale */
    /* the ray onto the +z axis. */
    float dvec[3];
    dvec[0] = dir_x; dvec[1] = dir_y; dvec[2] = dir_z;
    int kz = 0;
    if (fabs(dvec[1]) > fabs(dvec[kz])) kz = 1;
    if (fabs(dvec[2]) > fabs(dvec[kz])) kz = 2;
    int kx = kz + 1; if (kx == 3) kx = 0;
    int ky = kx + 1; if (ky == 3) ky = 0;
    if (dvec[kz] < 0.0f) { int tmp = kx; kx = ky; ky = tmp; }
    float Sx = dvec[kx] / dvec[kz];
    float Sy = dvec[ky] / dvec[kz];
    float Sz = 1.0f / dvec[kz];

    float ray_tmin = ray_tmin_in[ray_id];
    float ray_tmax = ray_tmax_in[ray_id];
    int   skip_prim = ray_skip_prim[ray_id];
    float dir_dot_n = ray_dir_dot_n[ray_id];
    float h_eps     = ray_h_eps[ray_id];

    /* Depth-first traversal with an explicit stack. Pushing both children of */
    /* each internal node holds at most D + 1 entries for a tree of depth D, so */
    /* 64 entries hold any tree of depth up to 63. BVHBuilder stops at */
    /* BVHConfig::max_depth, 32 by default. */
    uint stack[64];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;  /* Start at root node */

    while (stack_ptr > 0) {
        uint node_idx = stack[--stack_ptr];

        /* Slab test of the popped node, clipped to [ray_tmin, ray_tmax]. For a */
        /* child this repeats the test made before the push, and for the root it */
        /* is the only test. Each exit distance is multiplied by 1.0000004f, which */
        /* is 1 + 2 gamma(3) in float32, with gamma(n) = n u / (1 - n u) and */
        /* u = 2^-24 (Ize, 2013, Robust BVH Ray Traversal, JCGT 2(2)). Rounding in */
        /* the slab arithmetic then cannot cull a box the ray enters. The factor */
        /* enlarges every exit distance > 0, and a negative one fails against */
        /* ray_tmin >= 0 either way. The child tests below use the same factor. */
        float t1, t2;
        float box_tmin = ray_tmin;
        float box_tmax = ray_tmax;

        t1 = (node_min_x[node_idx] - org_x) * inv_x;
        t2 = (node_max_x[node_idx] - org_x) * inv_x;
        box_tmin = max(box_tmin, min(t1, t2));
        box_tmax = min(box_tmax, max(t1, t2) * 1.0000004f);

        t1 = (node_min_y[node_idx] - org_y) * inv_y;
        t2 = (node_max_y[node_idx] - org_y) * inv_y;
        box_tmin = max(box_tmin, min(t1, t2));
        box_tmax = min(box_tmax, max(t1, t2) * 1.0000004f);

        t1 = (node_min_z[node_idx] - org_z) * inv_z;
        t2 = (node_max_z[node_idx] - org_z) * inv_z;
        box_tmin = max(box_tmin, min(t1, t2));
        box_tmax = min(box_tmax, max(t1, t2) * 1.0000004f);

        if (box_tmin > box_tmax) {
            continue;
        }

        uint tri_count = node_tri_count[node_idx];

        if (tri_count > 0) {
            uint tri_start = node_tri_start[node_idx];

            for (uint i = 0; i < tri_count; i++) {
                uint tri_idx = tri_indices[tri_start + i];

                /* Watertight ray-triangle test (Woop, Benthin and Wald, 2013, */
                /* JCGT 2(1)). The vertices are taken relative to the ray origin */
                /* and sheared so the ray runs along +z. The shear depends only on */
                /* the ray, so a vertex shared by several triangles gets the same */
                /* transformed position in each. U, V, W are the 2D edge functions */
                /* of the edges BC, CA and AB. Each product is rounded on its own, */
                /* and IEEE rounding preserves order, so a computed edge function */
                /* never has the sign opposite to its exact value for the */
                /* transformed vertices. A computed zero counts as inside, so a ray */
                /* on a shared edge or vertex hits at least one of the triangles */
                /* that meet there. This holds for meshes without T-vertices. The */
                /* products must not be fused: getBVHKernelSource() prepends the */
                /* OpenCL FP_CONTRACT OFF pragma, and the host build of */
                /* bvh_opencl.cpp uses -fno-fast-math and -ffp-contract=off. The */
                /* test is two-sided: a hit needs U, V, W without mixed signs. */
                float Av[3], Bv[3], Cv[3];
                Av[0] = tri_v0_x[tri_idx] - org_x; Av[1] = tri_v0_y[tri_idx] - org_y; Av[2] = tri_v0_z[tri_idx] - org_z;
                Bv[0] = tri_v1_x[tri_idx] - org_x; Bv[1] = tri_v1_y[tri_idx] - org_y; Bv[2] = tri_v1_z[tri_idx] - org_z;
                Cv[0] = tri_v2_x[tri_idx] - org_x; Cv[1] = tri_v2_y[tri_idx] - org_y; Cv[2] = tri_v2_z[tri_idx] - org_z;

                float Ax = Av[kx] - Sx * Av[kz];
                float Ay = Av[ky] - Sy * Av[kz];
                float Bx = Bv[kx] - Sx * Bv[kz];
                float By = Bv[ky] - Sy * Bv[kz];
                float Cx = Cv[kx] - Sx * Cv[kz];
                float Cy = Cv[ky] - Sy * Cv[kz];

                float pU1 = Cx * By; float pU2 = Cy * Bx; float U = pU1 - pU2;
                float pV1 = Ax * Cy; float pV2 = Ay * Cx; float V = pV1 - pV2;
                float pW1 = Bx * Ay; float pW2 = By * Ax; float W = pW1 - pW2;

                if ((U < 0.0f || V < 0.0f || W < 0.0f) &&
                    (U > 0.0f || V > 0.0f || W > 0.0f)) continue;
                /* det = U + V + W is zero for a ray parallel to the triangle */
                /* plane or a degenerate triangle. The hit distance is */
                /* t = (U Az + V Bz + W Cz) / det. */
                float det = U + V + W;
                if (det == 0.0f) continue;

                float Az = Sz * Av[kz];
                float Bz = Sz * Bv[kz];
                float Cz = Sz * Cv[kz];
                float T = U * Az + V * Bz + W * Cz;
                float hit_t = T / det;

                if (hit_t >= ray_tmin && hit_t <= ray_tmax) {
                    /* Rise-epsilon filter, as in riseEpsOcclusionFilter on the */
                    /* CPU. A hit on the source facet is ignored, and so is a */
                    /* hit whose rise t (d . n_src) above the source plane is */
                    /* below h_eps. Any other hit blocks the ray. */
                    if ((int)tri_idx == skip_prim) continue;
                    if (h_eps >= 0.0f && hit_t * dir_dot_n < h_eps) continue;
                    occluded[ray_id] = 1;
                    return;
                }
            }
        } else {
            /* Internal node. Slab-test both children and push those the ray */
            /* enters, the nearer popped first, so a blocking hit is found */
            /* sooner. A child index of 0 means none, since node 0 is the root. */
            uint left_idx  = node_left[node_idx];
            uint right_idx = node_right[node_idx];

            /* Left child slab test */
            float lt1, lt2, l_tmin = ray_tmin, l_tmax = ray_tmax;
            lt1 = (node_min_x[left_idx] - org_x) * inv_x;
            lt2 = (node_max_x[left_idx] - org_x) * inv_x;
            l_tmin = max(l_tmin, min(lt1, lt2));
            l_tmax = min(l_tmax, max(lt1, lt2) * 1.0000004f);
            lt1 = (node_min_y[left_idx] - org_y) * inv_y;
            lt2 = (node_max_y[left_idx] - org_y) * inv_y;
            l_tmin = max(l_tmin, min(lt1, lt2));
            l_tmax = min(l_tmax, max(lt1, lt2) * 1.0000004f);
            lt1 = (node_min_z[left_idx] - org_z) * inv_z;
            lt2 = (node_max_z[left_idx] - org_z) * inv_z;
            l_tmin = max(l_tmin, min(lt1, lt2));
            l_tmax = min(l_tmax, max(lt1, lt2) * 1.0000004f);
            bool l_hit = (l_tmin <= l_tmax) && (left_idx != 0);

            /* Right child slab test */
            float rt1, rt2, r_tmin = ray_tmin, r_tmax = ray_tmax;
            rt1 = (node_min_x[right_idx] - org_x) * inv_x;
            rt2 = (node_max_x[right_idx] - org_x) * inv_x;
            r_tmin = max(r_tmin, min(rt1, rt2));
            r_tmax = min(r_tmax, max(rt1, rt2) * 1.0000004f);
            rt1 = (node_min_y[right_idx] - org_y) * inv_y;
            rt2 = (node_max_y[right_idx] - org_y) * inv_y;
            r_tmin = max(r_tmin, min(rt1, rt2));
            r_tmax = min(r_tmax, max(rt1, rt2) * 1.0000004f);
            rt1 = (node_min_z[right_idx] - org_z) * inv_z;
            rt2 = (node_max_z[right_idx] - org_z) * inv_z;
            r_tmin = max(r_tmin, min(rt1, rt2));
            r_tmax = min(r_tmax, max(rt1, rt2) * 1.0000004f);
            bool r_hit = (r_tmin <= r_tmax) && (right_idx != 0);

            /* Two pushes need stack_ptr <= 62. Past that the ray reports an */
            /* overflow as 2, on which the host throws. Dropping a subtree */
            /* instead would let light through real occluders. A tree of depth */
            /* up to 63 never reaches this. */
            if (stack_ptr > 62) {
                occluded[ray_id] = 2;
                return;
            }
            {
                if (l_hit && r_hit) {
                    /* Push farther first so nearer is popped next. */
                    if (l_tmin < r_tmin) {
                        stack[stack_ptr++] = right_idx;
                        stack[stack_ptr++] = left_idx;
                    } else {
                        stack[stack_ptr++] = left_idx;
                        stack[stack_ptr++] = right_idx;
                    }
                } else if (l_hit) {
                    stack[stack_ptr++] = left_idx;
                } else if (r_hit) {
                    stack[stack_ptr++] = right_idx;
                }
            }
        }
    }

    /* No blocking hit: the ray is visible. */
    occluded[ray_id] = 0;
}

)
