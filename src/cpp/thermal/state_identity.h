/**
 * @file state_identity.h
 * @brief Identity hash of the physics a thermal-state checkpoint was integrated with.
 *
 * The checkpoint trailer (thermal_state_io.h) carries a 64-bit
 * config_identity_hash, and a checkpoint whose hash differs is not restored.
 * The hash is taken over the resolved Planet, after applyConfiguredThermo() has
 * applied the configured overrides, and over the Config members that set the
 * depth grid and the conductivity law. It is not taken over the configuration
 * file. On a built-in body (Moon, Europa, Mercury) the plain property keys of
 * the `thermophysical:` block (ks, kd, H, rhos, rhod, cp0, Qb, chi, albedo,
 * emissivity) are not read. Those properties change only through other keys
 * of the block: the `*_override` keys (albedo, emissivity, ks, kd, H) and
 * constant_thermal_inertia, which sets cp0 from the inertia and forces
 * chi = 0, kd = ks and rhod = rhos. A hash of
 * the file would therefore separate runs that differ only in unread text and
 * could equate runs whose physics differs.
 *
 * The hash does not cover per-face maps (albedo, thermal inertia, H, or the
 * heat-flow mask thermal.heat_flow_mask_file). Runs that load different maps
 * with the same scalars have the same hash. refgrid_H, the median H of a
 * loaded H map, is hashed and usually changes with the map. The mesh is
 * covered by mesh_geomhash in the trailer. View factors and the radiation
 * coupling are not covered. The time window, output cadence and file paths are
 * left out because they differ between chunks of one run.
 */

#ifndef PTM_THERMAL_STATE_IDENTITY_H
#define PTM_THERMAL_STATE_IDENTITY_H

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "thermal_model.h"

namespace thermal {
namespace state_id {

/// Render a double with %.17g, which round-trips, so the hash depends on the
/// value and not on a print precision.
inline std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

/// Render an integer in decimal.
inline std::string num(int v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%d", v);
    return buf;
}

/// Render a vector of doubles as "[a,b,...]" with num().
inline std::string vec(const std::vector<double>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += num(v[i]);
    }
    return s + "]";
}

/**
 * @brief Named properties covered by the identity hash, as (key, value) text.
 *
 * This is the only list. hashOf() and text() both read it, so a property added
 * here is hashed and also named in a mismatch report.
 *
 * @param planet     Resolved body properties, after configured overrides
 * @param config     Thermal configuration (grid and conductivity law)
 * @param refgrid_H  Median H [m] of a loaded H map, or -1 without one. It is
 *                   passed in because it lives in the Config property bag, not
 *                   in Planet, and every solver path builds its shared grid on it.
 */
inline std::vector<std::pair<std::string, std::string>>
identityFields(const Planet& planet, const Config& config, double refgrid_H) {
    std::vector<std::pair<std::string, std::string>> f;
    f.reserve(32);
    // Body and resolved thermophysical properties
    f.emplace_back("body",              planet.name);
    f.emplace_back("albedo",            num(planet.albedo));
    f.emplace_back("emissivity",        num(planet.emissivity));
    f.emplace_back("day_s",             num(planet.day));
    f.emplace_back("year_s",            num(planet.year));
    f.emplace_back("rAU",               num(planet.rAU));
    f.emplace_back("S",                 num(planet.S));
    f.emplace_back("Qb",                num(planet.Qb));
    f.emplace_back("ks",                num(planet.ks));
    f.emplace_back("kd",                num(planet.kd));
    f.emplace_back("rhos",              num(planet.rhos));
    f.emplace_back("rhod",              num(planet.rhod));
    f.emplace_back("H",                 num(planet.H));
    f.emplace_back("cp0",               num(planet.cp0));
    f.emplace_back("cpCoeff",           vec(planet.cpCoeff));
    f.emplace_back("albedoCoef",        vec(planet.albedoCoef));
    f.emplace_back("body_radius_km",    num(planet.body_radius_km));
    f.emplace_back("use_hapke_albedo",  num(planet.use_hapke_albedo ? 1 : 0));
    f.emplace_back("hapke_albedo_w",    num(planet.hapke_albedo_w));
    // Depth grid and conductivity law
    f.emplace_back("chi",               num(config.chi));
    f.emplace_back("sigma",             num(config.sigma));
    f.emplace_back("S0",                num(config.S0));
    f.emplace_back("grid_m",            num(config.m));
    f.emplace_back("grid_n",            num(config.n));
    f.emplace_back("grid_b",            num(config.b));
    f.emplace_back("adaptive_grid",     num(config.ADAPTIVE_GRID ? 1 : 0));
    f.emplace_back("R_MAX",             num(config.R_MAX));
    f.emplace_back("min_layers_deep_per_skin",
                                        num(config.MIN_LAYERS_DEEP_PER_SKIN));
    f.emplace_back("min_total_layers_for_deep_coarsening",
                                        num(config.MIN_TOTAL_LAYERS_FOR_DEEP_COARSENING));
    f.emplace_back("res_decay_skins",   num(config.RES_DECAY_SKINS));
    f.emplace_back("conductivity_model",
                   num(static_cast<int>(config.conductivity_model)));
    f.emplace_back("refgrid_H",         num(refgrid_H));
    return f;
}

/// Canonical text of identityFields(): one `key=value` line per property, in
/// list order. The hash is taken over this text, and logs print it so two
/// checkpoints can be compared line by line.
inline std::string text(const Planet& planet, const Config& config,
                        double refgrid_H) {
    std::string s;
    for (const auto& kv : identityFields(planet, config, refgrid_H)) {
        s += kv.first;
        s += '=';
        s += kv.second;
        s += '\n';
    }
    return s;
}

/**
 * @brief 64-bit FNV-1a hash of the canonical text.
 *
 * The result is the same on every build and platform. std::hash is not used
 * because the standard library may change it.
 * @note 0 means "not recorded" in the checkpoint trailer, so a hash of 0 is
 *       returned as 1.
 */
inline std::uint64_t hashOf(const std::string& canonical) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : canonical) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

/// Identity hash of a resolved body and configuration: hashOf(text(...)).
inline std::uint64_t hashOf(const Planet& planet, const Config& config,
                            double refgrid_H) {
    return hashOf(text(planet, config, refgrid_H));
}

/**
 * @brief Mesh identity number sum(A_i) + 1e-9 sum(A_i (i+1)) over facet areas A_i.
 *
 * The view-factor file writer (vf_dump_sparse) uses the same formula, so a
 * checkpoint and a view-factor matrix identify a mesh the same way. A rigid
 * rotation (latitude_override) keeps every facet area and so the hash, which is
 * correct because the columns are unchanged. A rescaled or re-triangulated mesh
 * hashes differently.
 *
 * @param face_areas  Facet areas in facet order
 * @note Change together with the geomhash in the view-factor writers.
 */
inline double meshGeomHash(const std::vector<double>& face_areas) {
    double area_sum = 0.0, weighted = 0.0;
    for (std::size_t i = 0; i < face_areas.size(); ++i) {
        area_sum += face_areas[i];
        weighted += face_areas[i] * static_cast<double>(i + 1);
    }
    return area_sum + weighted * 1e-9;
}

}  // namespace state_id
}  // namespace thermal

#endif  // PTM_THERMAL_STATE_IDENTITY_H
