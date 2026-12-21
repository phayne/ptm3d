/**
 * @file thermal_property_map.h
 * @brief Per-face maps of the regolith H parameter, read from H or thermal inertia files.
 *
 * H is the e-folding depth of the density and conductivity profiles (Hayne et al.,
 * 2017). A map in H_PARAMETER mode holds H [m] per face. A map in THERMAL_INERTIA mode
 * holds the thermal inertia at 273 K [J m^-2 K^-1 s^-1/2] per face, and the loader
 * inverts each value to the H that gives it (depthWeightedTI), since the thermal model
 * is parameterized by H. This thermal inertia is the one lunar_property_map_generator
 * writes. It is not I273K of Hayne et al. (2017, Eq. 4), which averages over 0..zs
 * without weighting and includes the radiative term of k at 273 K. At H = 0.06 m that
 * definition gives about 55 J m^-2 K^-1 s^-1/2 and this one about 42, so a published
 * I273K map read here returns an H about three times too small.
 *
 * Files, as written by lunar_property_map_generator: <path> holds n_faces float32
 * values in host byte order (little-endian on supported hosts), in mesh face order.
 * An optional mask, <path>.mask or mask_<body>_ico<N>.bin beside it, holds n_faces
 * uint8 values: 1 for a face sampled from the raster, 0 for a face that took a
 * fallback value. Without a mask every face is marked as sampled. loadDefault() looks for
 * <root>/<body>/{hpar|ti273k}_<body>_ico<level>.bin.
 *
 * @note The body defaults (the TI inversion and the fallback H) are the Moon's for
 *       every body.
 */
#ifndef PTM_THERMAL_PROPERTY_MAP_H
#define PTM_THERMAL_PROPERTY_MAP_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "planetary_properties.h"

namespace thermal {

/// Per-face H [m] for a mesh, with a mask of faces that took a fallback value.
class ThermalPropertyMap {
public:
    /// Quantity stored in the input file: H [m] or thermal inertia at 273 K.
    enum class Mode { H_PARAMETER, THERMAL_INERTIA };

    /// Load the bundled icosphere map for body, ico_level and mode from maps_root, or
    /// from maps_root/<body>. The face count is 20 * 4^ico_level. Returns std::nullopt
    /// if the file does not exist or fails to load.
    static std::optional<ThermalPropertyMap> loadDefault(
        const std::string& body,
        int ico_level,
        const std::string& maps_root,
        Mode mode);

    /// Load a map file. Its size must be expected_n_faces float32 values, or loading
    /// fails. H values that are not finite, not positive or above 5 m are replaced by
    /// the body default and masked.
    static std::optional<ThermalPropertyMap> loadCustom(
        const std::string& path,
        std::size_t expected_n_faces,
        Mode mode);

    /// H per face [m]. Thermal inertia input has been inverted to H.
    const std::vector<double>& H_values() const { return H_; }

    /// 1 for a face sampled from the raster, 0 for a fallback: the body default H, or in
    /// thermal inertia mode the end of the H range (1e-3 or 1 m) for an out-of-range value.
    const std::vector<std::uint8_t>& valid_mask() const { return mask_; }

    /// Fraction of faces that took a fallback value (mask 0), in [0, 1].
    double fraction_default() const;

    /// Always H_PARAMETER: the stored values are H whatever the input.
    Mode mode() const { return Mode::H_PARAMETER; }

    /// Quantity in the input file.
    Mode source_mode() const { return source_mode_; }

    /// Path of the input file.
    const std::string& source_path() const { return source_path_; }

private:
    ThermalPropertyMap() = default;

    // Read exactly expected_n values from a raw binary file. False on a missing
    // file or a size mismatch.
    bool readBinaryFloat32(const std::string& path,
                           std::size_t expected_n,
                           std::vector<float>& out);
    bool readBinaryUInt8(const std::string& path,
                         std::size_t expected_n,
                         std::vector<std::uint8_t>& out);

    // Replace each thermal inertia in H_ by the H in [1e-3, 1] m that gives it under
    // depthWeightedTI(), the same forward model as lunar_property_map_generator.
    // body supplies ks, kd, rhos, rhod, cp(273 K) and day.
    void invertTIToH(const ThermophysicalProperties& body);

    std::vector<double>          H_;
    std::vector<std::uint8_t>    mask_;
    Mode                          source_mode_ = Mode::H_PARAMETER;
    std::string                   source_path_;

    // Body defaults for the inversion and the fallback H, set on load
    ThermophysicalProperties      body_defaults_;
    bool                          body_defaults_set_ = false;
};

/**
 * @brief Depth-weighted thermal inertia with cp at 273 K of a column with e-folding depth H_face.
 *
 * <I> = (1/zs) Int_0^{10 zs} sqrt(kc(z) rho(z) cp(273 K)) exp(-z/zs) dz, by Simpson's
 * rule on 200 panels, with kc(z) and rho(z) the profiles of Hayne et al. (2017, Eqs. A2
 * and A5) and zs the diurnal skin depth of the exp(-z/zs)-weighted mean properties.
 * The radiative term of k is not included. Used to invert thermal inertia maps and in
 * round-trip tests.
 *
 * @param body    Thermophysical properties (ks, kd, rhos, rhod, cp, day)
 * @param H_face  e-folding depth [m]
 * @return Thermal inertia [J m^-2 K^-1 s^-1/2].
 */
double depthWeightedTI(const ThermophysicalProperties& body, double H_face);

}  // namespace thermal

#endif  // PTM_THERMAL_PROPERTY_MAP_H
