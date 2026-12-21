/**
 * @file body_shape.h
 * @brief Shape of a generic body: sphere, triaxial ellipsoid or mesh file.
 */
#ifndef BODY_SHAPE_H
#define BODY_SHAPE_H

#include <string>
#include <cmath>

namespace orbital {

/// Shape of a body and the parameters each shape type uses
struct BodyShape {
    enum Type {
        SPHERICAL,       // Sphere of radius radius_km
        ELLIPSOIDAL,     // Triaxial ellipsoid with semi-axes semi_axis_a/b/c_km
        CUSTOM_MESH      // Mesh read from custom_mesh_file
    };

    Type type = SPHERICAL;

    double radius_km = 100.0;  // Sphere radius [km], also the mean radius of a CUSTOM_MESH body

    // Ellipsoid semi-axes [km]: a and b along the equatorial x and y axes,
    // c along the polar axis
    double semi_axis_a_km = 0.0;
    double semi_axis_b_km = 0.0;
    double semi_axis_c_km = 0.0;

    std::string custom_mesh_file;   // Path to an OBJ, PLY or VTK file
    double mesh_scale = 1.0;        // Factor applied to the mesh coordinates

    /// Mean radius [km]: radius_km, or the equal-volume radius (a b c)^(1/3) of an ellipsoid
    double meanRadiusKm() const {
        switch (type) {
            case SPHERICAL:
                return radius_km;
            case ELLIPSOIDAL:
                return std::cbrt(semi_axis_a_km * semi_axis_b_km * semi_axis_c_km);
            case CUSTOM_MESH:
                return radius_km;  // Set by the user for a mesh
        }
        return radius_km;
    }

    /// Mean radius [m]
    double meanRadiusMeters() const {
        return meanRadiusKm() * 1000.0;
    }

    /// True if the parameters of the selected type are set (positive radii, or a mesh path)
    bool isValid() const {
        switch (type) {
            case SPHERICAL:
                return radius_km > 0.0;
            case ELLIPSOIDAL:
                return semi_axis_a_km > 0.0 && semi_axis_b_km > 0.0 && semi_axis_c_km > 0.0;
            case CUSTOM_MESH:
                return !custom_mesh_file.empty();
        }
        return false;
    }
};

} // namespace orbital

#endif // BODY_SHAPE_H
