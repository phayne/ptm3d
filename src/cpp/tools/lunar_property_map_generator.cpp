/**
 * @file lunar_property_map_generator.cpp
 * @brief Per-facet maps of H and of its depth-weighted thermal inertia from the lunar H raster.
 *
 * Each facet takes the mean of the valid raster pixels in a box around its
 * center. Its thermal inertia follows from H through depthWeightedTI(). Facets
 * outside the raster, or with no valid pixel in the box, take the body's default
 * H and are marked 0 in the mask. The files are read by ThermalPropertyMap.
 *
 * Raster (float32, row-major, little-endian as distributed):
 *   128 pixels per degree, 360 * 128 + 1 = 46081 samples per line (columns at
 *   both 0 and 360 deg), 140 * 128 + 1 = 17921 lines (rows at both +70 and
 *   -70 deg), first pixel at lat +70 deg and lon 0 deg,
 *   17921 * 46081 * 4 = 3,303,270,404 bytes.
 * The raster is read in host byte order, so a little-endian host is assumed.
 *
 * Outputs for each icosphere level N, in mesh facet order and host byte order:
 *   <out>/hpar_<body>_ico<N>.bin     float32 per facet, H [m]
 *   <out>/ti273k_<body>_ico<N>.bin   float32 per facet, depthWeightedTI(H)
 *                                    [J m^-2 K^-1 s^-1/2], not I273K of
 *                                    Hayne et al. (2017, Eq. 4)
 *   <out>/mask_<body>_ico<N>.bin     uint8 per facet, 1 = from the raster,
 *                                    0 = default H
 *
 * Usage:
 *   lunar_property_map_generator --input <hpar.bin> [--output-dir <dir>]
 *                                (--ico-level N | --all-levels A:B)
 *                                [--body moon]
 * The output directory defaults to data/property_maps/moon. Only the Moon is
 * supported.
 */
#include "../mesh/mesh_utils.h"
#include "../thermal/planetary_properties.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Geometry of the 128 pixel-per-degree H raster
constexpr int    kPPD             = 128;
constexpr int    kSamplesPerLine  = 360 * kPPD + 1;   // 46081
constexpr int    kLines           = 140 * kPPD + 1;   // 17921
constexpr double kLat0            = 70.0;             // latitude of row 0 [deg]
constexpr double kLatMin          = -70.0;            // latitude of the last row [deg]
constexpr double kDl              = 1.0 / kPPD;       // pixel size [deg]

/// The H raster, read fully into memory, with its sampling functions.
struct HRaster {
    std::vector<float> data;  // kLines * kSamplesPerLine values of H [m], row-major
    bool loaded = false;

    /**
     * @brief Read the whole raster.
     * @param path Raster file, which must be exactly kLines * kSamplesPerLine * 4 bytes
     * @return False if the file cannot be opened, has another size, or reads short.
     */
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::cerr << "ERROR: cannot open " << path << "\n";
            return false;
        }
        std::streamsize bytes = f.tellg();
        const std::streamsize expected =
            static_cast<std::streamsize>(kLines) *
            static_cast<std::streamsize>(kSamplesPerLine) * 4;
        if (bytes != expected) {
            std::cerr << "ERROR: " << path << " size " << bytes
                      << " != expected " << expected << "\n";
            return false;
        }
        f.seekg(0, std::ios::beg);
        data.resize(static_cast<size_t>(kLines) * kSamplesPerLine);

        // Read in 64 MiB pieces, since a single read of more than 2 GB can
        // return short on some file systems
        char* buf = reinterpret_cast<char*>(data.data());
        constexpr std::streamsize kChunk = 64 * 1024 * 1024;
        std::streamsize remaining = bytes;
        std::streamsize read_total = 0;
        while (remaining > 0) {
            const std::streamsize this_chunk = std::min(kChunk, remaining);
            f.read(buf + read_total, this_chunk);
            const std::streamsize got = f.gcount();
            if (got <= 0) {
                std::cerr << "ERROR: short read from " << path
                          << " at offset " << read_total
                          << " (got " << got << " of " << this_chunk << ")\n";
                return false;
            }
            read_total += got;
            remaining  -= got;
            if (read_total % (1024LL * 1024LL * 1024LL) == 0) {
                std::cerr << "  read " << (read_total / (1024 * 1024)) << " MB\n";
            }
        }
        loaded = true;
        return true;
    }

    /**
     * @brief H at a point, as a box mean or a bilinear sample of the raster.
     *
     * With half_box_deg > 0 the result is the unweighted mean of the valid
     * pixels (finite and > 0) in a box of half-width half_box_deg in latitude
     * and half_box_deg/max(0.05, cos(lat)) in longitude, wrapping in
     * longitude. With half_box_deg = 0 it is a bilinear interpolation of the
     * four surrounding pixels, with invalid pixels left out and the weights of
     * the rest renormalized, and fails if those weights sum to less than 0.5.
     *
     * @param lat          Latitude [deg], north positive
     * @param lon          Longitude [deg], any range
     * @param out_value    H [m], set on success
     * @param half_box_deg Box half-width in latitude [deg], or 0 for bilinear
     * @return False outside -70 to +70 deg latitude or with no valid pixel.
     */
    bool sample(double lat, double lon, double& out_value,
                double half_box_deg = 0.0) const {
        if (!loaded) return false;
        if (lat > kLat0 || lat < kLatMin) return false;

        // Longitude to [0, 360) [deg]
        double lon_n = std::fmod(lon, 360.0);
        if (lon_n < 0.0) lon_n += 360.0;

        // Box mean
        if (half_box_deg > 0.0) {
            // Rows, with row 0 at +70 deg and rows increasing southward
            const double row_lo = (kLat0 - (lat + half_box_deg)) / kDl;
            const double row_hi = (kLat0 - (lat - half_box_deg)) / kDl;
            int rmin = std::max(0,         static_cast<int>(std::floor(row_lo)));
            int rmax = std::min(kLines-1,  static_cast<int>(std::ceil (row_hi)));
            if (rmax < rmin) return false;

            // Columns. Dividing by cos(lat) widens the box in longitude so it
            // covers about the same surface distance at every latitude.
            const double cos_lat = std::cos(lat * M_PI / 180.0);
            const double lon_half = half_box_deg / std::max(0.05, cos_lat);
            const double col_lo = (lon_n - lon_half) / kDl;
            const double col_hi = (lon_n + lon_half) / kDl;
            int cmin = static_cast<int>(std::floor(col_lo));
            int cmax = static_cast<int>(std::ceil (col_hi));

            double sum = 0.0;
            std::size_t n = 0;
            for (int r = rmin; r <= rmax; ++r) {
                for (int cc = cmin; cc <= cmax; ++cc) {
                    int c = cc % (kSamplesPerLine - 1);  // the 360 deg column repeats column 0
                    if (c < 0) c += (kSamplesPerLine - 1);
                    const float v = data[static_cast<std::size_t>(r) *
                                          kSamplesPerLine + c];
                    if (std::isfinite(v) && v > 0.0) {
                        sum += v;
                        ++n;
                    }
                }
            }
            if (n == 0) return false;
            out_value = sum / static_cast<double>(n);
            return true;
        }

        // Bilinear sample. Row 0 is at +70 deg and rows increase southward.
        double row_f = (kLat0 - lat) / kDl;
        double col_f = lon_n / kDl;

        int r0 = static_cast<int>(std::floor(row_f));
        int c0 = static_cast<int>(std::floor(col_f));
        double rt = row_f - r0;
        double ct = col_f - c0;

        if (r0 < 0) { r0 = 0; rt = 0.0; }
        if (r0 >= kLines - 1) { r0 = kLines - 2; rt = 1.0; }

        // The last column (360 deg) repeats column 0
        int c1 = c0 + 1;
        if (c0 < 0) c0 = 0;
        if (c1 >= kSamplesPerLine) c1 = 0;

        const float v00 = data[static_cast<size_t>(r0)     * kSamplesPerLine + c0];
        const float v01 = data[static_cast<size_t>(r0)     * kSamplesPerLine + c1];
        const float v10 = data[static_cast<size_t>(r0 + 1) * kSamplesPerLine + c0];
        const float v11 = data[static_cast<size_t>(r0 + 1) * kSamplesPerLine + c1];

        // Non-finite or non-positive pixels are left out of the weighted mean
        double w00 = (1.0 - rt) * (1.0 - ct);
        double w01 = (1.0 - rt) * ct;
        double w10 = rt * (1.0 - ct);
        double w11 = rt * ct;

        double sum_v = 0.0, sum_w = 0.0;
        auto add = [&](double v, double w) {
            if (std::isfinite(v) && v > 0.0) {
                sum_v += v * w;
                sum_w += w;
            }
        };
        add(v00, w00);
        add(v01, w01);
        add(v10, w10);
        add(v11, w11);

        if (sum_w < 0.5) return false;  // most of the weight on missing pixels
        out_value = sum_v / sum_w;
        return true;
    }
};

/**
 * @brief Heat capacity cp(T) [J kg^-1 K^-1].
 *
 * cp(T) = cp0 + sum_j cpCoeff[j] T^(j+1) (Hayne et al., 2017, Eq. A6).
 * Values below 100 are replaced by 600 J kg^-1 K^-1, as in the Profile
 * constructor of the thermal model.
 *
 * @param props Body properties holding cp0 and cpCoeff
 * @param T     Temperature [K]
 * @return Heat capacity [J kg^-1 K^-1], at least 100.
 */
double cpAtT(const thermal::ThermophysicalProperties& props, double T) {
    double cp = props.cp0;
    double T_pow = T;
    for (size_t j = 0; j < props.cpCoeff.size(); ++j) {
        cp += props.cpCoeff[j] * T_pow;
        T_pow *= T;
    }
    if (cp < 100.0) cp = 600.0;
    return cp;
}

/// Depth-averaged properties of a column with e-folding depth H.
struct EffectiveProps {
    double k_eff;    // Weighted mean contact conductivity [W m^-1 K^-1]
    double rho_eff;  // Weighted mean density [kg m^-3]
    double cp;       // Heat capacity at 273 K [J kg^-1 K^-1]
    double zs;       // Diurnal skin depth [m]
};

/**
 * @brief Diurnal skin depth and depth-averaged properties for an e-folding depth H_face.
 *
 * k(z) = kd + (ks - kd) exp(-z/H) and rho(z) = rhod + (rhos - rhod) exp(-z/H)
 * (Hayne et al., 2017, Eqs. A2 and A5) are averaged over depth with weight
 * exp(-z/L)/L, which gives <k> = kd + (ks - kd) H/(H + L) and likewise for rho.
 * With cp at 273 K, zs = sqrt(kappa P/pi), kappa = <k>/(<rho> cp), P the solar
 * day. The weight length L is zs itself, found by four fixed-point iterations
 * from L = H. zs is held at or above 0.1 mm.
 *
 * @param body   Body properties (ks, kd, rhos, rhod, cp polynomial, day [s])
 * @param H_face H parameter [m], > 0
 * @return k_eff [W m^-1 K^-1], rho_eff [kg m^-3], cp at 273 K [J kg^-1 K^-1]
 *         and zs [m].
 * @note thermal_property_map.cpp has the same computation for inverting
 *       thermal inertia to H. Change both together.
 */
EffectiveProps effectiveProps(const thermal::ThermophysicalProperties& body, double H_face) {
    const double cp273 = cpAtT(body, 273.0);

    // Integral from 0 to infinity of (kd + (ks - kd) exp(-z/H)) exp(-z/L)/L dz
    // = kd + (ks - kd) H/(H + L), and the same for rho
    auto avg_k   = [&](double L) { return body.kd  + (body.ks  - body.kd ) * H_face / (H_face + L); };
    auto avg_rho = [&](double L) { return body.rhod + (body.rhos - body.rhod) * H_face / (H_face + L); };

    // zs depends on the averages, which depend on zs
    double zs = H_face;
    for (int it = 0; it < 4; ++it) {
        const double k   = avg_k(zs);
        const double rho = avg_rho(zs);
        const double kappa = k / (rho * cp273);
        zs = std::sqrt(kappa * body.day / M_PI);
        if (!(zs > 1e-4)) zs = 1e-4;
    }
    EffectiveProps r;
    r.k_eff   = avg_k(zs);
    r.rho_eff = avg_rho(zs);
    r.cp      = cp273;
    r.zs      = zs;
    return r;
}

/**
 * @brief Depth-weighted thermal inertia with cp at 273 K.
 *
 * <I> = (1/zs) integral from 0 to 10 zs of I(z) exp(-z/zs) dz, with
 * I(z) = sqrt(k(z) rho(z) cp(273 K)) and zs from effectiveProps(), by
 * Simpson's rule on 200 intervals. k(z) is the contact conductivity, without
 * the radiative term. This is not I273K of Hayne et al. (2017, Eq. 4).
 *
 * @param body   Body properties
 * @param H_face H parameter [m], > 0
 * @return Thermal inertia [J m^-2 K^-1 s^-1/2].
 * @note thermal_property_map.cpp has the same function. Change both together.
 */
double depthWeightedTI(const thermal::ThermophysicalProperties& body, double H_face) {
    const EffectiveProps ep = effectiveProps(body, H_face);
    const double cp = ep.cp;
    const double zs = ep.zs;
    const double zmax = 10.0 * zs;
    const int n = 200;  // even, as Simpson's rule requires
    const double dz = zmax / n;

    auto integrand = [&](double z) {
        const double df = std::exp(-z / H_face);
        const double kz = body.kd  + (body.ks  - body.kd ) * df;
        const double rz = body.rhod + (body.rhos - body.rhod) * df;
        const double TI = std::sqrt(kz * rz * cp);
        return TI * std::exp(-z / zs);
    };

    // Simpson's rule
    double sum = integrand(0.0) + integrand(zmax);
    for (int i = 1; i < n; ++i) {
        const double z = i * dz;
        sum += (i % 2 == 0 ? 2.0 : 4.0) * integrand(z);
    }
    const double integral = sum * dz / 3.0;
    return integral / zs;
}

/// Command-line options.
struct Args {
    std::string input;
    std::string output_dir = "data/property_maps/moon";
    std::string body = "moon";
    int level_lo = -1;  // first icosphere level, -1 until set
    int level_hi = -1;  // last icosphere level, inclusive
};

/// Print the usage line to standard error.
void usage(const char* prog) {
    std::cerr <<
        "Usage: " << prog << " --input <hpar.bin> --output-dir <dir>\n"
        "       (--ico-level N | --all-levels A:B)\n"
        "       [--body moon]\n";
}

/**
 * @brief Parse the command line into the options.
 *
 * --help prints the usage and exits with 0. An option missing its value exits
 * with 1.
 *
 * @param argc, argv Command line
 * @param a          Options, filled in
 * @return False on an unknown option, a malformed --all-levels, or when
 *         --input or a level is missing.
 */
bool parseArgs(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "ERROR: " << s << " requires an argument\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if      (s == "--input")        a.input = next();
        else if (s == "--output-dir")   a.output_dir = next();
        else if (s == "--body")         a.body = next();
        else if (s == "--ico-level")    { a.level_lo = std::stoi(next()); a.level_hi = a.level_lo; }
        else if (s == "--all-levels")   {
            std::string r = next();
            auto colon = r.find(':');
            if (colon == std::string::npos) { std::cerr << "ERROR: --all-levels A:B\n"; return false; }
            a.level_lo = std::stoi(r.substr(0, colon));
            a.level_hi = std::stoi(r.substr(colon + 1));
        }
        else if (s == "--help" || s == "-h") { usage(argv[0]); std::exit(0); }
        else { std::cerr << "ERROR: unknown arg " << s << "\n"; return false; }
    }
    if (a.input.empty() || a.level_lo < 0) {
        usage(argv[0]);
        return false;
    }
    return true;
}

}  // namespace

/**
 * @brief Write the H, thermal inertia and mask files for each requested level.
 * @return 0 on success, 1 on a usage, read or write error.
 */
int main(int argc, char** argv) {
    Args args;
    if (!parseArgs(argc, argv, args)) return 1;

    // Body properties, for the default H and for the thermal inertia
    thermal::ThermophysicalProperties body;
    {
        std::string lower = args.body;
        for (auto& c : lower) c = std::tolower(c);
        if      (lower == "moon")    body = thermal::PlanetaryData::getProperties(thermal::PlanetaryBody::MOON);
        else { std::cerr << "ERROR: only --body moon is supported in v1\n"; return 1; }
    }

    std::cout << "Body: " << args.body
              << "  ks=" << body.ks << "  kd=" << body.kd
              << "  rho_s=" << body.rhos << "  rho_d=" << body.rhod
              << "  H_default=" << body.H << " m\n";

    // The raster is read once for all levels
    HRaster raster;
    std::cout << "Loading H-par raster from " << args.input << " ("
              << kLines << " x " << kSamplesPerLine << " float32)...\n";
    if (!raster.load(args.input)) return 1;
    std::cout << "  loaded " << raster.data.size() << " floats\n";

    std::filesystem::create_directories(args.output_dir);

    for (int level = args.level_lo; level <= args.level_hi; ++level) {
        std::cout << "\n--- ico level " << level << " ---\n";

        ptm::MeshUtils mu;
        mu.setBodyRadius(body.body_radius_km);
        // Builds the mesh and the facet latitudes and longitudes [deg]
        mu.setMeshResolution(level);
        auto mesh = mu.getMesh();
        const size_t n = mesh->faces.size();
        std::cout << "  faces: " << n << "\n";

        // Box half-width 30/2^N deg, so the box is about one facet edge wide
        // (the icosahedron edge of 63.4 deg halves at each level) and each
        // facet takes the mean H over its own patch. The box mean is used at
        // every level. At level 12 and above the half-width is below one pixel.
        const double half_box_deg = 30.0 / std::pow(2.0, level);
        std::cout << "  raster averaging half-box: " << half_box_deg
                  << " deg (≈ " << static_cast<int>(2 * half_box_deg / kDl)
                  << " pixels per axis)\n";

        std::vector<float> hpar(n);
        std::vector<float> ti(n);
        std::vector<uint8_t> mask(n);

        size_t n_default = 0;
        double h_min =  1e30, h_max = -1e30, h_sum = 0.0;
        double ti_min = 1e30, ti_max = -1e30, ti_sum = 0.0;

        for (size_t f = 0; f < n; ++f) {
            const double lat = mesh->latitudes[f];
            const double lon = mesh->longitudes[f];
            double H_value;
            const bool ok = raster.sample(lat, lon, H_value, half_box_deg);
            if (!ok || !(H_value > 0.0) || !std::isfinite(H_value)) {
                H_value = body.H;
                mask[f] = 0;
                ++n_default;
            } else {
                mask[f] = 1;
            }
            hpar[f] = static_cast<float>(H_value);
            const double TI = depthWeightedTI(body, H_value);
            ti[f] = static_cast<float>(TI);

            h_min = std::min(h_min, H_value); h_max = std::max(h_max, H_value); h_sum += H_value;
            ti_min = std::min(ti_min, TI);    ti_max = std::max(ti_max, TI);    ti_sum += TI;
        }

        const double frac_default = static_cast<double>(n_default) / static_cast<double>(n);

        std::cout << "  H:  min=" << h_min << "  max=" << h_max
                  << "  mean=" << (h_sum / n) << " m\n"
                  << "  TI: min=" << ti_min << "  max=" << ti_max
                  << "  mean=" << (ti_sum / n) << " J m^-2 K^-1 s^-1/2\n"
                  << "  fallback faces (outside ±70°): " << n_default
                  << " (" << (frac_default * 100.0) << "%)\n";

        auto writeBin = [&](const std::string& fname, const void* data, size_t bytes) {
            const auto path = std::filesystem::path(args.output_dir) / fname;
            std::ofstream out(path, std::ios::binary);
            if (!out) {
                std::cerr << "ERROR: cannot open for write: " << path << "\n";
                return false;
            }
            out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
            if (!out) {
                std::cerr << "ERROR: short write to " << path << "\n";
                return false;
            }
            std::cout << "  wrote " << path << " (" << bytes << " bytes)\n";
            return true;
        };

        const std::string lvl = std::to_string(level);
        if (!writeBin("hpar_"   + args.body + "_ico" + lvl + ".bin",
                      hpar.data(), hpar.size() * sizeof(float))) return 1;
        if (!writeBin("ti273k_" + args.body + "_ico" + lvl + ".bin",
                      ti.data(), ti.size() * sizeof(float))) return 1;
        if (!writeBin("mask_"   + args.body + "_ico" + lvl + ".bin",
                      mask.data(), mask.size() * sizeof(uint8_t))) return 1;
    }

    return 0;
}
