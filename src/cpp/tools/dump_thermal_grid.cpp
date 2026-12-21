/**
 * @file dump_thermal_grid.cpp
 * @brief Print the depth grid and layer properties that thermal::Profile builds
 *        for one column, as CSV.
 *
 * The arrays come from the engine's own constructors (thermal::Planet(body) and
 * thermal::Profile), so the grid can be audited without reconstructing z, kc and
 * rho outside the engine. The config's thermal overrides
 * (applyConfiguredThermo in ptm_thermal_sim) are not applied: values a config
 * sets must be passed as --key overrides. No GPU, mesh or simulation is used.
 *
 * Usage:
 *   dump_thermal_grid [body] [m] [n] [b] [T_uniform_K] [--key=value ...]
 * Defaults: Moon 10 15 32 30.0.
 *
 * The overrides reproduce a generic-body column, whose properties come from
 * the config's generic_body.surface block and not from the Planet name lookup.
 * Keys: --ks= --kd= --rhos= --rhod= --cp0= --H= --day= --eps= --chi= --adaptive=
 * For example, the column of examples/quickstart_asteroid_diurnal.yaml:
 *   dump_thermal_grid Moon 10 15 15 200 --ks=0.008333333 --kd=0.008333333 \
 *       --rhos=1500 --rhod=1500 --cp0=800 --H=0.02 --day=18000 --eps=0.95 --chi=0
 *
 * Output on stdout, one row per node:
 *   i,z_m,dz_from_z_m,dz_solver_m,dz_ratio,kc,rho,k_at_T,kappa_at_T
 * A header with the body, grid parameters and planet properties goes to stderr.
 */
#include "../thermal/thermal_model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

/**
 * @brief Build one column and print its grid and properties.
 *
 * k_at_T and kappa_at_T are evaluated at the uniform temperature T_uniform_K
 * [K], with k = kc (1 + R350 T^3) and kappa = k/(rho cp).
 *
 * @return 0 on success, 2 on a malformed or unrecognized override.
 */
int main(int argc, char** argv) {
    const std::string body = (argc > 1) ? argv[1] : "Moon";
    const int    m  = (argc > 2) ? std::atoi(argv[2]) : 10;
    const int    n  = (argc > 3) ? std::atoi(argv[3]) : 15;
    const int    b  = (argc > 4) ? std::atoi(argv[4]) : 32;
    const double Tu = (argc > 5) ? std::atof(argv[5]) : 30.0;

    thermal::Planet planet(body);
    thermal::Config config;
    config.m = m;
    config.n = n;
    config.b = b;

    // Property overrides. An unrecognized key stops the program, so a mistyped
    // override cannot print the grid of a different column.
    for (int a = 6; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg.rfind("--", 0) != 0) {
            std::fprintf(stderr, "FATAL: expected --key=value, got '%s'\n", argv[a]);
            return 2;
        }
        const size_t eq = arg.find('=');
        if (eq == std::string::npos) {
            std::fprintf(stderr, "FATAL: expected --key=value, got '%s'\n", argv[a]);
            return 2;
        }
        const std::string key = arg.substr(2, eq - 2);
        // The whole value must parse as one number. Trailing text, as from an
        // argument list the shell did not split, is an error rather than a
        // partial read that would apply the first override and drop the rest.
        const char* vbeg = arg.c_str() + eq + 1;
        char* vend = nullptr;
        const double val = std::strtod(vbeg, &vend);
        if (vend == vbeg || *vend != '\0') {
            std::fprintf(stderr,
                         "FATAL: --%s= expects one number, got '%s'"
                         " (unsplit argument list?)\n", key.c_str(), vbeg);
            return 2;
        }
        if      (key == "ks")   planet.ks   = val;
        else if (key == "kd")   planet.kd   = val;
        else if (key == "rhos") planet.rhos = val;
        else if (key == "rhod") planet.rhod = val;
        else if (key == "cp0")  { planet.cp0 = val; planet.cpCoeff.clear(); }
        else if (key == "H")    planet.H    = val;
        else if (key == "day")  planet.day  = val;
        else if (key == "eps")  planet.emissivity = val;
        else if (key == "chi")  config.chi  = val;
        else if (key == "adaptive") config.ADAPTIVE_GRID = (val != 0.0);
        else {
            std::fprintf(stderr, "FATAL: unrecognized override '--%s'\n", key.c_str());
            return 2;
        }
    }

    thermal::Profile prof(planet, 0.0, config, /*verbose=*/false);

    std::fprintf(stderr,
                 "# body=%s m=%d n=%d b=%d  ADAPTIVE_GRID=%d  nlayers=%d\n"
                 "# planet: ks=%g kd=%g rhos=%g rhod=%g H=%g cp0=%g chi=%g Qb=%g eps=%g day=%g\n"
                 "# NOTE thermal_n is only consulted by the LEGACY non-adaptive grid path\n",
                 body.c_str(), m, n, b, static_cast<int>(config.ADAPTIVE_GRID),
                 prof.nlayers, planet.ks, planet.kd, planet.rhos, planet.rhod,
                 planet.H, planet.cp0, config.chi, planet.Qb, planet.emissivity,
                 planet.day);

    const auto& z   = prof.z();
    const auto& kc  = prof.kc();
    const auto& rho = prof.rho();
    const double R350 = config.getR350();

    // dz_from_z_m is z[i+1] - z[i], the thickness the GPU path derives from z.
    // dz_solver_m is Profile::dz()[i], the thickness the CPU stencil uses
    // (g1, g2, surfTemp, botTemp). Profile sets dz to the differences of z,
    // so dz_ratio is 1. Both are printed so that a difference would show.
    // The last node has no layer below it and prints 0 for both.
    std::printf("i,z_m,dz_from_z_m,dz_solver_m,dz_ratio,kc,rho,k_at_T,kappa_at_T\n");
    for (int i = 0; i < prof.nlayers; ++i) {
        const double dz = (i + 1 < prof.nlayers) ? (z[i + 1] - z[i]) : 0.0;
        const double dzs = (i + 1 < prof.nlayers) ? prof.dz()[i] : 0.0;
        const double k  = kc[i] * (1.0 + R350 * Tu * Tu * Tu);
        // cp = cp0 + c1 T + c2 T^2 + ..., replaced by 800 J kg^-1 K^-1 when it
        // is not positive, as in the OpenCL kernel
        double cp = planet.cp0, Tp = Tu;
        for (size_t j = 0; j < planet.cpCoeff.size(); ++j) { cp += planet.cpCoeff[j] * Tp; Tp *= Tu; }
        if (cp <= 0.0) cp = 800.0;
        std::printf("%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                    i, z[i], dz, dzs, (dz > 0.0 ? dzs / dz : 1.0),
                    kc[i], rho[i], k, k / (rho[i] * cp));
    }
    return 0;
}
