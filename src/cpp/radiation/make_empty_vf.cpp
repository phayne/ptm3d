/**
 * @file make_empty_vf.cpp
 * @brief Command-line tool: write an empty H-matrix view-factor file (HMAT
 *        version 2, no nonzeros) with the face count of a mesh.
 *
 * ptm_thermal_sim builds the H-matrix only when the configured file is missing
 * or fails to load. A file that loads is used as the base matrix, and
 * PTM_HMATRIX_VF_REPLACE can then replace its entries with a CSR matrix built
 * elsewhere. An empty base lets such a run start without building a matrix it
 * will replace. A file in an older format fails to load and starts a full
 * build. The file is written by HMatrixViewFactor::writeBinary, the same code
 * the engine uses, and read back with readBinary to check its dimensions.
 *
 * The face count comes from the "element face" line of a PLY header, or from
 * --faces N for a mesh this tool cannot read (for example legacy VTK binary).
 * A count given with --faces is not checked against any mesh here. A file whose
 * dimensions do not match the mesh fails to load in the engine, which then
 * builds the full matrix.
 *
 * Usage: make_empty_vf <mesh.ply> <out.vf>
 *        make_empty_vf --faces <N> <out.vf>
 */
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "hmatrix_view_factor.h"

// Face count N from the 'element face N' line of a PLY header (binary or
// ASCII). A missing file, a non-PLY file or N = 0 stops the program (exit 3).
static size_t ply_face_count(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "FATAL: cannot open mesh PLY '" << path << "'\n"; std::exit(3); }
    std::string line, magic;
    std::getline(f, magic);
    if (magic.rfind("ply", 0) != 0) { std::cerr << "FATAL: not a PLY file: '" << path << "'\n"; std::exit(3); }
    size_t nf = 0; bool have = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream is(line);
        std::string t; is >> t;
        if (t == "element") {
            std::string w; size_t n; is >> w >> n;
            if (w == "face") { nf = n; have = true; }
        } else if (t == "end_header") {
            break;
        }
    }
    if (!have || nf == 0) {
        std::cerr << "FATAL: no 'element face N>0' in PLY header of '" << path << "'\n";
        std::exit(3);
    }
    return nf;
}

int main(int argc, char** argv) {
    if (argc != 3 && !(argc == 4 && std::string(argv[1]) == "--faces")) {
        std::cerr << "usage: make_empty_vf <mesh.ply> <out.vf>\n"
                     "       make_empty_vf --faces <N> <out.vf>   (for meshes this "
                     "tool cannot parse, e.g. legacy VTK 5.1 BINARY)\n";
        return 2;
    }

    size_t nf = 0;
    std::string out;
    if (argc == 4) {
        const std::string nstr = argv[2];
        out = argv[3];
        char* end = nullptr;
        const unsigned long long v = std::strtoull(nstr.c_str(), &end, 10);
        if (!end || *end != '\0' || v == 0) {
            std::cerr << "FATAL: --faces needs a positive integer, got '" << nstr << "'\n";
            return 2;
        }
        nf = static_cast<size_t>(v);
        std::cout << "faces " << nf << " (supplied on the command line, NOT read from a "
                     "mesh -- the engine's own face-count gate is what will catch it if "
                     "this disagrees with the mesh)\n";
    } else {
        const std::string mesh = argv[1];
        out = argv[2];
        nf = ply_face_count(mesh);
        std::cout << "mesh " << mesh << ": " << nf << " faces\n";
    }

    radiation::HMatrixViewFactor H;
    H.setEmptyDimensions(nf);
    if (!H.writeBinary(out)) {
        std::cerr << "FATAL: writeBinary failed for '" << out << "'\n";
        return 1;
    }

    // Read the file back with the engine's reader and check its dimensions
    radiation::HMatrixViewFactor H2;
    if (!H2.readBinary(out)) {
        std::cerr << "FATAL: round-trip readBinary FAILED for '" << out
                  << "' -- the written base would trigger a silent VF recompute.\n";
        return 1;
    }
    if (H2.numRows() != nf || H2.numCols() != nf) {
        std::cerr << "FATAL: round-trip dimension mismatch (" << H2.numRows() << "x"
                  << H2.numCols() << " != " << nf << ")\n";
        return 1;
    }
    std::cout << "OK: wrote empty HMAT/v2 base '" << out << "' (" << nf
              << " faces, nnz=0); round-trip readBinary verified.\n";
    return 0;
}
