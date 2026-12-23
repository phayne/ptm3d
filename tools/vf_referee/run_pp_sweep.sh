#!/bin/bash
# Run the offline Monte Carlo view-factor referee mc_ref_pp over 48 face-list chunks at once,
# one process per chunk. Each process traces its rays serially, and Embree may use several threads
# while it builds the scene.
# Inputs: PTM_PP_MESH (binary PLY mesh, required), the face temperature file
# temperature_max.bin at the hardcoded path TMAX, and the face lists sweep_chunks/chunk_00.txt
# to chunk_47.txt in this directory.
# Outputs in /tmp/pp_sweep, which must exist beforehand: pp_NN.bin (for each face, its index,
# its partner count and the partner index and view-factor pairs), log_NN.txt (one summary line
# per face on stdout, and diagnostics), and DONE.txt.
# mc_ref_pp arguments: mesh, temperature file, face list, rays per face (40000), ray start
# offset [m] (1e-4), grazing-guard factor keps (0.2, in units of the face edge length),
# minimum hits for a partner to be kept (a value below 1 is a fraction of the rays, and
# 1e-5 x 40000 rounds to zero, which is raised to one hit), and output file.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Staleness guard. mc_ref_pp is an untracked compiled binary with no build step tied to
# mc_ref_pp.cpp, so a copy built before a source fix (for example the back-face cull) gives
# wrong view factors with no error. ensure_mc_ref_pp.py compiles the current source (cached
# by source hash, so an unchanged tree costs a hash check), compares any copy at the fixed
# path tools/vf_referee/mc_ref_pp with that compile, exits nonzero with the stale path and the
# rebuild command if they differ, and otherwise prints the path of the fresh compile, which is
# the binary the sweep runs (never the fixed-path copy). Do not replace this with a bare
# ./mc_ref_pp.
BIN="$(python3 "$SCRIPT_DIR/ensure_mc_ref_pp.py")" || {
  echo "FATAL: mc_ref_pp staleness guard failed (see message above); sweep aborted." >&2
  exit 1
}

MESH=${PTM_PP_MESH:?set PTM_PP_MESH to the binary PLY mesh to sweep}
TMAX=/tmp/ptm12_rfd/temperature_max.bin
for c in $(seq -w 0 47); do
  "$BIN" "$MESH" "$TMAX" sweep_chunks/chunk_${c}.txt 40000 1e-4 0.2 1e-5 /tmp/pp_sweep/pp_${c}.bin > /tmp/pp_sweep/log_${c}.txt 2>&1 &
done
wait
echo "sweep done $(date); total bytes: $(du -sh /tmp/pp_sweep/pp_*.bin | tail -1)" > /tmp/pp_sweep/DONE.txt
du -ch /tmp/pp_sweep/pp_*.bin | tail -1 >> /tmp/pp_sweep/DONE.txt
