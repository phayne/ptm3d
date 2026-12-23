#!/usr/bin/env python3
"""Check that PTM3D per-step temperature frames are filed under the right time index.

temperature/temperature_NNNN.bin must hold the surface state at the epoch on
line NNNN of time_steps.txt, the epoch at which the illumination frames of the
same index are sampled. A path that files the state at the end of interval
NNNN under index NNNN runs one output step ahead. Window statistics and
comparisons of a path with itself barely show that, so the check uses an
anchor outside the series at index 0, where no time has elapsed and the flux
quadrature within an interval plays no part. The first temperature frame must
match the anchor within ``--tol`` on every face.

Anchors (give at least one):

  --checkpoint <file.ptmt>   The PTMT state a GPU run warm-started from
                             (thermal.initial_state_file). Its surface layer
                             must equal frame 0. For the GPU path only: the
                             CPU drivers re-solve frame 0 of a warm start at
                             its epoch, which differs by up to a few tenths of
                             a kelvin. For CPU warm starts use
                             scripts/test_chunk_seam_equivalence.py.

  --seed-csv <file.csv>      The spin-up seed written by a run with
                             thermal.equilibration_orbits = 0 and
                             PTM_DUMP_SEED=<file.csv>. Its T_surface_K column
                             must equal frame 0.

The exit status is 1 if a comparison fails or an input is missing or
malformed, and 0 otherwise.

Example
-------
  PTM_DUMP_SEED=/tmp/seed.csv build/bin/ptm_thermal_sim \\
      --config my_noeq.yaml --output /tmp/run --no-simd-batch
  python3 scripts/check_output_time_alignment.py /tmp/run --seed-csv /tmp/seed.csv
"""
import argparse
import csv
import glob
import os
import struct
import sys

PTMT_MAGIC = 0x50544D54


def read_frame(path):
    """Values of one frame: a uint32 face count (read as int32), then that many float32.

    Exits 1 if the file is shorter than 4 bytes or its length disagrees with
    the count.
    """
    with open(path, 'rb') as fh:
        raw = fh.read()
    if len(raw) < 4:
        raise SystemExit('%s: truncated' % path)
    n = struct.unpack('<i', raw[:4])[0]
    if 4 + 4 * n != len(raw):
        raise SystemExit('%s: header says %d faces but the file is %d bytes'
                         % (path, n, len(raw)))
    return list(struct.unpack('<%df' % n, raw[4:]))


def first_temperature_frame(rundir):
    """Values and path of the temperature frame with the lowest index. Exits 1 if there is none."""
    files = sorted(glob.glob(os.path.join(rundir, 'temperature', 'temperature_*.bin')),
                   key=lambda p: int(str(p).rsplit("_", 1)[1][:-4]))
    if not files:
        raise SystemExit('no temperature/temperature_*.bin under ' + rundir)
    return read_frame(files[0]), files[0]


def checkpoint_surface(path):
    """Surface layer (layer 0) of a PTMT state file [K].

    The file starts with uint32 magic 0x50544D54, n_faces and n_layers, then
    float32 temperatures, layer-major. Exits 1 on a short file or a wrong magic.
    """
    with open(path, 'rb') as fh:
        head = fh.read(12)
        if len(head) < 12:
            raise SystemExit('%s: truncated checkpoint' % path)
        magic, n_faces, n_layers = struct.unpack('<III', head)
        if magic != PTMT_MAGIC:
            raise SystemExit('%s: bad PTMT magic 0x%08x' % (path, magic))
        body = fh.read(n_faces * 4)          # layer 0 == the surface
        if len(body) < n_faces * 4:
            raise SystemExit('%s: short read on the surface layer' % path)
    return list(struct.unpack('<%df' % n_faces, body))


def seed_surface(path):
    """T_surface_K per face [K] from a PTM_DUMP_SEED CSV. Exits 1 if it has no rows."""
    with open(path) as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith('#')))
    if not rows:
        raise SystemExit('%s: no seed rows -- was PTM_DUMP_SEED set?' % path)
    out = [0.0] * (max(int(r['face']) for r in rows) + 1)
    for r in rows:
        out[int(r['face'])] = float(r['T_surface_K'])
    return out


def compare(frame, reference, tol, what, frame_path, ref_path):
    """Compare frame 0 with an anchor face by face and print the result.

    Parameters
    ----------
    frame, reference : list of float
        Frame 0 and anchor temperatures [K], one per face.
    tol : float
        Largest allowed absolute difference [K].
    what : str
        Anchor name, "checkpoint" or "seed".
    frame_path, ref_path : str
        File names, for the report.

    Returns
    -------
    int
        0 if every face is within ``tol``, 1 otherwise. Exits 1 if the face
        counts differ.
    """
    if len(frame) != len(reference):
        raise SystemExit('face-count mismatch: frame %d, %s %d'
                         % (len(frame), what, len(reference)))
    worst, worst_f, n_over = -1.0, 0, 0
    for f, (a, b) in enumerate(zip(frame, reference)):
        d = abs(a - b)
        if d > tol:
            n_over += 1
        if d > worst:
            worst, worst_f = d, f
    print('  frame     %s' % frame_path)
    print('  %-9s %s' % (what + ':', ref_path))
    print('  |T[f,0] - %s[f]|  max = %.6f K at face %d   faces over %.2g K: %d/%d'
          % (what, worst, worst_f, tol, n_over, len(frame)))
    if n_over:
        print('  FAIL: output index 0 is not the state at times[0] -- the frame has'
              ' already been integrated past its own epoch.')
        if what == 'checkpoint':
            print('  NOTE: on a CPU-solver run this anchor is expected to differ'
                  ' (index 0 is re-solved at its epoch since the warm-start seam fix); use'
                  ' scripts/test_chunk_seam_equivalence.py there.')
        return 1
    print('  PASS: output index 0 is the state at times[0].')
    return 0


def main():
    """Check frame 0 against each anchor given. Returns 1 if any check fails, else 0."""
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir')
    ap.add_argument('--checkpoint', help='PTMT T(z) file the run warm-started from')
    ap.add_argument('--seed-csv', help='PTM_DUMP_SEED csv from the same run')
    ap.add_argument('--tol', type=float, default=1e-3,
                    help='kelvin; default 1e-3 covers the float32 frame quantization')
    args = ap.parse_args()

    if not (args.checkpoint or args.seed_csv):
        raise SystemExit('give --checkpoint or --seed-csv: index 0 needs an anchor '
                         'outside the series, or there is nothing to compare against')

    frame, frame_path = first_temperature_frame(args.rundir)
    rc = 0
    if args.checkpoint:
        print('=== output time alignment: warm-start checkpoint anchor ===')
        rc |= compare(frame, checkpoint_surface(args.checkpoint), args.tol,
                      'checkpoint', frame_path, args.checkpoint)
    if args.seed_csv:
        print('=== output time alignment: spin-up seed anchor ===')
        rc |= compare(frame, seed_surface(args.seed_csv), args.tol,
                      'seed', frame_path, args.seed_csv)
    return rc


if __name__ == '__main__':
    sys.exit(main())
