#!/usr/bin/env python3
"""Run ptm_thermal_sim with the ``engine_env:`` block of its config exported.

A config may carry an ``engine_env:`` mapping of environment variables the run
needs (for example ``PTM_ILLUM_TRUE_NORMALS``). The engine applies that block
itself, but lets a variable already set in the process environment win and only
logs the conflict. This runner stops instead (exit message, status 1) when a
variable is already set to a different value, so two runs compared with each
other cannot differ in an unseen setting. Any binary that takes --config can
be given with --bin. Arguments it does not recognize are passed to the binary, and the
exit status is the binary's.

Usage::

    python scripts/ptm_run_with_engine_env.py CONFIG.yaml [--bin PATH] [--log FILE] [-- ARGS...]
"""

import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_engine_env(path):
    """Read the ``engine_env:`` mapping of a config file.

    PyYAML is used when installed. Without it, a line-based reader takes the
    ``key: value`` lines indented under a top-level ``engine_env:`` line and
    strips quotes from the values.

    Parameters
    ----------
    path : str
        Config file.

    Returns
    -------
    dict
        Variable name to value, both as strings. Empty when there is no block.
    """
    try:
        import yaml
        with open(path) as fh:
            doc = yaml.safe_load(fh) or {}
        block = doc.get("engine_env") or {}
        return {str(k): str(v) for k, v in block.items()}
    except ImportError:
        pass

    env, in_block = {}, False
    with open(path) as fh:
        for line in fh:
            if line.startswith("engine_env:"):
                in_block = True
                continue
            if in_block:
                if line.strip() and not line[0].isspace():
                    break
                if ":" in line:
                    k, v = line.split(":", 1)
                    env[k.strip()] = v.strip().strip("'\"")
    return env


def main(argv=None):
    """Export the config's engine_env, run the binary, and return its exit status."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--bin", default=os.path.join(REPO, "build", "bin", "ptm_thermal_sim"))
    ap.add_argument("--log", default=None, help="write stdout+stderr here")
    # parse_known_args (not REMAINDER) lets the runner's own flags stand on
    # either side of the config path. Unrecognized arguments go to the binary,
    # with any "--" dropped.
    args, extra = ap.parse_known_args(argv)
    args.extra = extra

    if not os.path.exists(args.bin):
        raise SystemExit("no such binary: %s" % args.bin)

    engine_env = read_engine_env(args.config)
    env = dict(os.environ)
    for k, v in sorted(engine_env.items()):
        prior = env.get(k)
        if prior is not None and prior != v:
            raise SystemExit(
                "REFUSING TO RUN: %s is %r in the environment but %r in %s.\n"
                "Unset it or fix the config -- a silent mismatch here invalidates "
                "any regression comparison." % (k, prior, v, args.config))
        env[k] = v

    print("engine_env from %s: %s" % (
        args.config,
        ", ".join("%s=%s" % kv for kv in sorted(engine_env.items())) or "(none)"))

    cmd = [args.bin, "--config", args.config] + [a for a in args.extra if a != "--"]
    print("+ %s" % " ".join(cmd))
    if args.log:
        with open(args.log, "wb") as fh:
            rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        rc = subprocess.call(cmd, env=env)
    if rc != 0:
        print("ptm_thermal_sim exited %d" % rc, file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
