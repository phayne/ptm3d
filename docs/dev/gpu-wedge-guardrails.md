# GPU-wedge guardrails

On macOS with AMD hardware a long PTM3D GPU run can wedge the GPU hard enough
to take the whole machine down: the compute side stops, the OS keeps running
for a while, and the box then power-cycles with an SMC shutdown cause and no
usable log. This page documents the guardrails the engine and the chunked
runner apply, what each one costs, and which platform each one is active on.

Everything here is platform-gated. The failure was measured on macOS with
AMD (Navi21) devices. Guardrails that cost wall time or change a solver rung
*enforce* only there; on every other host they are advisory: they print what
they noticed and do nothing else. An explicit setting (a config key written
down, or the environment variable set) enforces everywhere, because an operator
who asks for a policy should get the policy.

---

## 1. The failure

Two power-offs in 24 h during generation 2 of a lunar south-polar site campaign (2026-08-20 SMC `-128`,
2026-08-21 SMC `-108`). Both died inside a GPU thermal dispatch while a
multi-GB radiosity view-factor replica was resident on all four dies, not
during the upload, which the surviving log proves completed. One of them had
10.4 GiB of VRAM margin, so margin alone is not the story; the one condition
common to both events is the *co-residency* of the radiosity replica and the
thermal solver's working set on the same devices. A third contributing factor
was a mitigation that had been inert for months: the run printed "Capping
re-thermal concurrency at 1 device(s)" and then ran the re-thermal on four,
rebuilding four OpenCL contexts every coupling iteration, which is the churn the
mitigation existed to remove. (The full forensic write-up is internal
and is not shipped with the repository; everything the guardrails
rest on is summarized here.)

### Wedge signature

- The job's log stops mid-phase and never resumes; the process is still
  alive and consuming little or no CPU.
- `ps` shows `ptm_thermal_sim` present; the output directory stops growing.
- The OS may keep logging for tens of minutes after the compute freezes. In the
  2026-08-20 event the last system event of any kind, 36 minutes later, was
  `Display is turned off`.
- After the reboot, `pmset -g log | grep -i "shutdown cause"` reports a negative
  SMC code. `-108`, `-128` and `-112` are community-attributed to memory-related
  causes; Apple publishes no table, and `powerd` prints the code with an empty
  description. Treat the decode as unverified.
- `log show` needs `sudo` on a stock macOS install. `pmset -g log` does not,
  and it keeps about a week of history including `ShutdownCause` and every
  display on/off transition. It is the only unprivileged power forensics
  available; use it first.

### Recovery

1. Power-cycle the machine (a wedged GPU usually cannot be recovered in place).
2. Run `pmset -g log | grep -i "shutdown cause"` and record the code and time.
3. Delete the partially written window/chunk directory. A chunk without a
   `statistics/_raw/` sum+count pair is incomplete; the runner's `--resume`
   skips only complete chunks, so an incomplete one is re-run automatically
   once its directory is gone.
4. Re-launch with `--resume`. The per-attempt logs of the failed attempt are in
   `<output-dir>/logs.prev-<UTC>/`; do not delete them; they are the only
   record of what the run was doing.
5. Apply the power-settings item in the INSTALL checklist if it is not applied
   already.

---

## 2. The guardrails

### G1: re-thermal pool hoisted by default

*Engine, all platforms.* The radiation-coupling re-thermal builds its GPU
thermal pool once per run instead of once per coupling iteration. Kernel
compiles on the 12,800-face crater run fall from 20 to 9.

Cost: none. Concurrency is unchanged (the configured device count), because
that is what production was already running; the old "cap to 1" message was
inert. `PTM_RAD_RERUN_MAX_GPUS=N` lowers the width; `=1` genuinely serializes
the re-thermal on one device, which is the May-2026 mitigation, at an
unmeasured wall cost.

### G2: VRAM-margin floor (`gpu.min_vram_margin_gib`, default 2.0)

*Engine.* Enforced on macOS+AMD or when set explicitly; advisory elsewhere.

A radiosity CSR replica that fits with less than this much headroom per device
is *thin*. What happens next is `gpu.thin_margin_policy`, below: by default
the rung is kept and the two pools are moved onto disjoint dies; only below the
0.25 GiB hard floor (or on a rung that cannot be separated) is the GPU rung
given up and radiosity run on the CPU. The reserve the fit check leaves is
one lump shared with every other consumer of the same die, above all the GPU
thermal pool, which allocates ~0.77 GiB/device at the polar-site production settings
(`gpu_batch_size=100000`, 23 layers, 961 steps) on the very dies holding the
replica, and which the fit check does not count.

Cost: under the default ordering a thin-band site keeps the GPU rung and pays
the separation (~+7-10 min/window, derived). What it would cost to *lose* the
rung instead (the `refuse` ordering, and what happens below the hard floor
either way) is large on a big matrix. Measured on lunar polar site B
(1,798,135 faces, 3.5 G nnz), eight standard windows per generation:

| rung | windows | mean wall | range |
|---|---|---|---|
| CPU radiosity (gen-1, replica refused) | 8 | **108.9 min** | 103.4-115.5 |
| multi-GPU pool (gen-2, replica accepted) | 8 | **31.4 min** | 28.5-37.2 |

This is about +78 min per window, a factor of 3.5, and about +71 min after
correcting for the 9.2% larger matrix gen-1 carried, if the CPU sweep scales
with nnz. Do not confuse this with the ~3 min the *GPU* sweeps themselves take:
that is what radiosity costs when it is on the GPU, not what the CPU
alternative costs. The GPU sweep is ~10% of the window; the CPU sweep is not.

That is why the ordering below exists. Set `gpu.min_vram_margin_gib: 0` for the
pre-2026-08-22 behavior (fit check only).

The engine also records what this host has actually carried
(`~/.ptm3d/vram_profile.json`) and prints it once per run: *"largest replica
committed here 26.55 GiB/device on 4 device(s), leaving 0.64 GiB of margin"*.
This record did not exist when a physics fix silently moved a site onto the
largest VRAM commitment the machine had ever made.

#### Two ways to treat a thin margin (`gpu.thin_margin_policy`)

The floor and the placement policy address the same risk (the radiosity
replica sharing dies with the GPU thermal pool) by different means, at very
different prices. `gpu.thin_margin_policy` decides which one a thin margin
triggers:

| | `separate` (**default**) | `refuse` |
|---|---|---|
| below `min_vram_margin_gib` | keep the GPU rung, but only when the two pools are on disjoint dies | give up the GPU rung |
| refuses only below | `hard_min_vram_margin_gib` (default 0.25 GiB) | — |
| escape below the hard floor | this host's own VRAM record shows it already committed a replica this large | — |
| cost for lunar polar site B (+0.64 GiB) | **+7-10 min/window** (derived) | **+78 min/window** (measured) |
| removes co-residency? | yes, by separating the dies | yes, by removing the GPU rung |

`separate` never waives the floor on a rung where the separation could not
actually be applied: the single-GPU rung cannot choose its device, and a
one-GPU host cannot be split. In those cases it refuses and says which
mitigation was missing. A floor waived for a mitigation that is not in force
would be a guardrail that reports itself active while doing nothing, which is
the failure this whole page exists to remove.

The default is `separate`. Both orderings remove the condition the wedges
died in; they differ by a factor of ten in price. On a site-B-class site the
refusal is a 109 min window against ~39 min, i.e. ~16.3 h against ~5.9 h for
that site's nine windows. Set `gpu.thin_margin_policy: refuse` when you would
rather lose the GPU radiosity rung than run one at all on a thin margin.

### G3: pool placement (`gpu.placement_policy`, default `auto`)

*Engine.* `auto` engages on macOS+AMD only; `disjoint` is obeyed everywhere.

When the radiosity replica will be resident, the GPU thermal pool would share
those devices, and the post-fit margin is below `gpu.placement_margin_gib`
(default 4.0), the engine hands the two pools disjoint device sets
(radiation `[0,1]`, thermal `[2,3]` on a 4-die box). No device then holds the
replica and a thermal working set at the same time, which is the one condition
common to both wedges. The decision is printed on the `[Radiosity] ACTIVE RUNG`
line.

Cost: derived, not measured. Both pools lose devices, roughly +7-10 min on
a ~30 min polar-site window (radiosity sweeps go from N=4 to N=2, ~+2 min; the
thermal phases likewise, ~+5-8 min).

Two deliberate refusals:

- `auto` will not overrule explicitly pinned `gpu_device_ids` on either
  side. It warns and leaves the operator's choice alone. Use `disjoint` to
  override.
- The single-GPU radiosity rung does not choose its own device (OpenCL does),
  so the separation cannot be applied there. The engine says so instead of
  sharing the die quietly. Set `radiation.gpu_devices: 2` to get a rung that
  honors it, or pin non-overlapping ids yourself.

A decision that cannot be honored end to end is reverted with a printed message rather
than half-applied: if the split would leave the radiosity pool with fewer than
two devices it would degrade to the single-GPU rung, and the thermal pool would
have been moved off dies the radiosity solver never left.

### G4: macOS power-settings advisory

*Engine, macOS only, advisory always.* Before a GPU run the engine reads
`pmset -g custom` (unprivileged, read-only) and warns loudly when `displaysleep`
or `sleep` is nonzero, because a display or system sleep transition issues a GPU
modeset, the documented trigger of the 2026-06-23 `-128` wedge on this
hardware, and the last logged event before the 2026-08-20 one.

Fix, once, with sudo:

```bash
sudo pmset -a disablesleep 1 displaysleep 0     # before a campaign
sudo pmset -a disablesleep 0 displaysleep 30    # after
```

Cost: none. It changes nothing and needs no privileges. When sleep and
displaysleep are already 0 but `disablesleep` is not set, it prints a one-line
note rather than a warning.

### G5: runner cool-down, stall abort, rotated logs

*`scripts/run_chunked_simulation.py`.*

| Guardrail | Default | Gate |
|---|---|---|
| Inter-chunk cool-down | 300 s | GPU config and macOS; 0 otherwise (`--gpu-cooldown-s`) |
| Stall abort | 45 min of silence | any GPU config (`--stall-min`, 0 = off) |
| Per-attempt rotated logs | on | every host (`--no-log-rotate`) |

- The cool-down is prophylaxis against the documented *progressive* wedge
  (roughly 30 clean windows, then degradation). Cool-downs do not clear a
  degraded driver; they slow its accumulation. Not a proven fix. Cost: 5 min
  per chunk boundary.
- The stall abort kills the engine's whole process group when it writes
  nothing at all for the timeout, and counts the attempt as a retryable
  failure. Silence, not slowness, is the wedge signature; waiting out
  `--chunk-timeout-min` only holds the GPU longer. Cost: none on a healthy run,
  which writes progress continuously. A run with a legitimately silent
  phase longer than the timeout would, however, be killed for no reason, and that
  costs the whole attempt. The phase to watch is a very large view-factor matrix read
  from slow or cloud-backed storage. Raise `--stall-min` if that is your
  situation; the 45 min default is chosen well above every silent phase
  measured on the polar-site windows (the longest is the ~13 min illumination pass,
  which is not silent at all).
- Rotated logs move an existing `<output-dir>/logs/` to
  `logs.prev-<UTC>` at startup and write one log per attempt
  (`chunk_NNN_attempt_M.log`). Attempt numbering restarts on a rerun, so
  without this a rerun overwrites exactly the record you need. A campaign
  driver overwriting its window log destroyed the entire forensic record of the
  2026-08-20 wedge within 16 h. Cost: disk, and only as much as the logs.

### G6: settings not to change

`gpu_batch_size` and `gpu_inter_batch_pause_ms` are not implicated. Measured
dispatches were healthy (~1.1 s, well under the ~2 s driver ceiling) right up to
the moment of the freeze, and shrinking the batch only multiplies the number of
driver interactions. The per-dispatch timestep ceiling (`--calibrate-gpu`,
`PTM_MAX_TIMESTEPS_PER_DISPATCH`) is a *different* and still-necessary
mitigation for the `gpusKillClientExt` command-buffer watchdog; leave it alone.

### G7: dispatch budget, batch size and pauses, measured (2026-11)

A controlled study on the AMD Radeon PRO W6800X Duo workstation (macOS),
attended, one setting changed at a time, every output compared byte for byte
with its baseline, per-die temperature logged at 1 Hz (`scripts/gpu_telemetry.py`)
and every dispatch timed (`PTM_LOG_GPU_DISPATCH`, `PTM_LOG_SUBDISPATCH`). No
wedge, queue kill or stall occurred in any run, and every output was
byte-identical to its baseline.

**Dispatch budget.** The persistent thermal kernel is split into sub-dispatches
sized from the previous one's measured cost against a wall-clock budget, now
`gpu.dispatch_target_s` (default 1.5 s; `PTM_GPU_DISPATCH_TARGET_S`; recorded in
`provenance.txt`), aiming at 0.9 of it. Before 2026-11-04 the budget was a fixed
2.0 s and the loop aimed at it, so long runs logged sub-dispatches just over 2 s
(Moon3D 509,337 faces, 25 equilibration orbits: 47 of 2,388 above 2.0 s, max
2,052 ms). With 1.5 s and the 0.9 aim the same run's maximum is 1,367 ms. The
split is numerically inert.

**Batch size (single GPU).** Because each dispatch is sized to the budget, the
batch width does not set the dispatch length. Moon3D 509,337 faces, one GPU, no
radiation: batch 1280 -> 10240 cut the run from 319 s to 114 s (2.8x) with 2
equilibration orbits and from 2,374 s to 646 s (3.7x) with 25; 10 consecutive
runs at 10240 clean; the compute die peaked at 64-73 C (62-66 C at 1280).
Recommendation: `thermal.gpu_batch_size: 10240` for single-GPU thermal runs on
this hardware. A host profile calibrated at a smaller batch makes the launch
guard (`scripts/ptm_run_guard.py`) refuse the larger batch until the host is
re-calibrated with `ptm_thermal_sim --calibrate-gpu --batch-size 10240`.

**Inter-batch pause (thermal).** `thermal.gpu_inter_batch_pause_ms` is read only
by the multi-GPU pool (which sleeps only the remainder since a die's last batch)
and by the radiation re-thermal (which sleeps the full value after every batch).
A single-GPU run without radiation never pauses: 1500 vs 0 ms measured identical
(0.0 s slept). On the 4-GPU pool:

| case | pause | run | slept (sum of 4 dies) | hottest die |
|---|---|---|---|---|
| 140,091-face core+ring, batch 4000, 2 orbits | 1500 ms | 37.6 s | 48.0 s | 69 C |
| same | 0 ms | 17.6 s | 0 | 67 C |
| 1,797,542-face polar core+ring, 30-day window, batch 50000 (production pool settings) | 3000 ms | 1,410 s | 96 s | 77 C |
| same | 0 ms | 1,434 s | 0 | 79 C |

So the pause is worth removing where a die runs many short batches back to
back (2.1x on the small case) and is about 2% of a production-scale window
without radiation, where it costs nothing measurable to keep. Two dies of one
card run 6-10 C hotter than the other two at every setting; at production scale
they reached 77-79 C, close to the 80 C stop ceiling used in the study, so a
change to the production pool pause should be judged on that card. Heat also
accumulates across back-to-back multi-GPU runs (start temperatures crept 61 -> 66 C
over eight runs 22 s apart; the card cools about 2 C per minute), which is the only
measured thermal argument for the runner's inter-chunk cool-down (G5); no wedge on
record has a temperature measurement. The radiation re-thermal pauses (full
sleeps) were not part of this study.

**Batch size (multi-GPU radiosity pool).** `radiation.gpu_batch_size` now defaults to
`auto`, the largest batch free host RAM affords (rule in
[configuration.md](../configuration.md#radiosity-pool-batch-size-gpu_batch_size)). Measured on the
1,797,542-face polar core+ring site, 3-day slice, 4 dies, production pauses (radiosity 3000 ms),
fans raised: batch 49 -> 96 -> 156 -> 192 -> 312 gave 134.0 / 99.5 / 97.0 / 94.7 / 98.1 s of
radiosity sweep time; the pause slept 114 / 4 / 0 / 0 / 0 s; every arm was byte-identical.
Each die's pause runs from its own finish, and the host's serial work between batches runs
inside it, so from ~150 timesteps per batch on this mesh the pause is fully hidden. Per-die
peaks stayed at 64-69 C in every arm (set by the thermal phase, not the radiosity batch).
GPU memory does not depend on the batch. **Cooling caveat:** a larger batch means longer
continuous GPU work between rests. The inter-batch pause remains and still applies between
batches, but there are fewer of them. The per-dispatch junction transients (PTM-828) grow with
continuous on-time, and larger batches were measured only with the fans raised above the SMC
maximum. On a host without that airflow, pin an explicit smaller `gpu_batch_size` until it
has been measured.

**Illumination pause.** The GPU illumination pool also sleeps only the remainder
after host-side work: on a 1.95 M-triangle mesh a 500 ms pause slept 16 s in total
and 100 ms or less never slept. 0 ms ran 13 repeats clean and byte-identical;
GPU illumination is still slower than CPU Embree on this workstation at any
pause (host-side work dominates).

---

## 2b. Changes for runs that worked before

Every item below is new default behavior as of 2026-08-22, on macOS+AMD unless
noted. Nothing here changes physics: the crater regression case is byte-identical
in the default state, with the pools separated, and at one device.

1. A thin-margin site keeps the GPU radiosity rung, on disjoint dies. Below
   `gpu.min_vram_margin_gib` (2.0) the engine moves the radiosity replica and
   the thermal pool onto separate devices and carries on, at about +8
   min/window on a multi-million-face polar site. The GPU rung is given up only below the
   0.25 GiB hard floor, or on a rung that cannot be separated at all, or if you
   set `gpu.thin_margin_policy: refuse` (which costs a measured +78 min/window
   on lunar polar site B).
2. The two pools may be moved onto disjoint devices whenever the margin is
   below `gpu.placement_margin_gib` (4.0), even if the floor is not in play.
3. The re-thermal pool is hoisted once instead of rebuilt per coupling
   iteration; the "Capping re-thermal concurrency at 1 device(s)" line is gone
   and the width is unchanged.
4. The radiosity batch floor uses the real pool device count, which can
   change the resolved batch only above ~11 M faces.
5. A chunked GPU run on macOS waits 300 s between chunks, aborts a chunk
   that has been silent for 45 min, and rotates its logs instead of
   overwriting them.
6. A startup advisory reports unsafe macOS sleep settings before a GPU run.

## 2c. OpenCL behavior that the code works around (AMD Radeon PRO W6800X, Apple OpenCL 1.2)

These are not wedges, but each one gives a wrong answer or a crash with no error from the
driver. Each is guarded in the code. Do not remove a guard because a CPU-side test passes: the
OpenCL CPU device behaves correctly in every case below, so CPU tests cannot see them.

| Behavior | Effect | Guard |
|---|---|---|
| `clEnqueueFillBuffer` returns `CL_SUCCESS` and leaves the buffer holding garbage (measured 2026-08-16: a buffer seeded to 12345.0 read back -1.57e6) | A buffer that should start at zero starts at a garbage value. In a 2026-12 development version of the compensated GPU column (PTM-1060), the low part of the column state started every equilibration at -7e-16 on one die and about 6e+31 on a two-die pool, and the two-die result was up to 18.9 K wrong on every face. No released version called it | `scripts/check_no_fill_buffer.py` (CI) refuses any OpenCL fill call in C, C++, OpenCL or Python source. At context creation, `OpenCLContext::verifyBufferZeroing` checks once per device that a buffer created from host data reads back that data and that a blocking write of zeros zeroes it, and stops the run with a FATAL message if not. Zero buffers with a blocking `clEnqueueWriteBuffer` of host zeros, `CL_MEM_COPY_HOST_PTR`, or a device copy from a buffer zeroed that way |
| The device reports 32-bit addressing (`CL_DEVICE_ADDRESS_BITS` = 32), and a kernel that indexes a single buffer of 2^31 bytes or more aborts the process (SIGABRT, not catchable) | A view-factor CSR of 2 GiB or more crashes the radiosity solve | The CSR is split on row boundaries into sub-buffers below the limit (`radiosity_opencl.cpp`, `uploadViewFactors`) |
| The driver kills a kernel that runs for more than about 2-3 s | `gpusKillClientExt`; at worst a wedge (section 1) | Dispatch self-chunking, and at most 200 substeps per output interval in the thermal kernel (section 2, G7) |
| `-cl-fast-relaxed-math` permits reassociation, which may fold an error-free sum to zero | The compensated GPU column would run as plain float32 under a "compensated" label | Each build of the compensated program runs a Fast2Sum probe and refuses to run if the compensation did not survive |
| The OpenCL CPU device (not a GPU) mis-executes the BVH shadow kernel (PTM-797) | Wrong shadows if the CPU device runs GPU illumination | The multi-device pools enumerate GPU devices only (the test override `PTM_OPENCL_DEVICE_TYPE=cpu` warns). The single-device path still falls back to the CPU device on a host with no GPU (PTM-1062, open): there, use the default CPU illumination (Embree) |

## 3. Platform-gating table

| Guardrail | macOS + AMD | macOS + other GPU | Linux / other |
|---|---|---|---|
| G1 hoisted re-thermal pool | on | on | on |
| G2 VRAM-margin floor | **enforces** | advisory | advisory |
| G2 when set explicitly | enforces | **enforces** | **enforces** |
| G3 `placement_policy: auto` | separates when thin | note only | note only |
| G3 `placement_policy: disjoint` | separates | separates | separates |
| G4 power advisory | warns | warns | inert (no `pmset`) |
| G5 runner cool-down | 300 s default | 300 s default | 0 s default |
| G5 stall abort | on for GPU runs | on for GPU runs | on for GPU runs |
| G5 log rotation | on | on | on |

The engine detects "AMD" from the OpenCL device vendor string and macOS at
compile time. `PTM_GPU_FORCE_WEDGE_PLATFORM=1|0` forces the gate either way for
testing and announces itself.

---

## 4. Guardrails for GUI and single-process CLI runs

The GUI, `ptm run` and the notebook helper all launch one
`ptm_thermal_sim`. They therefore get every engine-side guardrail (G1-G4)
automatically, and none of the runner-side ones (G5), which only exist between
chunks. When such a run is long (>= 30 simulated days or >= 2000 timesteps) and
uses the GPU, all three paths print an advisory naming the guardrails they are
not getting and the chunked-runner command that provides them.

They are not rerouted automatically: the chunked workflow produces merged
statistics and no per-step time series, which is a decision for the user, not
for a warning.

---

## 5. Unattended resume after a power cycle (macOS, optional)

`scripts/com.ptm3d.campaign-resume.plist.template` is a launchd template that
runs a resume command once at login after a power-off. It is a template,
documented and not installed: nothing in the build or test path touches it,
and nothing depends on it.

```bash
cp scripts/com.ptm3d.campaign-resume.plist.template \
   ~/Library/LaunchAgents/com.ptm3d.campaign-resume.plist
# edit __RESUME_COMMAND__ and __LOG_DIR__, then
launchctl load  ~/Library/LaunchAgents/com.ptm3d.campaign-resume.plist
launchctl list | grep ptm3d
# to remove
launchctl unload ~/Library/LaunchAgents/com.ptm3d.campaign-resume.plist
rm ~/Library/LaunchAgents/com.ptm3d.campaign-resume.plist
```

A worked `__RESUME_COMMAND__` (one line, no line breaks in the plist string):

```
cd /path/to/ptm && python3 scripts/run_chunked_simulation.py --config configs/my_campaign.yaml --total-days 30 --output-dir /path/to/output --resume
```

Think before installing it. A campaign that resumes itself unattended can also
re-wedge itself unattended, and every wedge is an unclean power-off of the
whole machine; two or three of those in a night is not obviously better than
one. Apply the power-settings item first, and put a relaunch budget ("stop
after N resumes") in the resume script rather than in launchd. `KeepAlive` is
deliberately false in the template, so launchd will not restart a failing
command, but it will happily run it again at the next login. A chunk killed by
a power-off is incomplete and must be deleted and re-run, not resumed into;
have the resume script check for that first.

---

## 6. Related documents

- [configuration.md](../configuration.md): the `gpu:` section reference
- [ENVIRONMENT.md](../ENVIRONMENT.md): `PTM_GPU_MIN_VRAM_MARGIN_GIB`,
  `PTM_RAD_RERUN_MAX_GPUS`, and the two test hooks
- [../INSTALL.md](../../INSTALL.md): the GPU checklist, including the power
  settings
- [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md): what else is known to be
  wrong, with measured magnitudes
