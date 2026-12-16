# Occultation-resolved forcing on the GPU thermal solver: design

Status: design for the next phase. In this version `illumination.resolve_occultations` is implemented on the
CPU SIMD-batch solver only; a run that selects the GPU thermal solver with the key on stops with an error
before any thermal work. This note fixes what the GPU path must compute, which arrays it needs, how much
memory they take at 2.5 million faces, and how the multi-die dispatch carries them, so that the GPU result
can be checked against the CPU one face by face.

## 1. What the kernel must reproduce

The CPU definition (`src/cpp/thermal/occultation_forcing.h`, `src/cpp/illumination/occultation.h`,
[thermal-model.md](../thermal-model.md#64-eclipses)):

- At every bracket frame $k$ of a flagged interval the composed forcing is rebuilt on the host,
  $Q'_k = Q_k - d_k(1 - A(d_k)) + D_k(1 - A(D_k))\thinspace E_k$. The GPU receives the rebuilt forcing in
  `flux_all` like any other frame: nothing changes in the kernel for frames.
- Inside a flagged interval $[t_k, t_{k+1}]$ each substep $[a, b]$ of an active face receives, in addition
  to the linear interpolant at its midpoint,
  $\frac{1}{b-a}\int_a^b \hat D(t)\thinspace[E(t) - \hat E(t)]\thinspace dt$, with $\hat D$, $\hat E$
  linear between the frame values $D^{\mathrm{abs}}_k$, $E_k$ and $D^{\mathrm{abs}}_{k+1}$, $E_{k+1}$.
- Legacy column step only: substeps of at most 60 s from each partial phase to 1 h after it. On the GPU the
  per-face substep count of such an interval becomes $\max(n_{\mathrm{Fo}}, \lceil \Delta t/60\thinspace\mathrm{s}\rceil)$,
  within the kernel's cap of 200 substeps per output interval for any $\Delta t \le 3.3$ h. Longer intervals
  (lunar spin-up cadences of a day) exceed the cap; the host must then split such an interval into
  sub-dispatches or refuse. The midpoint step needs no change.

The substep edges of the GPU are not those of the CPU (the legacy GPU kernel chooses its own count per face
from the stability limit). The correction must therefore be evaluated at the GPU's own substep edges.

## 2. Two ways to deliver the correction

**(A) In-kernel light curve (recommended).** The kernel evaluates $E(t)$ itself with the same formula as the
CPU, from the face center and a short ephemeris track per flagged interval, finds the face's contact times
by scanning the track nodes and bisecting, and integrates each substep's partial pieces with the
smoothstep-mapped 8-point Gauss-Legendre rule. Exact at any substep edges; small memory; one source of
truth for the formula (the CPU header), mirrored line by line.

**(B) Host tables.** The host computes, for each active face and flagged interval, the cumulative integral of
the correction at $M + 1$ nodes; the kernel interpolates it linearly at its substep edges. Energy is exact
at the nodes. Between nodes the interpolation error of the cumulative integral is about
$h^2/8$ times its curvature: with $M = 64$ on a 26.6-minute Europa interval (25 s nodes, a 90 s ingress)
about 0.9 s times the eclipse-free flux, i.e. 0.4% of the flux over a 200 s substep, inside the 0.38 W m-2
tolerance of the specification but not free. Memory grows with active faces times intervals (below).

(A) is recommended: memory is independent of the number of active faces per interval, and there is no
second discretization to validate. (B) remains the fallback if the kernel's register pressure or code size
becomes a problem (the persistent kernel already holds a full column in private memory).

## 3. Arrays for (A), and their size at 2.5 million faces

| Array | Type | Size | 2.5 M faces | Residency |
|---|---|---|---|---|
| face centers in km, body-fixed | float3 (12 B) | N | 30 MB | resident for the session |
| per flagged interval: track nodes (Sun, occulter, limb radius) | 7 floats per node, 17-300 nodes | 0.5-8.4 KB per interval | independent of N | per session |
| per flagged interval: index of its two bracket slots | 2 ints | 8 B per interval | | per session |
| per bracket slot: $D^{\mathrm{abs}}$ and $E$ per face | 2 floats | 8 B x N per slot | 20 MB per slot | per session, only the slots the session's frames touch |
| hidden-fraction table (limb-darkened law only) | float | 33 x 2049 | 270 KB | constant memory or global |
| interval flag per output step | int (-1 or interval index) | n_steps | | per session |

A Europa run of 21 orbits flags about 64 intervals with about 70 bracket slots: 1.4 GB of slot arrays at
2.5 M faces if every slot is resident. The persistent kernel processes the time axis per face batch, so the
host uploads the slot arrays for the batch's faces only: with the default dispatch of up to 10^5 faces,
70 slots x 8 B x 10^5 = 56 MB per batch, which is small against the batch's flux array (n_steps x 10^5 x 4 B
= 1.6 GB at 4,032 steps). Lunar runs flag far fewer intervals (a few per eclipse). Storage as float is
adequate: $E$ is needed to 1e-4 and $D^{\mathrm{abs}}$ to 1e-6 relative.

Precision in float32 (to be confirmed by the CPU emulation test, section 5): form every angle as
$2\mathrm{asin}(|\hat u - \hat v|/2)$ from unit vectors, never as an arc cosine of a dot product; subtract the face
center from the Sun and occulter positions before normalizing (Sun at 7.8e8 km against a face at 1.6e3 km:
float32 keeps 6e-8 rad, against the 1e-6 rad the light curve needs); keep $x - \rho$ in the band coordinate
(about 117 solar radii on Europa: float32 resolves 7e-6 of a solar radius there, 0.006 s of contact time).

## 4. Dispatch: one process, no churn

- The plan, the eclipse-free retraces and the frame pass are host work done once per run, before the
  thermal session opens. They add no GPU dispatches.
- The flagged-interval data ride in the existing persistent session: the host appends the arrays of
  section 3 to the kernel arguments (appended last, as every recent argument was, so the existing argument
  indices stay valid) and uploads them once per face batch, in the same `uploadInitialTemperature` /
  per-batch upload that already moves `flux_all`. No extra kernel launches, no extra processes.
- Multi-die pool (`thermal_gpu_pool`): every die receives the same per-session interval and track arrays
  (small) and its own batch's slot arrays, exactly as it receives its own batch of `flux_all`. The
  round-robin batch assignment is unchanged.
- Self-chunked sub-dispatches (`t_offset`): the interval flag is indexed by the global step `tg`, so a
  sub-dispatch boundary inside an event needs no special case; the legacy substep count of a flagged
  interval is computed from `tg` and is therefore identical in every sub-dispatch.
- The last interval of a session with no next frame (`flux_mode 2`, hold): hold $\hat D$ and $\hat E$ at
  the last frame and apply $E(t)$ over the held interval; the host says so once per run.

## 5. Validation (prepared, not run)

- CPU emulation (runs in CI, no GPU): a float32 mirror of the kernel's light curve, contact search and
  substep integral against the double-precision CPU code: $|E_{32} - E_{64}| < 10^{-4}$, contacts within
  0.1 s, substep integrals within $10^{-4}$ of the eclipse deficit.
- GPU parity (needs the GPU; follows the launcher rules in
  [gpu-wedge-guardrails.md](gpu-wedge-guardrails.md): fan guard, GPU lock, one engine process at a time,
  at least 120 s between processes, a committed tree, a last-dispatch marker before each dispatch): Europa
  ico5 at 192 steps per orbit with both column steps, GPU minus CPU of the key-on minus key-off difference
  below 0.2 K at every frame, and the key-off GPU run unchanged against the GPU baseline.
