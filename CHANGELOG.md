# Changelog

## v1.3.0 (2026-12-28): corrected beamed emission, eclipses between output times, and runs that stop on failure

The engine reports itself as 1.3 (`engine 1.3` in the run log, `engine_version=1.3` in
`provenance.txt`); the Python package is 0.6.0. Rebuild after updating: an engine built from an
earlier revision keeps its old behavior. Entries marked "changes results" list the runs whose
numbers differ from v1.2.0 with default settings.

- **GPU host profile written only by `--calibrate-gpu` (changes no simulation result):** the
  in-run auto-calibration of an ordinary GPU run wrote its measurement both to the per-grid cache
  and to the host profile `~/.ptm3d/machine_profile.json`, so the last grid any run calibrated, a
  small test mesh included, silently replaced the host's profile, with no copy of the old one. An
  ordinary run now writes only its grid's entry in `calib_cache/` and leaves the host profile
  unchanged. `ptm_thermal_sim --calibrate-gpu` is the only writer of the host profile, and it
  first keeps the previous file as `machine_profile.json.bak-<UTC time stamp>`. Profile files are
  written to a temporary file and renamed into place, and they now record the engine that produced
  them (version and commit) and `pass_complete`, written last (schema 3). A schema-3 profile
  without `pass_complete: 1`, or with a non-finite value, a negative cost, or a ceiling above
  50,000 timesteps, is reported and ignored; the run then starts each GPU solve at the
  conservative 50 timesteps per launch and sizes later launches from the duration of earlier ones,
  as it does with no profile. Schema-2 profiles load as before. A manual calibration's ceiling is
  never above that 50,000-timestep limit. New checks in `test_machine_profile`.

- **Output files: the remaining product writers are checked (exit code 1 on a failed write):**
  after the earlier change to output writes, several writers still wrote in place and did not
  check the final flush. A failed or short write of `statistics/effective_albedo.bin` or
  `body_positions.csv` left the file truncated (a full disk cut `effective_albedo.bin` to 1,023
  of 1,280 values) or missing, and the run exited 0 with `run_complete.txt`. These are now
  written to `<name>.partial` and renamed only when complete: `effective_albedo.bin`,
  `body_positions.csv`, the stride-path `metadata.txt`, the per-location CSVs, the raw
  statistics (`statistics/_raw/`), the indirect-band frames and the band entry rewritten into
  `metadata.txt`, the thermal VTK file, and the raw ice-stability files. A failure removes the
  partial file, names the path and the system error, and the run exits with code 1 (the
  location and ice products through their existing exit codes). The ice-retention products,
  the shadow-depth maps and the mesh VTK files now check the write after closing the file and
  remove a file that was not written in full. `scripts/test_output_write_failure.py` adds a
  file taken by a directory (`body_positions.csv`, `effective_albedo.bin`, `metadata.txt`) and
  a 1,024-byte file-size limit. Normal runs are unchanged.

- **CPU scalar thermal: a failed absorbed-flux computation stops the run (exit code 1):** on the
  scalar path (`--no-simd-batch`), when the absorbed flux could not be computed (input arrays of
  the wrong size, or the flux composer failed), the error was printed and every facet was then
  integrated with zero flux at every step. The run ended normally with all facets at the
  geothermal floor, and exit code 0. The driver now checks the size of the flux array and stops
  with exit code 1, as the SIMD path already did. Runs whose flux is computed are unchanged.

- **Tests: the check that stops a run with a missing temperature is unit-tested:** the check that
  runs before frames and statistics are written (`temperatureWindowComplete`) moves unchanged
  from the driver to `src/cpp/main/temperature_window.h`. New test `test_temperature_window`,
  run in CI, confirms that 0 K, NaN, an infinite or a negative value, and a series that ends
  inside the window each stop the export, and that a complete window passes. No change to the
  compiled engine's behavior.

- **GPU thermal: a solve that does not complete stops the run (exit code 1):** when a persistent
  GPU thermal solve returned early (no kernel, a buffer or kernel-argument failure, a failed
  OpenCL call that was only logged), the run used to carry on with the batch's temperatures at
  0 K whenever ice stability was off. It printed the error in the middle of the log, wrote
  statistics/temperature_* of 0 K and temperature frames of 50 K, and exited 0. The two solves
  now return whether they completed (`[[nodiscard]] bool`), a failed OpenCL call inside them
  fails the solve, and the driver stops at the first failed solve with one message naming the
  batch: the whole-mesh solve and the coupling re-thermal (which no longer falls back to the
  CPU for this failure) end with exit code 1 before any product is written, and
  `--calibrate-gpu` returns 5. Runs whose solves complete are unchanged. New test
  `test_gpu_solve_status` (GPU build, needs no device), run in CI.

- **CPU scalar thermal: a failed column stops the run instead of reporting 200 K (exit code 1):**
  on the scalar paths (`--no-simd-batch`, the streamed path, the scalar re-thermal), a facet
  whose column model failed, or returned the wrong number of temperatures, used to be given a
  constant 200 K at every step, with one ERROR line per facet and exit code 0. The exception
  inside the column model (`Model::run`) was also caught and not passed on, so the caller saw a
  normal return. The failure is now passed to the driver, which names the facet and stops with
  exit code 1. No placeholder temperature is written anywhere. Runs whose columns complete are
  unchanged.

- **Temperature frames: no 50 K placeholder (exit code 1 instead):** the frame export used to
  write 50 K wherever a surface temperature was missing, not finite or not above 0 K, and two
  window copies filled steps past the end of a facet's series with 50 K, one of them with no
  message. A failed GPU solve, for example, produced frames of a uniform 50 K that look like a
  cold body. Before the frames and statistics are built, the run now checks that every facet has
  a finite temperature above 0 K at every step they read, and stops with exit code 1, naming
  the first missing value, if not. A window longer than the thermal series is an error. Runs
  with complete temperatures are unchanged.

- **Output files: a failed write stops the run (exit code 1) and the run marks its own
  completion:** a run whose output files could not be written (a read-only directory, a full
  disk, a name taken by a directory) used to print errors and the warning "Failed to write
  output data files" and then exit 0, and a full disk could leave truncated statistics files
  under their final names. Now the statistics, stride frames, mesh.ply, time_steps.txt and
  metadata.txt are written to `<name>.partial` and renamed only after the data reached the disk
  (temperature and flux frames already were). A failed write removes the partial file and names
  the path and the system error. The run finishes the rest of its export and exits with code 1.
  A run that exits 0 writes `run_complete.txt` last (status, exit code, engine version), and a
  marker left in the directory by an earlier run is removed when a run starts, so a reader can
  tell a finished run from a failed or interrupted one. New test
  `scripts/test_output_write_failure.py` (read-only directories in CI; a full disk image with
  `--disk-image` on macOS).

- **Removed: source files and a build option that nothing builds or loads:** the adaptive
  time-stepper factory `thermal_utils.h` (it included two headers that are not in the
  repository), the H-matrix profiler `profile_hmatrix.cpp` (no target), the unused copy of the
  radiosity kernels `radiosity_kernels.cl` (the solver compiles only the embedded kernel text;
  its build-tree copy and install line go with it), and the `BUILD_TESTS` option, which could
  not be configured because the `tests/` directory it added does not exist. The compiled
  programs are unchanged.

- **Exosphere: ballistic hops weighted by the landing density per unit area (changes every
  exosphere transport result):** the transport gave each target face the weight P(d) A_j,
  where P(d) is the density of the hop length, (d/L^2) K0(d/L) with L = 2kT/(mg). P(d) already
  counts every landing point on the circle of circumference 2 pi d around the source, so
  multiplying it by the target area counted that circle a second time. Distant faces were
  favored in proportion to their distance and the source's own face was under-weighted. On a
  plane the mean hop of the transported mass came out (8/pi) L instead of (pi/2) L, 16/pi^2 = 1.62
  times too long, and the density per unit area vanished at the source instead of being largest
  there. Every transport
  path had the error: the four matrix builders, the matrix-free product used by the multiscale
  evolution, and the fixed-temperature operator of the sputtered water. They now use the landing
  density per unit area K0(d/L) / (2 pi L^2) (`hopAreaDensity`), and the source face keeps the
  exact disk integral 1 - (r/L) K1(r/L) (`hopSelfFraction`, with a new `besselK1`) instead of a
  six-point quadrature of the hop-length density. Each source still deposits its emission less the
  escaping share. Exosphere results computed with earlier versions (redistribution, deposition
  maps, sublimation and deposition rates) are affected and should be recomputed. The thermal
  model is not affected: `ptm_thermal_sim` does not use the exosphere module. New test
  `test_hop_kernel` (closed forms, a Monte Carlo of the launch law, and the mean hop of every
  transport path on a sphere), now run in CI. The derivation in `src/cpp/exosphere/README.md`
  is rewritten. `test_bessel_k0_and_areas` now checks the physical hop moments (pi/2 and 4)
  instead of the old 8/pi, and the control case of `test_superstep_deposition` (no step limit)
  is checked against the 1.5 x threshold bound that the limit guarantees, because with the
  shorter hops it overshoots by 1.6 x, not the 2 x it was required to reach before.

- **Removed: unused functions of the thermal solver:** four functions no code calls
  (`Planet::loadThermalInertiaMap` and `getThermalInertia`, `Model::eventLimitedDt`,
  `initializeBatchGrid`), two unused accessors and two file-scope helpers. Results are unchanged.

- **Beamed emission: micro-facets weighted by their true area (changes results with
  `radiation.beaming: true`):** the directional emission factor chi of the Smith (1967) roughness
  model averaged over the slope distribution without the factor sqrt(1 + p^2 + q^2), the true
  area of a micro-facet per unit horizontal area. The slope distribution counts horizontal area,
  so the steep micro-facets facing a low Sun were under-counted, and a rough surface at one
  temperature emitted up to 7% less than a Lambertian surface at grazing angles. The integrand
  now carries the factor (Heitz, 2014, Eqs. 14 and 64), and chi of an isothermal surface is 1 in
  every direction. Toward a low Sun the excess of chi over 1 grows by about 13% (8 to 28% across
  the wall-to-floor geometries checked). On a polar crater with beaming at 32.5° RMS slope (the
  140,091-face lunar polar mesh of docs/radiation-exchange.md §8.5), the summer maximum
  temperatures of the cold-trap faces rise by about 1 K (median 1.15 K, at most 2.0 K) and
  sunlit surfaces are unchanged (0.01 K). Only runs with beaming enabled change. New test:
  `test_beam_chi_reference`.
- **Removed: the disabled block of `ptm_exosphere_main.cpp`:** about 1,600 lines inside `#if 0`
  (a stand-alone `ExosphereSimulator`, a VTU exporter and a PLY loader that `main()` does not
  use) are deleted. Nothing compiled changes. The `--equatorial-ice` and `--polar-ice` options
  were already parsed and then ignored; they are left as they are.

- **H-matrix view-factor build on arm64 (crash fix):** on Apple silicon the in-engine H-matrix
  build stopped with `Unhandled exception: vector` on rough meshes. Two different structures in
  the radiation module shared the name `radiation::RayCandidate`, and the linker merged the
  `std::vector` code generated for them, so one builder's vectors were reallocated with the other's
  element size. The sparse builder's structure is now private to its file. No change on x86-64,
  where the merged code was not used; H-matrix matrices that an arm64 build of an earlier version
  completed on rough meshes may be corrupt and should be rebuilt.
- **Removed: unused functions of `ptm_thermal_sim.cpp`:** fifteen functions that nothing calls
  (the old location exports and per-location thermal runs, a checkpoint writer, two ASCII VTK
  writers, and older binary frame writers with their index helper), with
  `IlluminationModel::calculateLocationIllumination`, whose only caller was one of them, and the
  two unused time-grid accessors `clearExternalTimeGrid` and `hasExternalTimeGrid`. Results are
  unchanged.
- **Sparse view factors: the cluster cull is off by default (changes results on rough
  terrain):** `radiation.use_cluster_cull` now defaults to `false` in the engine, the parser and
  the Python defaults. The cull drops candidate pairs on the mean normals of octree leaves, not
  of the faces, so on rough terrain it removes pairs of faces that see each other. In a synthetic
  test (the 85°N crater mesh `data/meshes/lunar_crater_85N.ply` with every vertex moved
  vertically by a random amount of 5 m standard deviation, CPU, the engine's standard sparse
  builder, one lunation at 2 h steps), the lunation-mean temperature of faces never lit over the
  lunation was up to 48.9 K higher with the cull off, and 39 of those 10,510 faces changed by
  more than 2 K. In an independent ray test of the 40 largest dropped entries, both faces of
  every pair are turned toward each other and nothing lies between them. On the unmodified
  crater the matrices with and without the cull are identical. The build took 0.67 of the time
  without the cull on both meshes. Of the seven CPU validation arms, six are byte-identical. The
  arm that builds a sparse matrix in the engine (80°N crater) changes by at most 0.011 K in the
  mean temperature, 0.005 K in the maximum and 0.002 K in the minimum. Setting
  `use_cluster_cull: true` or `--rad-cluster-cull` still enables the cull, and the run prints
  one warning that it is approximate. A matrix already saved to `view_factor_file` is read as
  stored, so a cached matrix built with the cull is reused until it is deleted or renamed. New
  test: `test_vf_cluster_cull`.
- **Removed: unused code in the thermal solver:** a file-scope set of per-thread work arrays
  that the member `Profile::memory_pool` hides, an unused helper, four declarations of functions
  that are never defined (`albedoVar`, `heatCapacity`, `thermCond`, `autoTuneTimeStepping`), a
  disabled `#if 0` block of SIMD update paths in `thermal_model.cpp` and unused local variables.
  Results are unchanged.
- **Sparse view factors at every mesh size (changes results above 100,000 faces):** the engine
  no longer switches to the H-matrix for meshes of more than 100,000 faces. A run that builds its
  view factors gets the sparse matrix, the validated default, unless the configuration sets
  `radiation.use_hmatrix: true`. A run that solves an H-matrix (built in the engine or loaded from
  a file) prints a warning that a non-standard radiative-exchange method is in use; the empty
  stub under a `PTM_HMATRIX_VF_REPLACE` matrix does not. Runs that load a view-factor file, and
  runs of up to 100,000 faces, are unchanged. A sparse build that reaches its memory cap now
  stops with an error instead of returning a matrix in which the faces selected last lost
  partners, and a run that sets `PTM_HMATRIX_VF_REPLACE` without loading a view-factor file
  stops instead of building a sparse matrix that Gauss-Seidel would solve in place of the
  replacement. New test: `test_vf_method_default`.
- **Removed: unused ray-tracing code of the illumination module:** the SIMD ray-batch path of
  `IlluminationModel` (8- and 16-wide packet tracing, the batch queue that fed it, the AVX-512
  check and its diagnostic print, and a single-ray wrapper), which nothing called, and unused
  accessors and helpers of `IlluminationModel`, its `Ray` structure and `occultation.h`. Results
  are unchanged.
- **New: eclipses by the primary resolved between output times (`illumination.resolve_occultations`,
  default off; CPU SIMD-batch solver).** An ephemeris-only pass flags the intervals, in the
  spin-up and the output window, in which the primary covers part of the Sun for any face. Inside
  them each face's direct sunlight follows its own limb-darkened light curve, with the primary's
  oblate limb from the SPICE figure, times its eclipse-free direct flux, integrated exactly over
  every thermal substep; at the bracketing frames the forcing is rebuilt the same way, with the
  albedo of the uncovered disk. With `thermal.column_step: midpoint` no substeps are added; with
  the default step the substeps are shortened to at most 60 s from each partial phase to 1 h after
  it. Measured against 7.5 s (Europa) and 15 s (Moon) references: Europa 0.08 K (26 min) and
  0.15 K (1 h) frame error with the midpoint step, against 4.3 and 5.5 K without the key; Moon
  total eclipse 0.10 K (15 min) and 0.59 K (1 h, a face whose sunrise falls in the egress).
  Contact times agree with SPICE `gfoclt` to 0.08 s. With the key off, every output is
  byte-identical to the previous version (7 CPU validation arms, 4,458 files). With the key on,
  runs with no primary or no eclipse are unchanged; the Europa quickstart and the 80°N crater
  tutorial (through the eclipses in its spin-up) change, by up to 0.09 K and 0.22 K in the
  statistics. GPU, CPU scalar, streamed and lateral-conduction runs stop with an error when the
  key is set. See [thermal-model.md §6.4](docs/thermal-model.md#64-eclipses).
- **Removed: unused code in `ptm_thermal_sim.cpp`:** the mesh import helper
  `importMeshWithFallback` (never called; the ASCII PLY reader it fell back on stays, it has
  other callers), the constant `DEFAULT_ICE_ALBEDO`, a declaration of a five-argument
  `writeLocationDepthCSV` that had no definition (the six-argument function that writes the
  depth CSV files stays), and the defaulted move operations of the joining-thread wrapper,
  which is never moved. Results are unchanged.

- **Found: during eclipse partial phases the default composition infers the incidence-angle albedo
  from the occulted flux** (PTM-1067). A partly covered disk is treated as light at grazing
  incidence, so the absorbed direct flux is too low by up to 15% (Hapke law) or 61% (Hayne law),
  and lunar frame temperatures during a total eclipse run up to 30 K (Hapke) or 51 K (Hayne) too
  cold, at any cadence. Unchanged with the key off; corrected inside eclipses with
  `resolve_occultations: true`. Terrain sunrise frames have the same inference and are not
  corrected. See [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

- **Removed: unused functions in the radiation module:** the source files `face_selection.cpp`
  and `face_selection.h` (horizon angles, permanently shadowed faces and depression faces; no
  file includes the header), the `getLeaves` methods of the H-matrix quadtree and octree, four
  `ViewFactorCalculator` methods (`computePair`, `computeSkyViewFactor`,
  `computeWithPrecomputed`, `computeFaceArea`), `ViewFactorMatrix::getRowNNZ`, and accessors
  that nothing calls (`buildThreads` and `isMemoryMapped` of `HMatrixViewFactor`,
  `clearSolarSourceAlbedo` and `hasSolarSourceAlbedo` of `RadiositySolver`,
  `FaceSelector::classifyGeometric`, `RadiationExchangeManager::getClassification`). Results are
  unchanged.

- **Fixed: faces in eclipse lost their direct sunlight under the chord and reference solar-disk
  schemes (PTM-1053).** With `illumination.solar_disk_scheme: chord` or `reference`, a face whose
  solar disk the primary overlaps (an eclipse; the Earth for the Moon) is computed by the legacy
  disk sampler. The faces in eclipse were passed to it as a compacted list, and the sampler used
  the position in that list where it needed the face id: as the source triangle that a shadow ray
  must ignore, and as the seed of the sample rotation. When the shadow ray starts at the face
  (`PTM_ILLUM_RISE_EPS=1` with `PTM_ILLUM_RISE_HABS=0`, or `PTM_ILLUM_TOPO_SELFSKIP=1`), about
  half of the faces in eclipse then hit their own triangle and received zero direct flux, at
  random, on every eclipse frame. With the edge-proportional rise-epsilon floor or the default
  offset origin the lit fraction was right, but the floor and the sample pattern were those of
  another face. The sampler now takes the face ids explicitly and reads every per-face quantity by
  face id, so it cannot be given a compacted list. Each face in eclipse now gets exactly the value
  of a `legacy`-scheme run. Frames without an eclipse, and runs with the `legacy` scheme, are
  unchanged byte for byte. Affected releases and how to tell whether a run was affected:
  [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md#advisories-for-results-from-earlier-versions).
  New test: `test_eclipse_subset_face_ids` (an eclipse on a synthetic open patch: the chord run
  must equal the legacy run on every face for four shadow-ray configurations; the sampler on any
  subset of face ids must equal the full call), run in CI.

- **Removed: unused code in the illumination and radiation modules:** three file-scope helpers
  of `illumination_model.cpp` that nothing calls (a flat-disk horizon fraction, a limb
  projection factor and an Embree error callback that is never registered), the Embree device
  handle `ViewFactorCalculator` stored but never used (the constructor keeps its parameter), an
  unused counter in `view_factor.cpp` and unused local variables in the two modules and their
  tests and tools. Results are unchanged.

- **Behavior change: the GPU thermal column is compensated by default**
  (`thermal.gpu_column_precision: compensated | float32`). **`float32` restores the previous
  behavior exactly**, bit for bit. GPU thermal runs change by about 1e-3 K on short cases (at most
  1.2e-3 K on the crater validation arm) and by tenths of a kelvin at depth over multi-year
  histories (below). `provenance.txt` records the column a run used (`gpu_column_precision`).
  The GPU thermal solver stored each node of the subsurface column as one single-precision number
  and added each substep's change to it. Below about 0.5 m that change is smaller than half a
  float32 unit in the last place, so the slow relaxation of the deep column after spin-up, or a
  seasonal trend, was rounded away or kept only in part. Over multi-year GPU histories the deep
  column came out too cold, and deep ice tables too shallow. On the shipped 80° N synthetic crater
  (2.51 m column, 6-hour step, three years) the single-precision GPU column was too cold against
  the double-precision CPU column by a median of 0.17 K at 0.49 m and 0.26 K at 1.0 m (at most
  0.55 K), and ice tables between 1.0 and 1.75 m were 6.4 cm too shallow (median). `compensated`
  holds each node as two float32 numbers, solves the Crank-Nicolson step for the change, and adds
  the change with an error-free sum. Legacy and midpoint steps both have this form. On the same
  case it agreed with the CPU to 0.003 K at 1.0 m and to 0.12 cm in table depth. It costs 4 bytes of
  device memory per face and node, and on these cases 13-19% more GPU kernel time and 2-3% more run
  time.
  The compensated state is written to the checkpoint (PTMT version 3); older checkpoints load with
  the low part zero, which is exact. `float32` reproduces earlier GPU runs bit for bit, and the CPU
  solvers ignore the key. GPU runs with a single-precision column reaching 0.5 m print a
  `PTM-1058 ADVISORY` with the slowest rate the column can follow. Criterion and measurements:
  `docs/thermal-model.md` §6.5. New tests: `test_gpu_column_compensation` (the kernel source on
  the CPU in three precisions, in CI) and `test_gpu_pool_cpu_equivalence` (the multi-device
  thermal pool on the OpenCL CPU device).
- **Removed: unused GPU helpers:** `OpenCLContext::buildProgram` and `buildProgramFromFile`
  (every kernel build calls the OpenCL C API directly), `printOpenCLInfo`,
  `BVHGPUPool::getAggregatedStats` with `IlluminationModel::getGPURayTracerStats`, its only
  caller, and `IlluminationModel::uploadMeshToGPU`, which did nothing. Results are unchanged.
- **GPU: the engine never zeroes an OpenCL buffer with a fill call, and checks its zeroing at
  initialization.** On the AMD Radeon PRO W6800X under Apple OpenCL 1.2, `clEnqueueFillBuffer`
  reports success and leaves garbage in the buffer. A development version of the compensated
  column used it, and its two-GPU results were wrong by up to 18.9 K while every CPU test passed.
  No released version called it. `scripts/check_no_fill_buffer.py` (in CI) now refuses any OpenCL
  fill call in the repository, and at context creation the engine checks once per device that a
  blocking write of zeros zeroes a buffer, and stops with an error if it does not
  (`docs/dev/gpu-wedge-guardrails.md` §2c).
- **Removed: unused code in the mesh, viewshed, camera, exosphere and tools modules:** two
  angle constants and a PLY type-size helper in `mesh_utils.cpp`, a helper of the ellipsoid mesh
  test, a tolerance constant and three vector lambdas in `viewshed_analyzer.cpp`, and unused
  local variables (where a local held the result of a call that prints or computes something,
  the call stays). The compiled programs are unchanged apart from the removed code.

- **Behavior change: Earth's reflected light now follows Earth's measured phase curve by
  default** (`illumination.primary_phase_function: auto | lambert | earth_empirical`; `auto`, the
  default, is `earth_empirical` when the primary is Earth and `lambert` for every other primary).
  **`primary_phase_function: lambert` restores the previous behavior exactly**, bit for bit (the
  seven CPU validation cases, including the double-precision sums, and the eight GPU cases).
  Until now the sunlight a primary body reflects onto the surface was always that of a Lambert
  sphere with the body's Bond albedo (Earth 0.306). `earth_empirical` treats Earth as a Lambert
  sphere with a phase-dependent apparent albedo A\*(a) = 0.31024 − 0.34453 cos a +
  0.36503 cos² a, fit to the 1998-2014 earthshine measurements, DSCOVR/EPIC near full phase and
  EPOXI, and normalized to the bolometric Bond albedo 0.294 (geometric albedo 0.2205, phase
  integral 1.333). Size of the change: Earth's reflected flux is 8% higher at full Earth, 25%
  lower near 60° phase, about the same at quarter phase, and 2.4 to 2.9 times higher at crescent
  phases from 135° to 150°; the mean over a lunation is within 2% (−1.8%). Temperatures change
  only on faces that see Earth: on the shipped synthetic craters by at most 0.11 K at any time
  and 0.023 K in the mean, and on permanently shadowed faces near 50 K that see Earth (an
  idealized 89°N bowl) by at most 0.11 K at any time and 0.0095 K in the mean; direct sunlight, Earth's thermal
  emission and every non-Earth primary (Europa, generic bodies) are unchanged. Validation cases
  and comparisons that span this release need `lambert` on the new side
  (`docs/dev/validation-baselines.md`). The run log and `provenance.txt` say which law a run
  used. `earth_empirical` is refused for a
  primary other than Earth unless `primary_phase_function_force_any_primary: true`, and an
  unknown name is an error. Every path that computes Earth's reflected flux uses the selected
  law: the per-face fluxes, the per-face ray budget of the primary disk, and the flux cubes.
  Derivation, data and uncertainty: `docs/primary-reflected-flux-derivation.md` §8.
  New tests: section 6 of `test_primary_disk` (the law against its fit table, its Bond albedo by
  quadrature and in closed form, the Lambert limit bit for bit, limits and scaling) and
  `scripts/test_earth_phase_function.py` (configuration refusals, and the engine's Earth flux
  against an independent SPICE evaluation over one synodic month, within 6 × 10⁻⁸ for both
  laws); both run in CI. `scripts/ptm_primary_flux_check.py phase` checks a run against the law
  its `provenance.txt` records. `scripts/earth_phase_figure.py` draws the comparison with the
  measurements (`docs/figures/earth_phase_function.png`).

- **Removed: the unused memory-mapped illumination cache:** `src/cpp/fileio/memory_mapped_io.cpp`
  and `memory_mapped_io.h` (memory-mapped files and a chunked illumination cache file that no
  program called). The `fileio` library is now header only (`frame_naming.h`). Results are
  unchanged.

- **`test_bowl_crater`: the GPU-against-CPU radiosity checks are opt-in.** On a GPU build they
  dispatch OpenCL work, and they ran whenever a device existed, including in checks meant to use
  the CPU only. They now run only with `PTM_TEST_GPU=1`; then a host with no usable OpenCL device
  fails the test instead of skipping, so a request for GPU coverage cannot pass without it.
  Without the variable the checks are reported as skipped on every case (`12 of 12 verdicts
  passed (4 skipped)`), and the first line of the output says whether the GPU arm is on,
  skipped or not built. An unparseable value is a usage error (exit 2). CI checks all three.

- **Removed: unused functions in the map, mesh and orbit code:** in the maps module, the
  single-location albedo lookup and five accessors of `AlbedoManager`, the CFITSIO error-text
  helper of `FITSReader`, and ten functions in `spatial_map.cpp` (two data accessors, offset
  and scale, triangle averaging, two point-in-triangle tests, a triangle hash and a coordinate
  check); `MeshUtils::getBodyRadius`; and in the orbit code the spin-pole and mean-radius
  accessors and four `KeplerianPropagator` methods (true anomaly, orbital radius, heliocentric
  distance, period). Results are unchanged.

- **Ice stability from the retention of ice over an age (new default):** with
  `thermal.compute_ice_stability`, `statistics/ice_depth.bin` is now the depth of the ice table
  after an age (default one billion years). Each layer of the column starts with ice; ice is lost
  by vapor diffusion through the dry regolith that forms above it, at the time-mean sublimation
  rate the run computes at every depth node, and the ice table retreats downward. The initial ice
  fills the pore space, with the porosity of the regolith density profile the thermal model uses
  (`ice_inventory: pore_filling`, with the grain density of the body: 3100 kg m<sup>-3</sup> for
  the Moon and Mercury; a generic body must state it), or is a fixed mass
  fraction (`weight_fraction`, default 0.056). New outputs: `ice_retention_class.bin` (ice in the
  top layer, at depth, or none within the column), `ice_table_layer.bin`,
  `ice_toplayer_lifetime.bin`, `ice_column_lifetime.bin`, `ice_exposed_loss_tau.bin` (the
  thickness of exposed ice lost in the age) and `ice_retention.txt`. New settings in
  `thermal.ice_stability`: `criterion`, `retention_age_gyr`, `ice_inventory`,
  `ice_weight_fraction`, `grain_density_kgm3`. The flux-threshold criterion remains for one
  release as `criterion: flux`, written to `ice_depth_flux.bin`; a configuration that sets
  `flux_threshold_kgm2s` gets both products and a notice. A fixed threshold is a fixed thickness
  of exposed ice lost per age (3 × 10<sup>-14</sup> kg m<sup>-2</sup> s<sup>-1</sup> is about 1 m
  per billion years), and the retention criterion falls between the two thresholds in use.
  Temperatures and every other output are unchanged. `ptm_merge_chunks` computes the products
  from the merged sums with the same code, and `ptm_merge_chunks --ice-only` re-evaluates a
  finished run at another age, initial ice or threshold without running it again. The retreat
  integral is evaluated in closed form between depth nodes, so it stays exact where the
  sublimation rate falls by orders of magnitude between the first two nodes. New tests:
  `test_ice_retention` (closed-form retreat of the ice table, a steep rate drop across the first
  node interval, grid convergence) and new gates in `scripts/test_ice_stability_engine.py`
  (agreement on every face with a separate reference integrator,
  `scripts/ice_retention_reference.py`, chunked against direct, offline against in-run, nesting
  between the two thresholds); both run in CI. `ice_retention.txt` carries a checksum of every
  retention file, and the readers (viewer, `ptm.results`, COG exporters, site lookup) take
  `ice_depth.bin` as the retention depth only when it matches; one without a record is labeled as
  the legacy flux depth, and one that does not match is refused (`ptm.ice_products`). A run with
  ice stability, and `ptm_merge_chunks`, first remove the ice files an earlier run left in the
  output directory, and say which. The COG exporters map `ice_retention_class` and
  `ice_table_layer` from the nearest face with majority (MODE) overviews, so every pixel is a
  class or a layer index; they were interpolated like a temperature, and about 2% of the pixels
  were values that are neither. The derived `psr_mask` takes the same path (1.3% to 2.7% of its
  pixels were neither 0 nor 1), and `--resume` re-exports any of the three written before. The retention criterion describes ice in the pores of a regolith
  of rock grains: it is refused before the run for Europa, whose regolith is ice, and for a
  generic body until `grain_density_kgm3` is set; `ice_retention.txt` records the body and where
  the grain density came from. The flux criterion is unchanged on every body.

- **Removed: unused functions of the exosphere module:** `ExosphereModel::solveSteadyState`,
  `calculateMassBalance`, `calculateLatitudinalDistribution`, `exportTransportMatrix` and
  `exportStatistics`, `PTMExosphereIntegration::exportTransportMatrix`,
  `SphericalSpatialIndex::queryNeighbors`, `needsRefresh` and `hasNoniceMap` had no caller and
  are deleted. Nothing the exosphere programs compute or write changes.

- **Ice stable at the surface, and the threshold in physical units:** ice is now stable at the
  surface where the time-mean sublimation of exposed ice is at most the threshold
  (μ⟨E(0)⟩ ≤ J<sub>0</sub>). Until now a face was filed at the surface only when its surface
  never rose above about 56 K, and every other face that met the criterion at the surface got a
  spurious depth of a few micrometers. On the synthetic 80N crater without radiation exchange, 2
  faces move from 6.5 μm to the surface. Nothing else in `ice_depth.bin` changes, and no
  temperature changes. The default threshold is unchanged: 3 × 10<sup>-14</sup> kg m<sup>-2</sup>
  s<sup>-1</sup> is 947 kg m<sup>-2</sup>, about 1 m of ice, per billion years (exposed ice at
  114.4 K); Schorghofer and Taylor (2007) and Paige et al. (2010) use 1 kg m<sup>-2</sup>, about
  1 mm, per billion years (3.17 × 10<sup>-17</sup>, 101.3 K). The run log and `provenance.txt`
  (`ice_depth_threshold`) state the threshold in these units. `ptm_merge_chunks` now solves the
  merged ice depth with the threshold the chunks were run with (it used its own default of
  3 × 10<sup>-14</sup> whatever the configuration said); `--J0` overrides it with a warning, which
  also writes a second threshold layer from the saved sums of any run. A GPU solve that carries
  the ice accumulator and fails to complete or to read it back now stops the run, instead of
  leaving zeros that read as ice stable at the surface. New tests:
  `test_ice_stability_criterion` (closed-form checks of the criterion) and
  `scripts/test_ice_stability_engine.py` (production defaults, every face against the
  criterion, and a chunked run at a non-default threshold); both run in CI.
- **Removed: the unused copy of the albedo-file reader in `albedo_map_generator`:** the tool
  carried its own `importAlbedoMapFromFile`, identical to the engine's and never called by the
  tool. The engine's reader is unchanged.

- **Removed: unused functions of the viewshed, camera and tool modules:** five
  `ViewshedAnalyzer` functions (`analyzeRegionVisibility`, `getFacesInRegion`, `getFacesFromMask`,
  `batchRaycastWithDistance`, `cartesianToLatLon`), `printViewshedSummary` in
  `dark_horse_viewshed`, `PhotometricModel::reflectedIF`, `fixOutOfRangeElevations` in
  `dem_mesh_generator`, two projection helpers in `dtm_to_ply_delaunay`, and the read-back and
  reset functions of the thermal-solver disclosure had no caller and are deleted. Nothing any
  program computes or writes changes.

- **Ice depth from the radiation-coupled temperatures:** with radiation exchange on, the
  ice-stability depth (`statistics/ice_depth.bin`) was computed from the whole-mesh solve made
  before the indirect flux was added, while the temperatures beside it came from the coupled
  re-solve. Every face that receives scattered sunlight or thermal emission from the terrain was
  affected, on the CPU and the GPU, in single runs and in chunked runs. The coupling re-solve now
  recomputes the time-mean sublimation rate of the faces it re-solves, over the same window, and
  replaces their earlier values (a later coupling iteration replaces again). Temperatures do not
  change. Ice depths of coupled runs change: on the synthetic 80N crater, all 1,406 faces with
  surface ice lose it and 1,549 faces get deeper ice, and none gets shallower. Ice depths
  computed by v1.2.0 and earlier from a run with radiation exchange should be recomputed.
  `provenance.txt` records the temperatures used as `ice_depth_temperatures`.
  `scripts/test_ice_depth_coupled_radiation.py` tests this and runs in CI. The default
  `flux_threshold_kgm2s` of 3e-14 kg m-2 s-1 is now described as about 1 m of ice per billion
  years (it was described as 1 mm); the value is unchanged.
- **Removed: duplicated PLY readers in four view-factor tools:** `illum_check`,
  `vf_examine_pairs`, `vf_hemisphere_mc` and `vf_mc_flux` each had a copy of one of two binary
  PLY readers. One copy of each now lives in `src/cpp/radiation/vf_tool_ply_reader.h`, which the
  four tools include. The readers are unchanged, including their known limits.

- **Removed: unused Python functions:** `HorizonsClient._fetch_raw`, a helper of the ice-depth
  pipeline tests, a helper of `scripts/test_ice_stability_engine.py`, an equirectangular
  projection helper in `ptm_geotiff.py`, the five glyph and XML helpers of
  `viewshed_pv_animator.py` (with the three imports only they used), and `parse_pvd` and
  `ensure_field` in `vtk_visualizer.py`. Nothing in the repository called them.

- **No false "encountered in matmul" warnings from `ptm observe` on Apple silicon:** on Apple
  M-series processors the BLAS library behind NumPy's `@` can leave the divide-by-zero, overflow
  and invalid flags set after a correct product, and NumPy then warns "divide by zero encountered
  in matmul" and the like, many times per observation. The band radiance and its temperature
  derivative in `ptm.observe`, and the projections of `ptm.plots.globe`, `shape` and
  `mesh_angular_radius`, now use `np.einsum`, which does not call BLAS. The disk weights keep
  their `@` product, so that single-frequency results stay bit for bit, with those three warnings
  silenced there and an error if the product is not finite. Band results agree with the previous
  form to a few units in the last place (largest relative difference 6e-16). Every number printed
  by tutorial 7 and notebook 05, their figures, the per-face CSV and the single-frequency CSV are
  unchanged; the disk CSV of `ptm observe --band-um` changes in the last digit of a few columns,
  and is now the same from run to run (it took one of two values before, because the threaded
  BLAS product summed in a varying order). `src/python/tests/test_observe_fp_flags.py` runs these
  calculations with every floating-point exception raised and runs in CI.
- **Equations display correctly on GitHub:** GitHub's math renderer does not define
  `\thickspace`, which it printed in red inside 15 equations of `docs/thermal-model.md` and 6 in
  `illumination-model.md` and `radiation-exchange.md`, and browsers do not lay out the numbered
  rows that `\tag{...}` produces, so the 17 numbered equations of `thermal-model.md` fell apart into
  columns of symbols. Thick spaces around `=`, `+`, `-`, `<` and `\le` are removed (the renderer
  spaces relations itself), a number and its unit are separated by `\thinspace`, and equation
  numbers are written `\qquad \text{(B1)}`. Three `^*` and one subscript in a table of
  `src/cpp/exosphere/README.md` are rewritten in forms GitHub's Markdown leaves intact. The math
  is unchanged. `scripts/check_github_math.py` and `tools/check_markdown_math.py` previously
  checked only whether GitHub recognizes the math, and even suggested `\thickspace`; they now
  also report macros the renderer is known to break, from the list `tools/github_math_macros.txt`
  measured on a GitHub page, and warn about macros not yet seen working there.
  `scripts/test_check_github_math.py` tests both and runs in CI.

- **Removed: a duplicate of the total-memory query of the view-factor builders:**
  `view_factor.cpp` and `hmatrix_view_factor.cpp` each defined the same `getTotalMemory`. It is
  now defined once, in the internal header `src/cpp/radiation/host_total_memory.h` that both
  include. Results are unchanged.

- **DEM tools build with GDAL 3.13:** GDAL 3.13 (current Homebrew) returns a constant string list
  from `GetMetadata()`, and `dtm_to_ply_delaunay`, `dem_mesh_generator` and `test_dem_elevation`
  stopped compiling ("cannot initialize a variable of type 'char **' with an rvalue of type
  'CSLConstList'"). `src/cpp/tools/dem_elevation_gdal.h` now holds the list as
  `const char* const*`, which compiles with GDAL 3.13 and with earlier releases. Meshes are unchanged.
  GDAL 3.13 also reads the scale and offset of a JPEG 2000 DEM from its PDS label, so
  `test_dem_elevation_rule.py` still checks those heights but reports the label-fallback case as
  skipped instead of failing.
- **Removed: duplicate helpers of the exosphere test programs:** `make_icosphere` (seven
  identical copies), `readPLYMesh` (two) and `calculateFaceGeometry` (three) now live once in
  `src/cpp/exosphere/test_util.h`. The tests compile to the same code and print the same
  results.
- **Tutorial 5, radiation exchange on:** `examples/lunar_ice_degerlache_coupled.yaml` sets
  `radiation.max_neighbors: 100000` and saves its view factors under a new name. With the
  default limit of 500 partners per face, two thirds of the faces of this mesh lost their most
  distant partners, and the never-lit faces received half of their thermal infrared and were on
  average 12 K too cold at their maximum. The carbon dioxide cold traps (54 K) go from 0.02% to
  0.01% of the area and the water cold traps (110 K) from 1.94% to 1.90%. The limit is described
  in KNOWN_LIMITATIONS.md (item 14) and radiation-exchange.md §4.4. The engine default is unchanged.
- **Removed: the second copy of the heat-capacity polynomial `cpAtT`:**
  `lunar_property_map_generator` now uses the thermal module's `cpAtT`, which moved unchanged from
  `thermal_property_map.cpp` to `planetary_properties.h`, a header the tool already includes. The
  two copies were identical, and the tool's output is unchanged.

## v1.2.0 (2026-11-13): observing a simulated body, DEM heights, and the tutorials

The engine reports itself as 1.2 (`engine 1.2` in the run log, `engine_version=1.2` in
`provenance.txt`); the Python package is 0.5.0. Rebuild after updating: an engine built from an
earlier revision keeps its old behavior. Some default results change; the list below collects
every such change, and the entries after it give the measurements.

### Changes that affect results

Runs that give different numbers with default settings:

- **All runs with a geothermal flux:** the bottom boundary uses the bottom link's conductivity
  (PTM-853). Temperatures move by a few mK, warmer. Do not resume a chunked campaign across this
  version, and note that Qb inferred from an older thermal state reads about 1e-3 low.
- **Open patches whose primary sets below the limb** (Earth from a lunar site, Jupiter from a Europa
  patch): Earthshine and planetshine no longer reach faces through the body
  (`illumination.primary_disk_body_cull: true`, PTM-819). Flux cubes on open patches take the same
  body-sphere test (PTM-823).
- **Open cores with an occluder ring:** the body sphere radius R_occ is the minimum over the core and
  the ring, and a shadow-only curtain seals the core/ring seam (PTM-780). Shadows near the horizon
  change where the core sits above the ring.
- **Output windows shorter than one diurnal cycle** (chunk 0 of a chunked run, eclipse and flyby
  windows): the spin-up seed and, in radiation-coupled runs, the equilibration indirect flux change
  (`thermal.seed_window: auto`, `thermal.eq_indirect_subcycle: phase`). `legacy` reproduces earlier
  results.
- **GPU thermal runs:** the surface flux is interpolated within each output interval (PTM-808), and
  coupling re-thermals re-seed as the CPU does (PTM-812). `gpu_flux_forcing: hold` and
  `gpu_rethermal: resume` reproduce earlier results.
- **GPU illumination** (opt-in, `illumination.use_gpu`): shadow-ray decisions now follow the CPU path
  (PTM-794).
- **Meshes built with the DEM tools:** heights now follow the scale, offset and unit stored in the
  file. A Float32 raster in meters is no longer halved by `dem_mesh_generator` (PTM-911), a reference
  radius different from the body radius is applied by `dtm_to_ply_delaunay` (PTM-912), and
  `build_lola_ring.py` run on a PDS label with no options no longer places the ring near twice the
  body radius (PTM-907). Rings leave holes where the DEM has no data (PTM-910), and a ring near one
  raster edge keeps its full extent along the other axis. Rebuild meshes and rings made from these
  products with earlier versions.
- **Bodies built from a DAMIT shape model:** the DAMIT rotational phase (t0, phi0) is carried into
  `generic_body.spin` (PTM-914). Configurations written by earlier versions have zero phase, and
  their sub-solar longitude can be tens of degrees off (44 degrees for 433 Eros on the date tested).
  Fetch such bodies again. The two DAMIT bodies cached in `data/horizons_cache` still carry zero
  phase (PTM-922).
- **Microwave emission functions in `scripts/emission`:** the absorption coefficient is the intensity
  rate (electrical skin depths were twice too long), the slant path follows the refracted angle
  (PTM-906), the depth integral is exact per cell and always includes the half-space below the
  column (PTM-905), and a Planck-integral brightness temperature is added. Brightness temperatures
  from these functions move by about 0.5 to 3 K on the reference profiles, and
  `examples/python/fit_thermal_inertia.py` gives different fits.

Runs that used to finish and now stop with an error, or exit with a nonzero status:

- **Integer DEM rasters without scale metadata** stop with an error in `dtm_to_ply_delaunay`,
  `dem_mesh_generator` and `build_lola_ring.py` instead of being converted at an assumed 0.5 m per
  count. Give the scale explicitly (`--elev-scale`, or the generator's sixth argument).
- **`thermal.compute_ice_stability` on the CPU** now writes `ice_depth.bin` (PTM-405). The
  combinations that cannot (the CPU scalar solver, lateral conduction, `thermal.batch_checkpoint`,
  statistics off) stop before illumination; they used to run the whole window and write nothing. A
  run that ends without `ice_depth.bin` exits with a nonzero status.
- **Location series** (`output.series_output`, `--series-output`): a series that cannot be written
  ends the run with status 1 (it used to exit 0), and an absolute path is used as given (PTM-896).
  The column names carry the site names from "lat lon name" files (PTM-895); scripts that matched
  the old `_Total` headers need updating.
- **Lateral conduction** refuses unknown schemes and kilometer meshes at startup, and the
  ice-stability, depth-frame and midpoint options each refuse the solver paths they do not support
  (entries below).

### Additions and corrections

- **`ptm observe`: a simulated body seen by an observer.** For a finished run and a list of times,
  `ptm observe` (Python: `ptm.observe`) computes the geometry from SPICE (any observer by name, Earth
  by default, corrected for light time and stellar aberration) or from an explicit sub-observer
  point, interpolates the temperatures in time to the emission epoch, flags a satellite hidden by its
  planet, and integrates over the visible faces. It reports the flux density and the disk brightness
  temperature (Planck and Rayleigh-Jeans) at one frequency or wavelength (`--freq-ghz`,
  `--wavelength-um`, `--emissivity`). Convex closed meshes only; others are refused.
  - Thermal-infrared bands (`--band-um LO HI` or `--response FILE`): band radiance, band brightness
    temperature and disk flux, with the sunlight the surface reflects in the band (`--no-reflected`
    leaves it out); `--faces-csv` writes every visible face.
  - Temperatures at depth (`--depth-m Z [Z ...]`, `--list-depths`, `--depths-npz FILE`): the
    projected-area mean temperature of the visible disk at each depth, from a run that stored depth
    frames. Depths between stored levels are interpolated linearly; depths below the deepest level
    are refused.
  - Subsurface emission at millimeter wavelengths (`--skin-depth-m`, `--refractive-index`,
    `--porosity`, `--reference-temperature-k`) is **experimental**: it has not been validated against
    observations.
  - Last-digit differences can appear between repeated `--band-um ... --csv` runs.
  - Tests: `src/python/tests/test_observe*.py` (in CI). Guide: `docs/observing.md`.
- **`output.map_depths_per_step`** (new engine key, default `false`): with `output.map_depths_m`, writes
  the temperature at each listed depth at every output step as frames beside `temperature/`, read by
  `ptm.Results.field()`. Refused with the GPU thermal solver and `thermal.batch_checkpoint`, and,
  like all depth maps, in radiation-coupled runs. Default output is byte-identical.
- **DEM heights, one rule for all tools** (`scripts/dem_elevation.py`, `src/cpp/tools/dem_elevation.h`):
  height = stored value x scale + offset, with the scale and offset from the command line, else from
  the file (PDS `SCALING_FACTOR`/`OFFSET`/`UNIT`, including LOLA JPEG 2000 `_jp2.lbl` labels that
  GDAL does not apply, or the GDAL band scale and offset), else 1 and 0 for a floating-point raster.
  An offset above 100 km is a reference radius and is taken relative to the body radius. NoData,
  NaN and float fill pixels are holes. New options `--elev-scale` and `--elev-offset` on
  `dtm_to_ply_delaunay`, and an optional seventh argument (offset) for `dem_mesh_generator`; each tool
  logs the scale and offset it used and where they came from. The distributed LOLA products and the
  tutorial meshes are unchanged byte for byte. Tests: `test_dem_elevation` (24 cases) and
  `test_dem_elevation_rule.py`.
- **DAMIT:** the rotational phase is read from `spin.txt` and mapped onto the engine's frame by
  `damit/rotation.py` (PTM-914); the GUI Asteroid card writes it too. A DAMIT server error now
  reports that the site could not be reached instead of "no model" (PTM-913).
- `examples/python/fetch_asteroid.py` works with SpiceyPy 6 (PTM-940).
- Build: yaml-cpp links under CMake 4.5 (PTM-935). `ptm_tools` and `camera_sim` stop at configure time
  when they cannot link yaml-cpp, instead of warning.
- `examples/python/fit_thermal_inertia.py` scales the column depth with thermal inertia so every point
  reaches 2 m (PTM-901). New examples: an eclipse of Europa at one-minute steps
  (`examples/quickstart_europa_eclipse.yaml`, which stores temperatures at 5 mm, 1 cm, 2 cm and 5 cm)
  and fits of thermal inertia and emissivity to synthetic disk observations
  (`examples/python/fit_europa_disk_tb.py`, `fit_europa_thermal_infrared.py`).
- Lateral conduction, coupling-loop options and diagnostics, all opt-in: `thermal.lateral_conduction`
  and its keys (`docs/configuration.md`), `radiation.anderson_acceleration`,
  `thermal.rethermal_all_faces`, `radiation.min_coupling_iterations`. Default paths are byte-identical.
- Apple Silicon: the batch thermal solver is vectorized on arm64 (byte-identical to the previous
  arm64 build), and the CPU view-factor product is faster (on the 509k-face
  operator tested, no row sum differs from the previous arm64 build). GPU runs spend less time in
  host work between kernels (byte-identical).
- `ptm.plots` draws in the documentation figure style (`ptm.pubstyle`); the numbers plotted are
  unchanged.
- The Europa terrain dataset is published (doi:10.5281/zenodo.23876283):
  `python3 scripts/fetch_data.py --dataset europa-terrain` downloads it.
- Documentation: seven tutorials (Moon quickstart, crater radiation, outputs, the desktop
  application, lunar polar ice from a public DEM, asteroids with and without shape models, Europa in
  the thermal infrared) and seven notebooks, with figures in one style; the User Guide and reference
  pages rewritten; installation starts with obtaining the code; equations that GitHub showed as text
  render as math (`tools/check_markdown_math.py`). Tutorial 4 refers to eight screenshots of the
  desktop application that are not yet in the repository.
- CI and checks: the site-identifier check reads notebooks as notebooks (it no longer fails on image
  data) and scans commit messages; `test_packaging.py` checks that `CITATION.cff`, the engine version
  and the desktop application name one release.

### Development log

- **Bottom boundary uses the bottom link's conductivity, k_{N-2} (PTM-853). Default output changes at
  the mK level.** The geothermal-flux boundary set T_{N-1} = T_{N-2} + Qb dz/k with k at the deeper
  node, so the bottom link conducted Qb k_{N-2}/k_{N-1} instead of Qb (about 1e-3 low on the Moon grid).
  Changed on all three paths (`botTemp`, `applyBottomBCBatch`, the GPU persistent kernel). Measured
  default-output change, warmer wherever it moves: Moon G3 4e-5 K; Europa G5 2 mK (ice on 72 faces, <= 1.7e-3 cm);
  Moon W6h production 4 mK; W6h radiation off 4.3 mK at the surface and 4.9 mK at 7 cm, with no ice node
  changes and no 54 K / 110 K class flips. Generic bodies with Qb = 0 are unchanged. On the GPU, sunlit
  and seasonally lit faces move as on the CPU (W6h: median ratio 1.035, worst difference 1.4 mK). Dark-floor
  columns (below ~30 K) do not move: their drift is below one float32 ulp per substep, so float32
  freezes it (PTM-858). The GPU's dark floor was already where the CPU's lands after the fix.
  - **Old thermal states read Qb about 1e-3 low.** A state written before this change carries the
    old bottom gradient, so Qb inferred from it (`eqQbFromState`, `ptm_state_info`) reads
    Qb k_{N-2}/k_{N-1}.
  - **Do not resume a chunked campaign across this change.** Its earlier chunks and the warm-start
    checkpoints were integrated with the old boundary. Rerun the campaign from the start on one
    engine version.
- **Opt-in implicit-midpoint column step, CPU and GPU** (`thermal.column_step: midpoint`; PTM-846, PTM-855).
  The default stays `legacy`, which is byte-identical. The step couples the massless surface into the implicit
  half of the top Crank-Nicolson row, and re-linearizes the surface, k and cp at the step midpoint.
  `thermal.column_step_passes: 2` is the scheme (second order in dt). 0 and 1 run as labeled
  diagnostics; 3 or more are refused, because they are worse at flash faces. Substeps per output interval:
  n_sub = max(8, ceil(dt_out / (P/1024))), with P the solar day, so a substep never exceeds P/1024 on the
  CPU (the `PTM_CN_SUBSTEP_DIV` diagnostic is refused beyond P/384); for the GPU's cap, see below.
  The frame surface and the ice accumulator's surface node are re-solved at the frame epoch with a
  self-consistent k0.
  - **Accuracy.** Moon n4990, radiation off, against a P/49152 reference:
    - 5.9 h cadence: max 0.27 K, p99 0.22 K (legacy: 3.0 K / 2.2 K).
    - 1 h cadence: max 0.24 K (legacy: 7.2 K on the CPU, 1.37 K on the GPU). The legacy GPU is closer
      because its substep is limited by the top cell's Fourier number (~16 substeps per hour here), while
      the legacy CPU takes a fixed P/768 (2 substeps per hour).
  - **Cost.** CPU thermal time x2.5 at 5.9 h and x3.0 at 1 h. GPU kernel time per face-step, against the
    legacy GPU: x1.34 in a 1 h output window, x0.28 at 5.9 h (the cadence of the default equilibration
    prefix). A whole run's ratio depends on its prefix:window split; for example, an 8-orbit prefix at
    5.9 h plus a 29.5 d window at 1 h comes out at x0.47 in thermal wall time. The GPU runs it as a
    separate OpenCL program (`-DPTM_COLUMN_MIDPOINT`), so the legacy kernel is unchanged. The GPU and the CPU agree to 0.011 K at the same substep count.
  - **Watchdog cap on the GPU.** One output step may take at most 200 substeps on the GPU. The rule's
    count reaches that cap at dt_out = 0.195 P. Between 0.195 P and 0.26 P the run continues with 200
    substeps and a warning; beyond 0.26 P, where the capped substep would exceed P/768 (above the 0.5 K
    error bar), it is refused before any illumination or GPU work. For the Moon that is 5.8 d and
    7.7 d. **Europa at a 1-day cadence is refused** (P/710); the longest accepted Europa cadence is ~22 h.
  - **Refused (fatal), with the reason printed:** radiation-coupled runs, lateral conduction and
    time-outer runs, the CPU scalar path, and `PTM_CN_SUBSTEP_DIV` with the GPU.
  - **Warm starts and checkpoints warn.** A midpoint run with `initial_state_file` or `final_state_file`
    prints a warning: chunked and warm-start equivalence is not yet validated on this step.
  - **Validation scope.** Moon n4990 only, with radiation off. Europa, generic bodies, Martinez conductivity
    and chunked runs on the midpoint step are not yet validated.
- **GPU substep watchdog cap is now reported when it binds** (PTM-857). The legacy GPU's Fo-limited
  substep count is floored at max(1 s, dt_out/200). At a 1-day output cadence that floor binds on about
  95% of the faces of a Moon crater mesh; at 5.9 h and 1 h it never binds. The first binding prints a
  warning with its face count, and one summary line at the end of the run gives the totals. Outputs are unchanged.
- **Opt-in energy ledger, off by default** (`PTM_ENERGY_LEDGER=<csv>`; PTM-846). It writes a per-face,
  per-diurnal-cycle budget in double precision: absorbed, emitted, geothermal, T_geo-floor enthalpy,
  top and bottom conducted flux, and the column enthalpy change. Its residuals are normalized to
  max(absorbed, emitted). Products are byte-identical with it on or off. It is implemented on the CPU
  SIMD batch-outer driver only; on the GPU, the time-outer/lateral driver and the scalar path it is
  fatal rather than silently absent.

- **Flux cubes: the body sphere now applies to cube rays on open patches** (PTM-823). The
  flux-cube pass traced its Sun and primary-disk rays through Embree alone, so on an open patch a
  cube ray aimed below the limb that missed the terrain counted as clear sky. Each cube ray now
  first takes the direct Sun's R_occ test, under the same open-mesh gate. Each pass also logs, per
  site, the mesh horizon against the sphere's cap edge, plus the number of cube rays the sphere
  blocked, to the log and to `provenance.txt`. The `.fcb` layout is unchanged. Wherever the mesh
  horizon stays above the cap, the products are identical: on the crater80N test case, all three
  heights match the previous engine outside the engine identity, and every surface output stays
  byte-identical.
- **Chord direct solar about 2x faster, byte-identical** (`solar_disk_scheme: chord`, CPU batch path).
  Every chord ray of a face starts at its centroid on the default rise-epsilon path, so the screen
  and the edge check now go to Embree as 16-ray packets (`rtcOccluded16`, each lane the one-ray
  query's float ray and filter inputs). The edge check traces its points predicted visible and
  predicted blocked as separate packets and still answers with the first wrong-side point in its own
  order. The screen stops after the first packet that has seen both a clear and a blocked probe. The
  per-face class counters are per thread instead of shared atomics (a fully culled 1.8 M-face frame:
  ~46 ms in the timing-kit log, 2.5 ms measured now). The column bisection and the fallback samples stay one ray at a time.
  AGT polar timing-kit window, illumination phase: 1,445 -> 959 s (direct solar ~1,010 s inferred -> 524 s measured).
  Byte-identical to the previous chord build on 21 gates (chord on: G3 x5 env/LD variants, G4, G5,
  AGT 72 h x2, Haworth30; legacy: G3/G3lat/G4/G5, production and KEPS env, AGT 72 h, W6h,
  Haworth30), on the restated-G2 Moon3D set and on two AGT days. `provenance.txt` keeps the
  rule's ray count. Diagnostics: `PTM_SOLAR_CHORD_PACKETS=0|4|8|16`, `PTM_SOLAR_CHORD_PROFILE=1|2`,
  `PTM_SOLAR_CHORD_DUMP=<dir>` (each announced). The library is built with `-ffast-math`: a chunked
  fallback was tried and flipped one grazing sample in 1.3e8 face-frames, so it was reverted (PTM-848).
- **Opt-in, results-changing chord settings, all off by default:**
  `illumination.solar_disk_chord_check_adaptive_n` (fails the restated G2: max dF 42-45 W/m2),
  `solar_disk_chord_fallback_n` (512 passes G2 but saves ~1%), `solar_disk_chord_temporal`
  (-5% direct solar at the AGT site; G2 cannot exercise it, PTM-849). Each prints a NOTICE,
  lands in `provenance.txt`, and is fatal with a scheme other than `chord`.

- **`radiation.gpu_batch_size` defaults to `auto`, sized from free host RAM** (multi-GPU
  radiosity pool). At each sweep the batch is the largest that 0.25 x (available RAM - reserve)
  affords at 72 bytes per face per timestep, capped at the sweep (split in two when each half
  is >= 150 timesteps), evened over the sweep and rounded to the device count when that keeps
  the batch count (otherwise the device taking the remainder steps rotates per batch; next entry), and floored at 4 x devices.
  On the 1.8 M-face polar site it was 48 timesteps under the old fixed 4 GiB budget; the measured knee
  is ~150-192 (radiosity sweep -27..-29% vs batch 49). The batch and its inputs are logged and
  written to `provenance.txt` (`rad_pool_batch=`). Results are byte-identical at any batch size.
  The per-timestep host cost was under-counted as 48 B/face (measured ~63; PTM-833). An explicit
  value below the floor is now raised **with a warning** (PTM-829; it was silent). `auto` is
  accepted in YAML and by `--rad-gpu-batch-size`. Cooling: larger batches mean longer GPU work
  between rests; the pause remains (see `docs/dev/gpu-wedge-guardrails.md`, G7).
- Multi-GPU radiosity sweep: less host work between batches, and the pool's inter-batch
  pause is now visible. The coupling sweep gathers each batch face-major into buffers
  it reuses, moves the per-timestep source albedo into the solver instead of copying it,
  and the solver and manager hand their per-band buffers on by move instead of
  zero-filling and copying them. A batch the host budget caps is evened out to whole
  steps per device when that keeps the batch count (a 312-step sweep: 49 -> 48 on 4
  devices; the device holding the 49th step finished last in every batch), and otherwise
  the device that takes a batch's remainder steps rotates from batch to batch.
  `PTM_LOG_GPU_DISPATCH=1` now prints the radiosity pool's per-device work and pause and
  the sweep's per-batch host phases. On a 1.8 M-face core+ring site
  with `radiation.gpu_inter_batch_pause_ms: 3000`, host time between batches fell from
  ~2.4 s to ~1.1 s and the sweep from 141.0 s to 132.4 s (-6.1%): the sweep is bound by
  that pause, which each device sleeps out after every batch, so most of the host time
  saved is now spent in the pause (12 s -> 158 s slept). Outputs are byte-identical.
- **New, opt-in: solar limb darkening** (`illumination.solar_limb_darkening: none | neckel_labs`,
  default `none`). This is a bolometric law built from Neckel & Labs (1994) Table I, weighted by the
  AM0 disk-center spectral intensity, with F/I = 0.829. Fluxes are normalized by the disk-mean
  intensity, so a fully visible disk still delivers `S cos i`; partly visible disks and slivers
  change. It applies to `solar_disk_scheme` chord and reference, and is fatal with
  legacy. See `docs/solar-disk-scheme.md`.

- **New, opt-in: probe-then-chord solar disk** (`illumination.solar_disk_scheme: legacy | chord |
  reference`, default `legacy`, byte-identical). The legacy rule returns the full disk
  whenever the disk center is visible, drops thin slivers with its 9 samples, and tests the body sphere
  on the center ray only. `chord` screens the disk with 25 probes, bisects the edge in three
  columns (10 halvings), integrates it exactly, checks the fit with 128 rays, falls back to 1024
  samples, and tests the body sphere per ray. CPU batch path; GPU runs fall back to the CPU tracer for direct solar, with a warning;
  eclipse frames keep the legacy heavy path. `provenance.txt` records the scheme and its face-frame
  classes. See `docs/solar-disk-scheme.md`.

- Direct solar on the CPU, rise-epsilon path (`PTM_ILLUM_RISE_EPS=1`, the production illumination
  bundle): each shadow ray is now ONE Embree any-hit query with an argument filter that rejects the
  source triangle and hits rising less than h_eps, instead of a closest-hit march of 1.7-4.6
  `rtcIntersect1` calls. That is the GPU kernel's semantics. Finite-disk samples at or below the face
  plane, which add exactly 0, are no longer traced, and the per-face center ray no longer allocates
  heap vectors or opens a nested OpenMP region. Outputs are byte-identical: G3, G3 lateral, G4 and G5 in
  the default and production environments, G3 with keps 0.2 and with TRUE_NORMALS off, an AGT polar
  72-h window in three environments, W6h and the Haworth R1 30-frame run. Illumination wall time on the
  AGT 72-h window: 148 s -> 94 s. `PTM_ILLUM_RISE_FILTER_AUDIT=1` re-runs the march next to every
  filtered ray and prints the number of disagreements. RISE_EPS2 keeps the march (its OR layer needs
  every hit).

- The GPU thermal dispatch budget is now `gpu.dispatch_target_s` (default 1.5 s,
  was a fixed 2.0 s; env `PTM_GPU_DISPATCH_TARGET_S`; printed at startup and
  written to `provenance.txt`), and the adaptive self-chunking aims at 0.9 of it,
  so the budget is a ceiling: on a 509,337-face Moon3D run with 25 equilibration
  orbits the longest sub-dispatch went from 2,052 ms to 1,367 ms. Dispatch
  boundaries only; outputs are byte-identical.
- Measured GPU settings for the AMD W6800X workstation are in
  `docs/dev/gpu-wedge-guardrails.md` (G7): `thermal.gpu_batch_size: 10240` for
  single-GPU thermal runs (2.8-3.7x faster than 1280, identical results);
  `thermal.gpu_inter_batch_pause_ms` acts only on the multi-GPU pool and the
  radiation re-thermal. GUI tooltips now say what these settings do.
- **Earthshine and planetshine no longer reach faces through the body** (PTM-819;
  `illumination.primary_disk_body_cull`, new, default `true`). On an open patch the primary-disk
  probe and sample rays had no body-sphere test, which the direct Sun has: a face tilted toward a
  primary that had set below the limb received its IR and reflected light. Every primary-disk ray
  now takes the direct Sun's forward ray–sphere test on R_occ, under the same closed/open topology
  gate. Only faces whose disk reaches the body cap are re-evaluated, so every other face is
  byte-identical to before. On the Moon3D 85°S crater over one lunation (40 frames), the fix
  zeroed every face epoch whose Earth disk was wholly behind the body (19% of Earth-lit face
  epochs). It reduced every face epoch whose disk straddled the limb (12%), and it left every other
  face epoch bit-identical. That is checked against an independent float64 test. The removed
  leak is Earth IR plus reflected Earthlight: up to 0.072 W/m² of IR and 0.081 W/m² of reflected
  light per face (incident). Over the lunation (360 steps, radiation off), the 54 K and 110 K
  cold-trap areas did not change. T_max fell by more than 1 K on 2.3 cm², and by up to 5.9 K on 13
  cold faces tilted toward Earth, where the absorbed leak removed was 0.075–0.139 W/m². On the
  Haworth crater over a full year of daily frames, 1.93% of Earth-lit face epochs had the disk
  behind the body and 2.88% straddling. The largest absorbed Earthshine on a face epoch whose disk
  reaches the body (an upper bound on the leak) was 2.86e-2 W/m², outside the ±15 km Diviner
  comparison window; inside it, on the cold-trap faces (T_max < 110 K), at most 4.7e-4 W/m².
  On the Europa Pwyll regional patch (placed on the equator 88° from the sub-Jovian point, where
  Jupiter sits on the horizon), Jupiter's disk straddled the body cap on
  96.6% of the Jupiter-lit face epochs, yet the fix changed 621 of 28,300 faces. The patch-mean
  Jupiter IR plus reflected light fell by 0.03%, by at most 6.4e-4 W/m² absorbed on any face epoch,
  and T_min, T_avg and T_max moved by at most 0.0015 K. Direct solar stayed byte-identical. There
  the re-evaluation pass doubles the primary-disk rays: about 3% more wall clock for the full run,
  44% for an illumination-only run. Unaffected, byte-identical: closed meshes and bodies without
  a primary. Also unaffected: open patches whose primary never sets below the limb. `false`
  reproduces earlier runs and prints a warning. `provenance.txt` records `primary_disk_body_cull` and
  the number of rays it blocked.

- CI: the macOS legs (`python-layer` and `build-and-test` on `macos-latest`) are
  temporarily non-blocking (2026-11-04). GitHub-hosted macOS arm64 runners are
  capacity-constrained and jobs were failing without ever getting a runner. The macOS legs
  still run when a runner is available, but a failed, canceled or unacquired macOS job no
  longer fails the workflow; every run that plans one prints a warning saying so. Linux
  jobs stay blocking. To be reverted once capacity recovers.
- **New, opt-in: seasonal (two-timescale) spin-up seed** (`thermal.seed_seasonal: on | auto`,
  default `off`; `--seed-seasonal`, `PTM_SEED_SEASONAL`). A window-periodic spin-up misses the
  annual thermal wave that the deep column carries at polar sites. The run illuminates 12
  phases of one diurnal cycle each over the seasonal period, solves each face's periodic
  seasonal storage state on its own column, and moves the seed to it; coupled runs add a
  per-phase indirect estimate from the radiosity operator. Measured against continuous
  real-ephemeris references: dark-season polar windows from -2..-7 K (lit) and -16..-25 K
  (seasonally shadowed) T_min error to within ~0.5 K and ~1 K; a bright-season lunar crater
  window from +1.4 K to -0.7 K (lit T_min) and +0.64 K to -0.13 K (cold-trap T_max).
  The default is unchanged (byte-identical) pending review.
- **GPU coupling re-thermals now follow the CPU's method, and chunk 0's equilibration carries a
  time-varying indirect flux** (PTM-812; `thermal.gpu_rethermal`, new, default `seed_series`;
  `thermal.eq_indirect_subcycle` gains `phase`, the new default). The GPU re-thermal resumed
  iteration 0's post-equilibration column; the CPU re-seeds and re-equilibrates on each pass's
  indirect flux. Under `seed_series` the GPU does the same, and its whole-mesh solve keeps the
  equilibration span's temperatures so the coupling sweep solves that span too. On a sub-cycle
  window the equilibration used to carry a constant mean indirect flux, which by Jensen's
  inequality biases the column warm; `phase` folds the sweep's own indirect over the last whole
  equilibration cycle onto the equilibration steps by phase. `resume` and `legacy` reproduce the
  earlier outputs. On a 968-face crater, `--chunks 2` minus `--chunks 1` T_min is now -0.002 K on both
  paths with the same seed path in both arms (was +2.02 K GPU, +0.05 K CPU); on a 4990-face crater the
  GPU agrees with a converged CPU run to 0.05 K (T_min), 0.08 K (T_avg) and 0.09 K (T_max). Cost: each
  GPU coupling re-thermal now carries an equilibration phase, and the coupling sweep covers the
  equilibration span; that run went from 52 s to 171 s, and a 1.8M-face production window took 46 minutes
  against 28 for the earlier build (not a matched A/B). That production window ran with `seed_window` and
  `eq_indirect_subcycle` pinned to `legacy` and only 2 equilibration cycles (the engine warns that its p95
  requirement is 40), on a full-cycle window, so it never exercised the new `phase` default. A warm-started
  chunk restores its checkpoint under either mode, with a one-line note. `provenance.txt` records
  `gpu_rethermal`. Also `PTM_GPU_RETHERMAL`.
- **GPU thermal kernel interpolates the surface flux within each output interval** (PTM-808;
  `thermal.gpu_flux_forcing`, new; default `interpolate`). The persistent GPU kernel held each
  interval's starting flux for every substep, while the CPU solvers interpolate linearly at the
  substep midpoints. On a 4990-face crater at 6 h cadence that put GPU T_max 1.27 K low on
  average and up to 21.9 K low against the CPU. The kernel now interpolates the same way; the
  output frame is still the surface solved with the frame's own flux against the interior at that
  epoch. Against a CPU run with the same re-thermal start mode and converged substeps, GPU T_max
  now agrees to 0.14 K max (0.004 K mean) on that mesh. At production substeps the CPU itself
  sits up to 1.6 K off its own converged T_max there (PTM-810). `hold` reproduces earlier GPU
  outputs byte-for-byte, with a warning. CPU outputs are unchanged. Also `PTM_GPU_FLUX_FORCING`;
  `provenance.txt` records `gpu_flux_forcing`.
- **Chunked runs: chunk 0's equilibration indirect flux is a whole-cycle mean** (`thermal.eq_indirect_subcycle`,
  new; default `whole_cycle`). When the output window is shorter than one cycle, the internal eq-indirect pass used to
  install the output-window mean, a phase-biased sub-cycle mean (3.6 vs 2.3 W/m^2 on a 968-face crater). It now
  installs a whole-cycle estimate built from the equilibration span's illumination tables and the radiosity operator,
  identical on the CPU and GPU thermal paths. On that mesh, `--chunks 2` minus `--chunks 1` T_min went from +2.45 K to
  +1.58 K on the GPU thermal path (-0.44 K to -0.49 K on the CPU). With the seed path forced the same in both arms it went from
  +2.86 K to +2.02 K (GPU) and +0.10 K to +0.05 K (CPU). The remaining GPU split matches a CPU run with
  `PTM_CPU_RETHERMAL=resume` to 0.02 K, so it is the re-thermal start mode (PTM-808), not the indirect flux. Runs whose
  output window covers a cycle are byte-identical. `legacy` reproduces earlier outputs byte-for-byte. `provenance.txt`
  records `eq_indirect_subcycle` and `eq_indirect_subcycle_effect`.
- **Chunked runs: chunk 0 is no longer seeded warm** (`thermal.seed_window`, new; default
  `auto`). The trigger is any run whose output window is shorter than one cycle (chunk 0
  of a chunked run, and also eclipse or flyby windows). In its eq-indirect re-solve the output window is shorter than one cycle,
  the series seed was inert, and the run fell back to the warm anchor with the plain profile.
  Under `auto` that one case now seeds from the equilibration forcing (the forcing the eq
  steps integrate, with the lumped anchor and Kirchhoff profile). Every other run is
  byte-identical to before. On a coupled lunar test mesh, `--chunks 2` minus `--chunks 1`
  T_min went from +5.03 K to -0.44 K mean, and on a 140k-face crater from +4.54 K to +1.69 K;
  the residual is the single-shot run's legacy seed against chunk 0's equilibration seed
  (PTM-802). On the GPU thermal path the 968-face split went from +4.46 K to +2.45 K; the rest
  was chunk 0's sub-cycle mean indirect flux on the equilibration forcing (PTM-806, below). `eq_span` applies the
  equilibration-forcing seed everywhere (opt-in; worse than the default on a run whose output
  window covers a year); `legacy` reproduces earlier outputs byte-for-byte. Also
  `--seed-window` and `PTM_SEED_WINDOW`. `provenance.txt` records `seed_window`,
  `seed_window_source` and `seed_window_effect`.
- New output-cadence advisor. After illumination, the engine measures the Sun's
  angular rate omega and disk theta from the run's own epochs and prints a
  `[cadence-advisor]` block: the output step against the recommended
  0.4 theta/omega (about 25 minutes on the Moon), the 5% peak-flux limit
  0.3 theta/omega, the surface thermal response time, and the largest
  temperature rise a missed flash can cause. After the run it prints an
  estimated upper bound on the fractional overstatement of the cold-trap area at
  110 K and 54 K. A shadow-ray probe decides only whether any face has an
  occluder ("not needed" when none does). Log and `provenance.txt` only;
  silence it with `illumination.cadence_advisor: false`. `ptm cadence <run_dir>`
  recomputes the post-run estimate. Guidance: `docs/thermal-model.md` §2.2,
  "Choosing the output cadence".
- GPU illumination now repeats the CPU path's shadow-ray decisions (PTM-794): ray origins
  and the near-distance cutoff match the CPU, a blocked center ray falls through to
  solar-disk sampling as on the CPU (it used to mean "dark"), the disk sampling pattern is
  the CPU's (the rotation sign was reversed), `PTM_ILLUM_RISE_EPS` is mirrored in the kernel,
  and the horizon cull runs on the GPU path. `PTM_ILLUM_RISE_EPS2` and topological
  self-skip are not mirrored, so with them set direct solar runs on the CPU path, and the run
  says so. Kernel fixes: the traversal stack no longer silently drops subtrees past 30
  entries; the absolute 1e-8 parallel cutoff (which skipped grazing hits on millimeter
  facets) is replaced by a watertight ray-triangle test (Woop, Benthin and Wald 2013, the
  algorithm Embree uses), so grazing rays no longer slip between adjacent triangles; the
  kernel is built without FP contraction and `-cl-fast-relaxed-math` is removed. Errors no longer
  fabricate results: an OpenCL failure used to return every ray occluded, and a failed or
  missing device left rays lit; the run now falls back to the CPU path for the rest of the
  run and says so. The work-group size honors the kernel's own limit. New test-only
  switches: `PTM_BVH_HOST_KERNEL`, `PTM_OPENCL_DEVICE_TYPE`, `PTM_BVH_CL_OPTIONS`
  (`docs/ENVIRONMENT.md`). CPU-path outputs are unchanged.
- GPU illumination is validated on an AMD Radeon Pro W6800X against CPU Embree,
  with the default illumination settings and with the fine-mesh recipe: no
  differences on a 50 km crater core+ring mesh; on a lunar polar core+ring mesh
  (8% of lit face-frames disagreed before the fix) 87 face-frames of 129M differ,
  net energy +0.0000%. Each is one ray flipping at a shadow edge: usually one of
  the 9 disk samples (≤ S·cosθ/9), occasionally the center ray, which moves a
  penumbra face between full Sun and disk sampling (max 174 W/m² on one
  face-frame). `illumination.use_gpu: true` (or
  `--use-gpu-illumination`) prints a NOTICE naming the validated GPU and the new
  self-check; CPU Embree stays the default. The opt-in key
  `illumination.gpu_experimental` and the flag `--gpu-illumination-experimental`,
  added earlier in this release cycle, are retired; if a config or command line
  still has them, the run warns that they are unknown.
- New `ptm gpu-selfcheck` (binary `ptm_gpu_selfcheck`, built in every GPU build):
  checks the GPU shadow-ray tracer on each OpenCL GPU against a float64
  brute-force ground truth on synthetic meshes, in seconds, and reports PASS or
  FAIL. Run it before using GPU illumination on hardware other than the
  W6800X. See `INSTALL.md`.
- The GPU BVH disk cache (`illumination.bvh_cache_file`, on by default) is now
  keyed on its content (vertices, indices, scene offset, build settings); it
  used to be accepted when the triangle COUNT matched, so a different mesh with
  the same face count reused a BVH bounding other triangles (PTM-800). Old
  `BVH1` cache files are rebuilt, and the run says why.
- GPU BVH traversal pads each slab exit distance by 1 + 2γ₃ (Ize 2013), so
  float rounding cannot cull a box a ray enters; no measured change on the
  validation meshes.
- `provenance.txt` records whether GPU illumination served the run, how many
  direct-solar passes it traced, and the first pass that fell back to the CPU
  and why.
- New developer gate `scripts/test_gpu_host_parity.py`: the GPU illumination
  path executed on the host must make the CPU path's lit/dark decisions on a
  small core+ring case (needs a GPU build; uses no GPU).
- `thermal.lateral_scheme` now defaults to `monolithic` (was `balanced`), the
  scheme validated for production by the G15 transient gate. It matters only
  with `thermal.lateral_conduction: true`; set `lateral_scheme: balanced`
  explicitly to keep the split scheme. `lateral_picard` no longer needs the
  scheme named. New checks in `test_config_shape` pin the default.
- Lateral heat conduction is documented as a user option
  (`thermal.lateral_conduction`, CPU SIMD solver only), with every lateral key
  and its default in `docs/configuration.md`. The validated scheme,
  `lateral_scheme: monolithic`, is the default (entry above).
  `docs/KNOWN_LIMITATIONS.md` and `docs/thermal-model.md` no longer say
  lateral conduction is absent.
- New lateral-conduction advisor. Before every thermal run the engine compares
  the mesh's facet sizes with the critical length D*(T) = 8k/(pi h) of the
  configured surface material (Hayne et al., in revision) and prints a
  `[lateral-advisor]` block: RECOMMENDED when facets smaller than D*(50 K)
  cover more than 1% of the surface area, BORDERLINE, or not needed. It never
  changes a setting or an output; `thermal.lateral_advisor: false` silences
  it. The same check runs without the engine as `ptm advise <config>` or
  `ptm.lateral_advisor.advise_config()`. Guidance:
  `docs/thermal-model.md` §2.1, "When to enable lateral conduction".
- A lateral-conduction run now refuses, at startup, a `lateral_scheme` other than
  `balanced` or `monolithic` and `lateral_picard > 0` without `monolithic`
  (previously a misspelled scheme silently ran the balanced split), and refuses
  a mesh in kilometers confirmed by the body radius (the lateral network reads
  vertex coordinates as meters). Valid configurations are unaffected.
- `provenance.txt` records the effective lateral settings (enabled, scheme,
  Picard passes, CG tolerance, activation multiple, zero coupling) and the
  advisor's verdict on every run.
- Europa terrain meshes and view factors are a dataset of their own:
  `python3 scripts/fetch_data.py --dataset europa-terrain` fetches the five
  Galileo SSI SOCET SET terrains (Bland 2022, figshare,
  doi:10.6084/m9.figshare.16904632; CC BY 4.0) into `data/external/sutton_DEMs/`,
  which `configs/europa_*` and the GUI's Europa terrain card read. Its Zenodo
  record id is a placeholder until the record is published; until then the
  fetcher refuses the dataset with a message.
- `fetch_data.py`: a dataset may name its own `base_url` (its own record);
  `--base-url` still overrides it. New test `src/python/tests/test_fetch_data.py`
  (file:// URLs, no network), run in CI.
- `data_manifest.json`: the `moon-topo` attribution named the Moon3D testbed scan;
  it is derived from LRO LOLA (Smith et al. 2010).

## v1.1.1 (2026-10-29): the distribution repository

The same engine as v1.1. This release starts the repository fresh as the PTM3D
distribution, with no prior history; the development repository is archived.

- Removed from the distribution, and kept in a separate research repository:
  campaign orchestration (the polar landing-site, Amundsen and Diviner-validation
  campaigns), study configurations and data, paper-figure and one-off analysis
  scripts, and the Diviner seasonal arrays (59 MB). The Europa terrain grid in
  `configs/`, the cached asteroid shapes and the viewshed tool stay.
- The offline view-factor referee moved from `scripts/ptm12_diag/` to
  `tools/vf_referee/`, and `assemble_vf_haworth.py` is now `assemble_vf.py`.
  Existing CSR sidecars that record the old assembler path still load. A new
  opt-in CMake target, `-DPTM_BUILD_VF_REFEREE=ON`, builds `build/bin/mc_ref_pp`.
- `src/cpp/viewshed/CMakeLists.txt` no longer stops configuration when
  `dark_horse_viewshed_example.cpp` is absent; it warns and skips that target.
- `scripts/run_yearlong_wedge_safe.py` requires `--expect-hole-seal-count`
  (its default was one mesh's value), and `scripts/fetch_horizons_spk.py`
  requires `--spacecraft`, `--start`, `--stop` and `--output`.
- `scripts/ptm_qa.py selftest` drops, and lists, cases whose archived inputs are
  absent, and fails if nothing ran.
- `docs/figures/v2/radiation_exchange_schematic` is re-rendered from the shipped
  synthetic 85N crater (`examples/crater85N_illumination.yaml`).
- The inclusion policy is in `CONTRIBUTING.md`.
- `scripts/test_rethermal_zero_exchange.py` pins `thermal.seed_indirect: off` in both arms. Under
  the v1.1 default (`series`) its two arms started from different spin-up states, and it failed on
  spin-up memory (6.46 mK) rather than on the re-thermal it tests; with the seed pinned it passes at
  1.53e-5 K.

## v1.1: the engine for the Moon3D paper (Hayne et al., in revision)

Results change for radiation-coupled runs; see "Behavior changes".

### Behavior changes

- Spin-up seed for coupled runs. `thermal.seed_indirect` defaults to `series`: in a
  radiation-coupled run the spin-up starts each column from its absorbed flux plus the
  time-varying indirect flux of the first radiation solution, folded over whole diurnal cycles.
  Every face of a coupled run starts closer to its converged state (measured on the shipped
  80°N crater with a 1-cycle spin-up: lit-face mean temperature within 0.36 K of a 40-cycle
  reference instead of 1.79 K). Where it cannot act (radiation off, a warm-started chunk, the
  CPU scalar solver, zero indirect flux, an output window shorter than one diurnal cycle) the run says so and uses
  the previous seed. `provenance.txt` records `seed_indirect`, where it came from, and whether it
  acted. Previous behavior: `thermal.seed_indirect: off` or `--seed-indirect off`.
- CPU coupling passes re-seed with the same series seed (`PTM_CPU_RETHERMAL=seed-series` is
  now the default). On the same crater, never-lit mean temperature moves from 1.75 K to 0.38 K
  from the 40-cycle reference. Previous behavior: `PTM_CPU_RETHERMAL=reseed`.
- Chunked CPU coupled runs write the coupled end-of-window column to the checkpoint, so a
  chunked series matches the single-shot series at the seams.
- View-factor orientation check. A precomputed matrix loaded with `PTM_HMATRIX_VF_REPLACE`
  is refused (exit 3) when it was built for the other side of the surface than the run
  illuminates (`PTM_VF_ORIENT_OVERRIDE=1` proceeds with a warning). The offline referee
  `mc_ref_pp` orients faces by the same rule and refuses a mesh it would have to reverse on more
  than 1% of faces.
- Unknown configuration keys and command-line arguments are reported as warnings instead
  of being ignored silently; `--validate-config` summarizes them ("ACCEPTED WITH WARNINGS").
- `time_steps.txt` labels column 1 correctly: ephemeris seconds past J2000 (the values
  never changed).
- Engine messages no longer carry internal tracking numbers.

### Additions

- `--seed-indirect off|series|mean`; `PTM_TIMING_JSON` (per-stage timing report); view-factor
  statistics sidecars; `assemble_vf_haworth.py --symmetrize-divisor pooled`; an out-of-core view
  factor assembler.
- Apple Silicon (arm64) builds.

### Removed from the repository

- Draft-paper documents, Europa ice-shell research code and documents, internal campaign scripts
  that pointed at private paths, and dated design and audit records.

### Examples and documentation

- Quickstart spin-up raised to 80 cycles; tutorial 2 uses the fine-mesh illumination settings;
  the Moon3D year-long example carries the paper's settings, including Q_b = 0.022 W/m².
- Documentation rewritten for this release; `KNOWN_LIMITATIONS.md` lists only open limitations.

## Fixed in earlier development (after v1.0.3)

Listed so that results from older builds can be read correctly.

- `thermal.geothermal_heat_flow` was ignored on the Moon, Europa and Mercury (all solvers): runs
  used the built-in Q_b whatever the configuration said.
- The CPU SIMD solver used a weaker surface-temperature iteration that could leave a face up to
  tens of kelvin warm at a shadow edge; it now shares the scalar solver's method.
- The CPU solver floored layer thickness at 1 mm, so on fast-rotating, low-inertia bodies its
  top cell was thicker than its own grid.
- The default spin-up seed became the per-face conductive steady profile (`spinup_seed:
  physical`); the 24-cycle clear-sky pre-conditioner of earlier CPU runs is off unless requested.
- Per-step frames are numbered with at least six digits (four before); readers sort by the parsed
  index.
- `equilibration_orbits` means integrated cycles on every solver (earlier GPU runs integrated
  twice the configured value).
- Mercury used its sidereal rotation as the solar day (a factor of three).
- An unrecognized body name silently ran with Europa's properties; it is now refused.
- A 500 K temperature cap applied on one CPU path only; it was removed on all paths.
- The lunar Bond-albedo map was registered 180° off in longitude (the distributed archive is
  corrected); Saturn and Mars primary infrared fluxes were inconsistent with their temperatures.
- The near-field view-factor occlusion test used fixed meter-scale offsets; it is now relative to
  facet size. The GPU radiosity solver now renormalizes view-factor rows above 1 in-kernel.
- Thermal-state checkpoints carry an identity record (grid, mesh, configuration, body) and refuse
  a mismatched restore.
- A `PTM_ILLUM_TRUE_NORMALS` run on a smooth icosphere undid the analytic radial normals; it is
  now declined there.
