# Vendored files

These files are served as they are. The page loads nothing from the network,
and there is no build step.

| File | Origin | Version | License | sha256 |
|---|---|---|---|---|
| three.module.js | npm package `three`, `build/three.module.js` | 0.188.0 (r188) | MIT (three.LICENSE) | 39285d39d35cc2200d6f702a4ecdd72289ee905fdc47efee823b3b254221e25d |
| three.core.js | npm package `three`, `build/three.core.js` | 0.188.0 (r188) | MIT (three.LICENSE) | d1b39908842386771ba74ea324af1e0e9778f9c3667a95fb2e4bef07038519a7 |
| three.LICENSE | npm package `three`, `LICENSE` | 0.188.0 | | 8b378ebe60e2fe500158cb0ac71cb5e8b7d92953c2abcc63a0eb90499653b5bc |
| colormaps.json | sampled from matplotlib | 3.7.5 | matplotlib license (BSD-compatible); viridis, inferno, magma, plasma and cividis are CC0 | be84c9425ebf284fa811a4a23154d9096fdf4275b927382f8dc9ee21327ce5c4 |

The npm tarball `three-0.188.0.tgz` has sha256
6a831e501974e52888e996ef7f02dd6e4d964e469717f3171249a14049d8b8d9. Each
three.js file above is byte for byte the file of that tarball.

`colormaps.json` holds 256 RGB entries per map, `round(255 * cmap(x))` for
x = linspace(0, 1, 256), for viridis, inferno, magma, plasma, cividis,
coolwarm and gray.

To update three.js, replace both files and the license from the same release,
and record the new version and hashes here.
