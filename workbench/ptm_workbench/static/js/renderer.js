// The renderer interface. The viewer calls a renderer only through these methods, so another
// implementation (WebGPU) can replace the three.js one without touching the rest of the page.
//
//   await init(canvas, { cssWidth, cssHeight, dpr, colormaps })
//   setMesh(vertices, faces)     Float32Array (3 per vertex), Uint32Array (3 per facet)
//   setValues(values)            Float32Array, one value per facet in facet order, padded with
//                                zeros to a multiple of TEXTURE_WIDTH. Geometry is not touched.
//   setNoData(on)                draw every facet in the no-data color (gray, unshaded)
//   setColormap(index)           row of the colormap table, no upload
//   setLimits(lo, hi)            color limits, no upload
//   setShading(on)               light the facets from the eye
//   setBackground(dark)
//   render(camera)               camera.matrices(aspect) -> { viewProj, eye }
//   pick(camera, x, y) -> int    facet under the CSS pixel (x, y) of the view, or -1
//   setHighlight(face)           draw one facet in the highlight color (cyan), -1 for none
//   setMapMesh(corners, faceOf, clip)  longitude-latitude map: Float32Array of 9 per triangle,
//                                Uint32Array facet per triangle, [x0, y0, x1, y1] frame
//   setMode(mode)                '3d' or 'plan' (the 3-D mesh) or 'map' (the map mesh); the
//                                values, limits, colormap and highlight are shared
//   resize(cssWidth, cssHeight, dpr)
//   info() -> { api, gpu }
//   dispose()
//
// Values are colored on the GPU: t = (v - lo) / (hi - lo), clamped to [0, 1], picks one of 256
// colormap entries, the nearest to t * 255. NaN facets are drawn in magenta, which no colormap
// holds, without shading. Infinite values take the end colors.

import { ThreeRenderer } from './renderer_three.js';

export const TEXTURE_WIDTH = 4096;

export function webgl2Available() {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2');
  if (!gl) return false;
  const lose = gl.getExtension('WEBGL_lose_context');
  if (lose) lose.loseContext();
  return true;
}

export function createRenderer() {
  return new ThreeRenderer(TEXTURE_WIDTH);
}
