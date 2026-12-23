// Orbit camera with +z up, and the 4 x 4 matrices it needs (column-major, WebGL clip space).

export const M4 = {
  multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
        out[c * 4 + r] = s;
      }
    }
    return out;
  },

  perspective(fovy, aspect, near, far) {
    const t = 1 / Math.tan(fovy / 2), out = new Float32Array(16);
    out[0] = t / aspect; out[5] = t; out[11] = -1;
    out[10] = (far + near) / (near - far);
    out[14] = 2 * far * near / (near - far);
    return out;
  },

  // Maps the CSS pixel (px, py) of a w x h view (origin top left) onto the whole clip space, so
  // that a 1 x 1 render target sees only that pixel.
  pickRegion(px, py, w, h) {
    const cx = 2 * (px + 0.5) / w - 1, cy = 1 - 2 * (py + 0.5) / h;
    const out = new Float32Array(16);
    out[0] = w; out[5] = h; out[10] = 1; out[15] = 1;
    out[12] = -w * cx; out[13] = -h * cy;
    return out;
  },

  // Screen position [CSS px] of a point, or null behind the eye.
  project(viewProj, p, w, h) {
    const x = viewProj[0] * p[0] + viewProj[4] * p[1] + viewProj[8] * p[2] + viewProj[12];
    const y = viewProj[1] * p[0] + viewProj[5] * p[1] + viewProj[9] * p[2] + viewProj[13];
    const ww = viewProj[3] * p[0] + viewProj[7] * p[1] + viewProj[11] * p[2] + viewProj[15];
    if (!(ww > 0)) return null;
    return [(x / ww + 1) * 0.5 * w, (1 - y / ww) * 0.5 * h];
  },

  lookAt(eye, center, up) {
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    const out = new Float32Array(16);
    out[0] = xx; out[4] = xy; out[8] = xz; out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[1] = yx; out[5] = yy; out[9] = yz; out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  },
};

// Azimuth and elevation of the eye about a target point. Elevation is kept below the pole so
// the +z up vector never lines up with the view direction.
export class OrbitCamera {
  constructor(extent) {
    this.radius = Math.max(0.5 * Math.hypot(extent[0], extent[1], extent[2]), 1e-9);
    this.reset();
  }

  reset() {
    this.fov = 35 * Math.PI / 180;
    this.target = [0, 0, 0];
    this.distance = 1.1 * this.radius / Math.sin(this.fov / 2);
    this.azimuth = -60 * Math.PI / 180;
    this.elevation = 35 * Math.PI / 180;
  }

  eye() {
    const ce = Math.cos(this.elevation);
    return [this.target[0] + this.distance * ce * Math.cos(this.azimuth),
            this.target[1] + this.distance * ce * Math.sin(this.azimuth),
            this.target[2] + this.distance * Math.sin(this.elevation)];
  }

  matrices(aspect) {
    const eye = this.eye();
    const offset = Math.hypot(...this.target);
    const near = Math.max(this.distance - offset - 1.5 * this.radius, this.distance * 1e-3);
    const far = this.distance + offset + 1.5 * this.radius;
    const view = M4.lookAt(eye, this.target, [0, 0, 1]);
    const proj = M4.perspective(this.fov, aspect, near, far);
    return { viewProj: M4.multiply(proj, view), eye };
  }

  orbit(dx, dy) {
    this.azimuth -= dx * 0.006;
    const limit = 89 * Math.PI / 180;
    this.elevation = Math.min(limit, Math.max(-limit, this.elevation + dy * 0.006));
  }

  zoom(factor) {
    this.distance = Math.min(this.radius * 50, Math.max(this.radius * 0.01, this.distance * factor));
  }

  // Moves the target in the screen plane so that the scene follows the pointer.
  pan(dx, dy, viewHeightCss) {
    const s = 2 * this.distance * Math.tan(this.fov / 2) / viewHeightCss;
    const ca = Math.cos(this.azimuth), sa = Math.sin(this.azimuth);
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation);
    const right = [-sa, ca, 0];
    const up = [-se * ca, -se * sa, ce];
    for (let i = 0; i < 3; i++) this.target[i] += s * (-dx * right[i] + dy * up[i]);
  }
}

// Orthographic camera looking down -z at the x-y plane, for the map and the plan view. One unit
// of x and one of y take the same number of pixels. Drag pans, scroll zooms; there is no orbit.
// The highest z is drawn on top (the outermost surface of a map, the highest of a plan).
export class MapCamera {
  // bounds: [x0, x1, y0, y1] of the whole view; zRange: [zmin, zmax] of the drawn points.
  constructor(bounds, zRange) {
    this.bounds = bounds;
    const pad = Math.max(1e-6, 0.01 * (zRange[1] - zRange[0]) + 1e-6 * Math.max(Math.abs(zRange[0]), Math.abs(zRange[1])));
    this.zmin = zRange[0] - pad;
    this.zmax = zRange[1] + pad;
    this.fov = 0;
    this.reset();
  }

  // Fits the bounds, with a 4 % margin, into a view of the given aspect. With `frame`
  // ({ w, h, left, bottom } in CSS px), they fit the part of the view right of `left` and above
  // `bottom`, where the axes are not.
  reset(aspect, frame) {
    const [x0, x1, y0, y1] = this.bounds;
    this.fitAspect = aspect || this.fitAspect || 1;
    const f = frame || this.frame || { w: this.fitAspect, h: 1, left: 0, bottom: 0 };
    this.frame = f;
    const uw = Math.max(1e-9, f.w - f.left), uh = Math.max(1e-9, f.h - f.bottom);
    const pixel = 1.04 * Math.max((x1 - x0) / uw, (y1 - y0) / uh);
    this.half = 0.5 * pixel * f.h;
    this.center = [0.5 * (x0 + x1) - 0.5 * f.left * pixel, 0.5 * (y0 + y1) - 0.5 * f.bottom * pixel];
    this.fullHalf = this.half;
    this.distance = this.half;   // read by the pick ring to notice a zoom
  }

  eye() {
    return [this.center[0], this.center[1], this.zmax + 1e3 * Math.max(this.fullHalf, this.zmax - this.zmin)];
  }

  // Visible world rectangle [x0, x1, y0, y1] for a view of the given aspect.
  visible(aspect) {
    const hx = this.half * aspect;
    return [this.center[0] - hx, this.center[0] + hx, this.center[1] - this.half, this.center[1] + this.half];
  }

  matrices(aspect) {
    const out = new Float32Array(16), zr = this.zmax - this.zmin;
    out[0] = 1 / (this.half * aspect); out[12] = -this.center[0] * out[0];
    out[5] = 1 / this.half; out[13] = -this.center[1] * out[5];
    // Depth: z = zmax is the near plane, z = zmin the far one.
    out[10] = -2 / zr; out[14] = 1 + 2 * this.zmin / zr;
    out[15] = 1;
    return { viewProj: out, eye: this.eye() };
  }

  // World length of one CSS pixel.
  pixelSize(viewHeightCss) { return 2 * this.half / viewHeightCss; }

  orbit(dx, dy, viewHeightCss) { this.pan(dx, dy, viewHeightCss); }

  zoom(factor) {
    this.half = Math.min(this.fullHalf * 2, Math.max(this.fullHalf * 1e-5, this.half * factor));
    this.distance = this.half;
  }

  // Zooms about the CSS pixel (px, py) of a w x h view, which keeps its world point.
  zoomAt(factor, px, py, w, h) {
    const [x0, , , y1] = this.visible(w / h), before = this.pixelSize(h);
    const wx = x0 + px * before, wy = y1 - py * before;
    this.zoom(factor);
    const after = this.pixelSize(h);
    this.center[0] = wx - (px - w / 2) * after;
    this.center[1] = wy + (py - h / 2) * after;
  }

  pan(dx, dy, viewHeightCss) {
    const s = this.pixelSize(viewHeightCss);
    this.center[0] -= dx * s;
    this.center[1] += dy * s;
  }
}
