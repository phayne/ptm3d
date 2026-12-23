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
