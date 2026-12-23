// three.js (WebGL2) implementation of the renderer interface in renderer.js.
//
// The mesh is drawn without an index buffer, three vertices per facet, so the facet of a fragment
// is gl_VertexID / 3. Facet values live in a float32 texture TEXTURE_WIDTH texels wide, read with
// texelFetch, so a new step replaces the texture contents and nothing else. Colormaps are rows of
// one 256-wide RGBA8 texture, so changing the colormap or the limits changes only uniforms.

import * as THREE from '../third_party/three.module.js';

const VERTEX_SHADER = `
precision highp float;
precision highp int;
in vec3 position;
uniform mat4 uViewProj;
flat out int vFace;
out vec3 vPosition;
void main() {
  vFace = gl_VertexID / 3;
  vPosition = position;
  gl_Position = uViewProj * vec4(position, 1.0);
}`;

const FRAGMENT_SHADER = `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uValues;
uniform sampler2D uColormaps;
uniform float uLo, uHi, uShade;
uniform int uRow, uWidth, uNoData;
uniform vec3 uEye, uNoDataColor, uNaNColor;
flat in int vFace;
in vec3 vPosition;
out vec4 outColor;
void main() {
  float v = texelFetch(uValues, ivec2(vFace % uWidth, vFace / uWidth), 0).r;
  // NaN tested on the bits, which fast-math compilers cannot remove as they can isnan().
  bool notANumber = (floatBitsToUint(v) & 0x7fffffffu) > 0x7f800000u;
  if (uNoData == 1) { outColor = vec4(uNoDataColor, 1.0); return; }
  if (notANumber) { outColor = vec4(uNaNColor, 1.0); return; }
  float t = clamp((v - uLo) / (uHi - uLo), 0.0, 1.0);
  vec3 c = texelFetch(uColormaps, ivec2(int(t * 255.0 + 0.5), uRow), 0).rgb;
  // Flat facet normal from screen-space derivatives; headlight from the eye. A facet seen edge-on
  // has no normal, so shading is skipped entirely when it is off.
  if (uShade > 0.5) {
    vec3 n = normalize(cross(dFdx(vPosition), dFdy(vPosition)));
    float lambert = abs(dot(n, normalize(uEye - vPosition)));
    c *= 0.35 + 0.65 * lambert;
  }
  outColor = vec4(c, 1.0);
}`;

export class ThreeRenderer {
  constructor(textureWidth) {
    this.textureWidth = textureWidth;
  }

  async init(canvas, { cssWidth, cssHeight, dpr, colormaps }) {
    this.canvas = canvas;
    this.cssWidth = cssWidth;
    this.cssHeight = cssHeight;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false,
      powerPreference: 'high-performance', preserveDrawingBuffer: false });
    const gl = this.renderer.getContext();
    if (!(gl instanceof WebGL2RenderingContext)) throw new Error('three.js did not get a WebGL2 context');
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(cssWidth, cssHeight, false);
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    this.gpu = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);

    const names = colormaps.names;
    const table = new Uint8Array(256 * names.length * 4);
    names.forEach((name, row) => {
      const rgb = colormaps.rgb[name];
      for (let i = 0; i < 256; i++) {
        const o = (row * 256 + i) * 4;
        table[o] = rgb[3 * i]; table[o + 1] = rgb[3 * i + 1]; table[o + 2] = rgb[3 * i + 2]; table[o + 3] = 255;
      }
    });
    this.colormapTexture = this._dataTexture(table, 256, names.length, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.scene = new THREE.Scene();
    this.camera = new THREE.Camera();   // required by three.js; the shaders take uViewProj
    this.background = new THREE.Color(0xffffff);
  }

  _dataTexture(data, width, height, format, type) {
    const texture = new THREE.DataTexture(data, width, height, format, type);
    texture.minFilter = texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
    texture.unpackAlignment = 1;
    texture.flipY = false;
    texture.needsUpdate = true;
    return texture;
  }

  info() {
    return { api: `WebGL2, three.js r${THREE.REVISION}`, gpu: this.gpu };
  }

  setMesh(vertices, faces) {
    this._disposeMesh();
    const nFaces = faces.length / 3;
    const positions = new Float32Array(nFaces * 9);
    for (let i = 0, o = 0; i < faces.length; i++, o += 3) {
      const v = faces[i] * 3;
      positions[o] = vertices[v]; positions[o + 1] = vertices[v + 1]; positions[o + 2] = vertices[v + 2];
    }
    const geometry = new THREE.BufferGeometry();
    const attribute = new THREE.BufferAttribute(positions, 3);
    attribute.onUpload(function () { this.array = null; });   // drop the JS copy once on the GPU
    geometry.setAttribute('position', attribute);
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);

    if (nFaces < 1) throw new Error('the mesh has no facets');
    const maxRows = this.renderer.getContext().getParameter(WebGL2RenderingContext.MAX_TEXTURE_SIZE);
    this.rows = Math.ceil(nFaces / this.textureWidth);
    if (this.rows > maxRows) {
      throw new Error(`the mesh has ${nFaces.toLocaleString('en-US')} facets; this GPU holds at most ` +
        `${(maxRows * this.textureWidth).toLocaleString('en-US')} values in one texture`);
    }
    this.valueLength = this.rows * this.textureWidth;
    const values = new Float32Array(this.valueLength).fill(NaN);
    this.valueTexture = this._dataTexture(values, this.textureWidth, this.rows, THREE.RedFormat, THREE.FloatType);
    this.valueTexture.internalFormat = 'R32F';

    this.uniforms = {
      uViewProj: { value: new THREE.Matrix4() },
      uValues: { value: this.valueTexture },
      uColormaps: { value: this.colormapTexture },
      uLo: { value: 0 }, uHi: { value: 1 }, uShade: { value: 1 },
      uRow: { value: 0 }, uWidth: { value: this.textureWidth }, uNoData: { value: 0 },
      uEye: { value: new THREE.Vector3() },
      uNoDataColor: { value: new THREE.Color(0.62, 0.62, 0.62) },
      uNaNColor: { value: new THREE.Color(1, 0, 1) },
    };
    this.material = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER, uniforms: this.uniforms, side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(geometry, this.material);
    this.mesh.frustumCulled = false;
    this.geometry = geometry;
    this.scene.add(this.mesh);
  }

  setValues(values) {
    if (values.length < this.valueLength) {
      throw new Error(`frame has ${values.length} values, the texture needs ${this.valueLength}`);
    }
    this.valueTexture.image.data = values.length === this.valueLength ? values : values.subarray(0, this.valueLength);
    this.valueTexture.needsUpdate = true;
    this.uniforms.uNoData.value = 0;
  }

  setNoData(on) { if (this.uniforms) this.uniforms.uNoData.value = on ? 1 : 0; }
  setColormap(row) { this.uniforms.uRow.value = row; }
  setLimits(lo, hi) { this.uniforms.uLo.value = lo; this.uniforms.uHi.value = hi > lo ? hi : lo + Math.max(Math.abs(lo) * 1e-6, 1e-30); }
  setShading(on) { this.uniforms.uShade.value = on ? 1 : 0; }
  setBackground(dark) { this.background.set(dark ? 0x17191c : 0xffffff); }

  render(camera) {
    if (!this.mesh) return;
    const m = camera.matrices(this.cssWidth / this.cssHeight);
    this.uniforms.uViewProj.value.fromArray(m.viewProj);
    this.uniforms.uEye.value.set(m.eye[0], m.eye[1], m.eye[2]);
    this.renderer.setClearColor(this.background, 1);
    this.renderer.render(this.scene, this.camera);
  }

  resize(cssWidth, cssHeight, dpr) {
    this.cssWidth = cssWidth;
    this.cssHeight = cssHeight;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(cssWidth, cssHeight, false);
  }

  _disposeMesh() {
    if (this.mesh) this.scene.remove(this.mesh);
    if (this.geometry) this.geometry.dispose();
    if (this.valueTexture) this.valueTexture.dispose();
    if (this.material) this.material.dispose();
    this.mesh = this.geometry = this.valueTexture = this.material = null;
  }

  dispose() {
    this._disposeMesh();
    if (this.colormapTexture) this.colormapTexture.dispose();
    if (this.renderer) {
      this.renderer.dispose();
      this.renderer.forceContextLoss();
    }
  }
}
