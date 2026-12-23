// three.js (WebGL2) implementation of the renderer interface in renderer.js.
//
// The mesh is drawn without an index buffer, three vertices per facet, so the facet of a fragment
// is gl_VertexID / 3. Facet values live in a float32 texture TEXTURE_WIDTH texels wide, read with
// texelFetch, so a new step replaces the texture contents and nothing else. Colormaps are rows of
// one 256-wide RGBA8 texture, so changing the colormap or the limits changes only uniforms.
//
// The longitude-latitude map is a second mesh drawn with the same value texture and uniforms. Its
// triangles are not one per facet (a facet on the date line or at a pole has several), so each
// vertex carries its facet in an integer attribute, and fragments outside the map are discarded.
// The plan view draws the 3-D mesh itself through an orthographic camera.

import * as THREE from '../third_party/three.module.js';
import { M4 } from './camera.js';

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

const MAP_VERTEX_SHADER = `
precision highp float;
precision highp int;
in vec3 position;
in uint aFace;
uniform mat4 uViewProj;
flat out int vFace;
out vec3 vPosition;
void main() {
  vFace = int(aFace);
  vPosition = position;
  gl_Position = uViewProj * vec4(position, 1.0);
}`;

// Discards fragments outside uClipRect (x0, y0, x1, y1) when uClip is 1: the map frame.
const CLIP = `
uniform int uClip;
uniform vec4 uClipRect;
bool outsideClip(vec3 p) {
  return uClip == 1 && (p.x < uClipRect.x || p.x > uClipRect.z || p.y < uClipRect.y || p.y > uClipRect.w);
}`;

const FRAGMENT_SHADER = `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D uValues;
uniform sampler2D uColormaps;
uniform float uLo, uHi, uShade;
uniform int uRow, uWidth, uNoData, uHighlight;
uniform vec3 uEye, uNoDataColor, uNaNColor, uHighlightColor;
flat in int vFace;
in vec3 vPosition;
out vec4 outColor;
${CLIP}
void main() {
  if (outsideClip(vPosition)) discard;
  float v = texelFetch(uValues, ivec2(vFace % uWidth, vFace / uWidth), 0).r;
  // NaN tested on the bits, which fast-math compilers cannot remove as they can isnan().
  bool notANumber = (floatBitsToUint(v) & 0x7fffffffu) > 0x7f800000u;
  if (vFace == uHighlight) { outColor = vec4(uHighlightColor, 1.0); return; }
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

// Facet index + 1 in the four bytes of an RGBA8 pixel; 0 is no facet.
const PICK_SHADER = `
precision highp float;
precision highp int;
flat in int vFace;
in vec3 vPosition;
out vec4 outColor;
${CLIP}
void main() {
  if (outsideClip(vPosition)) discard;
  uint id = uint(vFace + 1);
  outColor = vec4(float(id & 255u), float((id >> 8) & 255u), float((id >> 16) & 255u), float(id >> 24)) / 255.0;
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
    this.pickScene = new THREE.Scene();
    this.pickTarget = new THREE.WebGLRenderTarget(1, 1, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, depthBuffer: true });
    this.pickPixel = new Uint8Array(4);
    this.mapScene = new THREE.Scene();
    this.mapPickScene = new THREE.Scene();
    this.mode = '3d';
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
      uHighlight: { value: -1 },
      uHighlightColor: { value: new THREE.Color(0, 1, 1) },
      uClip: { value: 0 }, uClipRect: { value: new THREE.Vector4() },
    };
    this.material = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER, uniforms: this.uniforms, side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(geometry, this.material);
    this.mesh.frustumCulled = false;
    this.geometry = geometry;
    this.scene.add(this.mesh);

    this.pickUniforms = { uViewProj: { value: new THREE.Matrix4() }, uClip: { value: 0 },
      uClipRect: { value: new THREE.Vector4() } };
    this.pickMaterial = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERTEX_SHADER,
      fragmentShader: PICK_SHADER, uniforms: this.pickUniforms, side: THREE.DoubleSide });
    this.pickMesh = new THREE.Mesh(geometry, this.pickMaterial);
    this.pickMesh.frustumCulled = false;
    this.pickScene.add(this.pickMesh);
  }

  // Longitude-latitude map: corners Float32Array (9 per triangle: x, y, depth for each corner),
  // faceOf Uint32Array (1 per triangle), clip [x0, y0, x1, y1] of the map frame. The map shares
  // the value texture and the uniforms of the 3-D mesh, except that it is never shaded.
  setMapMesh(corners, faceOf, clip) {
    this._disposeMap();
    const nTri = faceOf.length;
    if (corners.length !== 9 * nTri) throw new Error(`map has ${corners.length} coordinates for ${nTri} triangles`);
    const perVertex = new Uint32Array(3 * nTri);
    for (let t = 0; t < nTri; t++) perVertex[3 * t] = perVertex[3 * t + 1] = perVertex[3 * t + 2] = faceOf[t];
    const geometry = new THREE.BufferGeometry();
    const position = new THREE.BufferAttribute(corners, 3);
    const face = new THREE.BufferAttribute(perVertex, 1);
    position.onUpload(function () { this.array = null; });
    face.onUpload(function () { this.array = null; });
    geometry.setAttribute('position', position);
    geometry.setAttribute('aFace', face);
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);
    const rect = new THREE.Vector4(clip[0], clip[1], clip[2], clip[3]);
    this.mapUniforms = { ...this.uniforms, uShade: { value: 0 }, uClip: { value: 1 }, uClipRect: { value: rect } };
    this.mapMaterial = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: MAP_VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER, uniforms: this.mapUniforms, side: THREE.DoubleSide });
    this.mapPickUniforms = { uViewProj: { value: new THREE.Matrix4() }, uClip: { value: 1 }, uClipRect: { value: rect } };
    this.mapPickMaterial = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: MAP_VERTEX_SHADER,
      fragmentShader: PICK_SHADER, uniforms: this.mapPickUniforms, side: THREE.DoubleSide });
    this.mapGeometry = geometry;
    this.mapMesh = new THREE.Mesh(geometry, this.mapMaterial);
    this.mapPickMesh = new THREE.Mesh(geometry, this.mapPickMaterial);
    this.mapMesh.frustumCulled = this.mapPickMesh.frustumCulled = false;
    this.mapScene.add(this.mapMesh);
    this.mapPickScene.add(this.mapPickMesh);
  }

  hasMapMesh() { return !!this.mapMesh; }

  // '3d' and 'plan' draw the 3-D mesh, 'map' the longitude-latitude mesh.
  setMode(mode) {
    if (mode === 'map' && !this.mapMesh) throw new Error('no map mesh');
    this.mode = mode;
  }

  _scenes() {
    return this.mode === 'map'
      ? { scene: this.mapScene, pick: this.mapPickScene, pickUniforms: this.mapPickUniforms, uniforms: this.mapUniforms }
      : { scene: this.scene, pick: this.pickScene, pickUniforms: this.pickUniforms, uniforms: this.uniforms };
  }

  // Renders facet IDs into a 1 x 1 target that sees only the pixel under (x, y), and reads it back.
  pick(camera, x, y) {
    if (!this.pickMesh || (this.mode === 'map' && !this.mapPickMesh)) return -1;
    const m = camera.matrices(this.cssWidth / this.cssHeight);
    const region = M4.pickRegion(x, y, this.cssWidth, this.cssHeight);
    const s = this._scenes();
    s.pickUniforms.uViewProj.value.fromArray(M4.multiply(region, m.viewProj));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setRenderTarget(this.pickTarget);
    this.renderer.render(s.pick, this.camera);
    this.renderer.readRenderTargetPixels(this.pickTarget, 0, 0, 1, 1, this.pickPixel);
    this.renderer.setRenderTarget(null);
    const b = this.pickPixel;
    return (b[0] + (b[1] << 8) + (b[2] << 16) + b[3] * 16777216) - 1;
  }

  setHighlight(face) { if (this.uniforms) this.uniforms.uHighlight.value = face; }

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
    // uViewProj and uEye are shared with the map's uniforms.
    this.uniforms.uViewProj.value.fromArray(m.viewProj);
    this.uniforms.uEye.value.set(m.eye[0], m.eye[1], m.eye[2]);
    this.renderer.setClearColor(this.background, 1);
    this.renderer.render(this._scenes().scene, this.camera);
  }

  resize(cssWidth, cssHeight, dpr) {
    this.cssWidth = cssWidth;
    this.cssHeight = cssHeight;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(cssWidth, cssHeight, false);
  }

  _disposeMesh() {
    if (this.mesh) this.scene.remove(this.mesh);
    if (this.pickMesh) this.pickScene.remove(this.pickMesh);
    if (this.pickMaterial) this.pickMaterial.dispose();
    this.pickMesh = this.pickMaterial = null;
    if (this.geometry) this.geometry.dispose();
    if (this.valueTexture) this.valueTexture.dispose();
    if (this.material) this.material.dispose();
    this.mesh = this.geometry = this.valueTexture = this.material = null;
  }

  _disposeMap() {
    if (this.mapMesh) this.mapScene.remove(this.mapMesh);
    if (this.mapPickMesh) this.mapPickScene.remove(this.mapPickMesh);
    for (const o of [this.mapGeometry, this.mapMaterial, this.mapPickMaterial]) if (o) o.dispose();
    this.mapMesh = this.mapPickMesh = this.mapGeometry = this.mapMaterial = this.mapPickMaterial = null;
  }

  dispose() {
    this._disposeMap();
    this._disposeMesh();
    if (this.colormapTexture) this.colormapTexture.dispose();
    if (this.pickTarget) this.pickTarget.dispose();
    if (this.renderer) {
      this.renderer.dispose();
      this.renderer.forceContextLoss();
    }
  }
}
