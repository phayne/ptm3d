// Requests to the workbench server. Every API request carries the launch token in a header.
// The token arrives once in the page URL (?token=...), is kept for this tab in sessionStorage,
// and is removed from the address bar.

const TOKEN_KEY = 'ptm-workbench-token';

export function takeTokenFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const token = params.get('token');
  if (token) {
    sessionStorage.setItem(TOKEN_KEY, token);
    history.replaceState(null, '', window.location.pathname + window.location.hash);
  }
  return sessionStorage.getItem(TOKEN_KEY);
}

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(path) {
  const token = sessionStorage.getItem(TOKEN_KEY) || '';
  const response = await fetch(path, { headers: { 'X-PTM-Token': token }, cache: 'no-store' });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try { message = (await response.json()).error || message; } catch (e) { /* body was not JSON */ }
    throw new ApiError(response.status, message);
  }
  return response;
}

export async function postJson(path, body) {
  const token = sessionStorage.getItem(TOKEN_KEY) || '';
  const response = await fetch(path, { method: 'POST', cache: 'no-store', body: JSON.stringify(body),
    headers: { 'X-PTM-Token': token, 'Content-Type': 'application/json' } });
  let data = null;
  try { data = await response.json(); } catch (e) { /* body was not JSON */ }
  if (!response.ok) throw new ApiError(response.status, (data && data.error) || `HTTP ${response.status}`);
  return data;
}

export async function getJson(path) {
  return (await request(path)).json();
}

export async function getBinary(path) {
  const response = await request(path);
  return { buffer: await response.arrayBuffer(), headers: response.headers };
}

const enc = encodeURIComponent;

export const api = {
  runs: (rescan = false) => getJson(rescan ? '/api/runs?rescan=1' : '/api/runs'),
  run: id => getJson(`/api/run/${enc(id)}`),
  record: id => getJson(`/api/run/${enc(id)}/record`),
  range: (id, field) => getJson(`/api/run/${enc(id)}/range/${enc(field)}`),

  // Geometry body: 32-byte header, float32 vertices, uint32 indices (ptm_workbench.formats).
  async geometry(id) {
    const { buffer } = await getBinary(`/api/run/${enc(id)}/geometry`);
    const head = new DataView(buffer, 0, 32);
    const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
    if (magic !== 'PTMWGEO1') throw new Error(`geometry starts with "${magic}", expected PTMWGEO1`);
    const nVertices = head.getUint32(8, true), nFaces = head.getUint32(12, true);
    const flags = head.getUint32(16, true);
    const extent = [head.getFloat32(20, true), head.getFloat32(24, true), head.getFloat32(28, true)];
    const expected = 32 + 12 * nVertices + 12 * nFaces;
    if (buffer.byteLength !== expected) throw new Error(`geometry is ${buffer.byteLength} bytes, header declares ${expected}`);
    return {
      vertices: new Float32Array(buffer, 32, 3 * nVertices),
      faces: new Uint32Array(buffer, 32 + 12 * nVertices, 3 * nFaces),
      rotated: (flags & 1) === 1, extent, nFaces,
    };
  },

  map: id => getJson(`/api/run/${enc(id)}/map`),

  // Longitude-latitude map mesh (ptm_workbench.maps): magic, uint32 n_triangles, uint32 n_faces,
  // float32 corners[9 n_triangles], uint32 facet[n_triangles], float32 centers[2 n_faces].
  async mapMesh(id) {
    const { buffer, headers } = await getBinary(`/api/run/${enc(id)}/mapmesh`);
    const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 8));
    if (magic !== 'PTMWMAP1') throw new Error(`map mesh starts with "${magic}", expected PTMWMAP1`);
    const head = new DataView(buffer, 8, 8);
    const nTri = head.getUint32(0, true), nFaces = head.getUint32(4, true);
    const expected = 16 + 40 * nTri + 8 * nFaces;
    if (buffer.byteLength !== expected) throw new Error(`map mesh is ${buffer.byteLength} bytes, header declares ${expected}`);
    return {
      corners: new Float32Array(buffer, 16, 9 * nTri),
      faceOf: new Uint32Array(buffer, 16 + 36 * nTri, nTri),
      centers: new Float32Array(buffer, 16 + 40 * nTri, 2 * nFaces),
      nTri, nFaces, counts: JSON.parse(headers.get('X-PTM-Map-Counts') || '{}'),
    };
  },

  // Values of one facet at every written step: uint32 N, uint32 steps[N], float32 values[N].
  async series(id, field, face) {
    const { buffer } = await getBinary(`/api/run/${enc(id)}/series/${enc(field)}/${face}`);
    const n = new DataView(buffer).getUint32(0, true);
    if (buffer.byteLength !== 4 + 8 * n) throw new Error(`series is ${buffer.byteLength} bytes, count ${n} needs ${4 + 8 * n}`);
    return { steps: new Uint32Array(buffer, 4, n), values: new Float32Array(buffer, 4 + 4 * n, n), field, face };
  },

  profileRange: (id, face) => getJson(`/api/run/${enc(id)}/profilerange/${face}`),

  // One facet at one step in the surface and depth fields: uint32 N, uint32 written[N],
  // float32 values[N], in the order of the X-PTM-Fields header.
  async profile(id, face, step) {
    const { buffer, headers } = await getBinary(`/api/run/${enc(id)}/profile/${face}/${step}`);
    const n = new DataView(buffer).getUint32(0, true);
    if (buffer.byteLength !== 4 + 8 * n) throw new Error(`profile is ${buffer.byteLength} bytes, count ${n} needs ${4 + 8 * n}`);
    const names = (headers.get('X-PTM-Fields') || '').split(',').filter(Boolean);
    if (names.length !== n) throw new Error(`profile names ${names.length} fields for ${n} values`);
    return { names, written: new Uint32Array(buffer, 4, n), values: new Float32Array(buffer, 4 + 4 * n, n), face, step };
  },

  // Can runs A and B be compared, how do their steps pair under a rule, and at what solar geometry
  // (ptm_workbench.actions.compare_check). `pairing` is the rule's query, e.g. 'rule=elapsed&tol=0'.
  compareCheck: (a, b, pairing = '') => getJson(`/api/compare/${enc(a)}/${enc(b)}${pairing ? '?' + pairing : ''}`),

  // Sun elevation at a facet in A at step sa and in B at step sb (ptm_workbench.actions.sun_at_facet).
  compareSun: (a, b, face, sa, sb) => getJson(`/api/compare/${enc(a)}/${enc(b)}/sun/${face}/${sa}/${sb}`),

  // B - A at step sa of A and its paired step sb of B as float32, padded like a frame; statistics,
  // pairing rule and solar geometry in X-PTM-Diff.
  async compareFrame(a, b, field, sa, sb, pad, pairing = '') {
    const { buffer, headers } = await getBinary(`/api/compare/${enc(a)}/${enc(b)}/frame/${enc(field)}/${sa}/${sb}?pad=${pad}${pairing ? '&' + pairing : ''}`);
    const info = JSON.parse(headers.get('X-PTM-Diff') || 'null');
    if (!info) throw new Error('the difference arrived without its statistics');
    return { values: new Float32Array(buffer), field, step: sa, stepB: sb, info, faces: parseInt(headers.get('X-PTM-Faces'), 10) };
  },

  // Ice products of a run for the Ice stability page (ptm_workbench.ice.ice_summary).
  ice: id => getJson(`/api/run/${enc(id)}/ice`),

  // One ice product as Run.stat reads it, float32, padded like a frame; a refusal is a 409.
  async iceValues(id, field, pad) {
    const { buffer, headers } = await getBinary(`/api/run/${enc(id)}/ice/${enc(field)}?pad=${pad}`);
    return { values: new Float32Array(buffer), field, faces: parseInt(headers.get('X-PTM-Faces'), 10) };
  },

  capabilities: () => getJson('/api/export/capabilities'),
  startExport: (kind, body) => postJson(`/api/export/${kind}`, body),
  jobs: () => getJson('/api/jobs'),
  job: id => getJson(`/api/job/${enc(id)}`),

  // One frame as float32, followed by zeros up to a multiple of `pad` values.
  async frame(id, field, step, pad) {
    const { buffer, headers } = await getBinary(`/api/run/${enc(id)}/frame/${enc(field)}/${step}?pad=${pad}`);
    return { values: new Float32Array(buffer), step, field, faces: parseInt(headers.get('X-PTM-Faces'), 10) };
  },
};
