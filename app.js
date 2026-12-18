'use strict';
{
const $ = id => document.getElementById(id);
const MAXW = 2048;
const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const PARTS = [
  [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
  [263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249],
  [70,63,105,66,107,55,65,52,53,46],
  [300,293,334,296,336,285,295,282,283,276],
  [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
];
const MAP = {
  'face_mesh.binarypb':'face_mesh_binarypb.txt',
  'face_mesh_solution_packed_assets.data':'face_mesh_assets_data.txt',
  'selfie_segmentation.binarypb':'selfie_segmentation_binarypb.txt',
  'selfie_segmentation.tflite':'selfie_segmentation_tflite.txt',
  'selfie_segmentation_landscape.tflite':'selfie_segmentation_landscape_tflite.txt'
};
const CHUNKS = ['lama.0.txt','lama.1.txt','lama.2.txt','lama.3.txt','lama.4.txt'];
const MODEL_BYTES = 106279557;

let W = 0, H = 0, base = null, I = null, S = null, mask = null, cache = null;
let busy = false, mode = 'skin', cmpOn = false, split = 0.5;
let crop = null, ratio = 0, drag = null, lastPt = null, painted = false;
const undoStack = [];
const st = t => { $('st').textContent = t; };
const wait = () => new Promise(r => setTimeout(r, 16));
const tmo = (p, ms) => Promise.race([p, new Promise((_, j) => setTimeout(() => j(new Error('timeout')), ms))]);
const out = $('out'), orig = $('orig'), ov = $('ov'), stage = $('stage');
const maskC = document.createElement('canvas');

/* ---------- filters ---------- */
function boxH(a, o, w, h, r) {
  for (let y = 0; y < h; y++) {
    const p = y * w; let s = 0, lo = 0, hi = Math.min(r, w - 1);
    for (let x = 0; x <= hi; x++) s += a[p + x];
    for (let x = 0; x < w; x++) {
      o[p + x] = s / (hi - lo + 1);
      const n = x + r + 1; if (n < w) { s += a[p + n]; hi = n; }
      const m = x - r; if (m >= 0) { s -= a[p + m]; lo = m + 1; }
    }
  }
}
function boxV(a, o, w, h, r) {
  const s = new Float64Array(w); let lo = 0, hi = Math.min(r, h - 1);
  for (let y = 0; y <= hi; y++) { const p = y * w; for (let x = 0; x < w; x++) s[x] += a[p + x]; }
  for (let y = 0; y < h; y++) {
    const p = y * w, c = hi - lo + 1;
    for (let x = 0; x < w; x++) o[p + x] = s[x] / c;
    const n = y + r + 1; if (n < h) { const q = n * w; for (let x = 0; x < w; x++) s[x] += a[q + x]; hi = n; }
    const m = y - r; if (m >= 0) { const q = m * w; for (let x = 0; x < w; x++) s[x] -= a[q + x]; lo = m + 1; }
  }
}
function box(a, r, w = W, h = H) { const t = new Float32Array(a.length), o = new Float32Array(a.length); boxH(a, t, w, h, r); boxV(t, o, w, h, r); return o; }
function gauss(a, r, w = W, h = H) { return box(box(box(a, r, w, h), r, w, h), r, w, h); }
function guided(c, r, eps) {
  const n = c.length, sq = new Float32Array(n);
  for (let i = 0; i < n; i++) sq[i] = c[i] * c[i];
  const m = box(c, r), mm = box(sq, r), A = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) { const v = mm[i] - m[i] * m[i], a = v / (v + eps); A[i] = a; B[i] = m[i] - a * m[i]; }
  const ma = box(A, r), mb = box(B, r), q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = ma[i] * c[i] + mb[i];
  return q;
}
const sm = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

/* ---------- face & person detection ---------- */
let fmP = null, ssP = null;
function getFM() {
  if (!fmP) fmP = (async () => {
    const f = new FaceMesh({ locateFile: n => MAP[n] || n });
    f.setOptions({ maxNumFaces: 6, refineLandmarks: false, minDetectionConfidence: 0.35, minTrackingConfidence: 0.35 });
    await f.initialize(); return f;
  })();
  return fmP;
}
function getSS() {
  if (!ssP) ssP = (async () => {
    try { await getFM(); } catch (e) {}
    const s = new SelfieSegmentation({ locateFile: n => MAP[n] || n });
    s.setOptions({ modelSelection: 0 });
    await s.initialize(); return s;
  })();
  return ssP;
}
async function detectFaces(cv) {
  const f = await tmo(getFM(), 40000);
  if (f.reset) f.reset();
  return await tmo(new Promise((res, rej) => { f.onResults(r => res(r.multiFaceLandmarks || [])); f.send({ image: cv }).catch(rej); }), 20000);
}
async function segmentPerson(cv) {
  const s = await tmo(getSS(), 40000);
  return await tmo(new Promise((res, rej) => {
    s.onResults(r => {
      try {
        const c = document.createElement('canvas'); c.width = W; c.height = H;
        const x = c.getContext('2d'); x.drawImage(r.segmentationMask, 0, 0, W, H);
        const d = x.getImageData(0, 0, W, H).data, n = W * H, a = new Float32Array(n);
        let amin = 255; for (let i = 0; i < n; i += 97) amin = Math.min(amin, d[i * 4 + 3]);
        const ch = amin < 250 ? 3 : 0;
        for (let i = 0; i < n; i++) a[i] = d[i * 4 + ch] / 255;
        res(a);
      } catch (e) { rej(e); }
    });
    s.send({ image: cv }).catch(rej);
  }), 20000);
}

/* ---------- skin mask ---------- */
function poly(ctx, pts, ids) { ctx.beginPath(); ids.forEach((k, i) => { const p = pts[k]; i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }); ctx.closePath(); }
function analyzeShapes(faces) {
  const n = W * H, mc = document.createElement('canvas'); mc.width = W; mc.height = H;
  const ctx = mc.getContext('2d'), xc = document.createElement('canvas'); xc.width = W; xc.height = H;
  const xx = xc.getContext('2d');
  let fw = 0;
  for (const lm of faces) {
    const pts = lm.map(p => [p.x * W, p.y * H]);
    const w = Math.hypot(pts[234][0] - pts[454][0], pts[234][1] - pts[454][1]); fw = Math.max(fw, w);
    ctx.fillStyle = '#fff'; poly(ctx, pts, OVAL); ctx.fill();
    xx.fillStyle = '#fff'; xx.strokeStyle = '#fff'; xx.lineJoin = 'round'; xx.lineWidth = w * 0.045;
    for (const p of PARTS) { poly(xx, pts, p); xx.fill(); xx.stroke(); }
  }
  const fd = ctx.getImageData(0, 0, W, H).data, xd = xx.getImageData(0, 0, W, H).data;
  const oval = new Float32Array(n), ex = new Float32Array(n);
  for (let i = 0; i < n; i++) { oval[i] = fd[i * 4 + 3] / 255; ex[i] = xd[i * 4 + 3] / 255; }
  return { oval, ex, fw };
}
function colorStats(R, G, B, sel) {
  let mb = 0.42, mr = 0.59, vb = 0.0016, vr = 0.0009, cv = -0.0003, ok = false, my = 0.5;
  for (let pass = 0; pass < 2; pass++) {
    let s = 0, sb = 0, sr = 0, sbb = 0, srr = 0, sbr = 0, sy = 0;
    const det = vb * vr - cv * cv, ib = vr / det, ir = vb / det, ic = -cv / det;
    for (let i = 0; i < R.length; i += 2) {
      if (!sel(i)) continue;
      const r = R[i], g = G[i], b = B[i], y = 0.299 * r + 0.587 * g + 0.114 * b;
      if (y < 0.12 || y > 0.97) continue;
      const cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b, cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (pass && ok) { const db = cb - mb, dr = cr - mr; if (ib * db * db + ir * dr * dr + 2 * ic * db * dr > 6) continue; }
      s++; sy += y; sb += cb; sr += cr; sbb += cb * cb; srr += cr * cr; sbr += cb * cr;
    }
    if (s < 300) break;
    my = sy / s; mb = sb / s; mr = sr / s; vb = Math.max(sbb / s - mb * mb, 3e-5); vr = Math.max(srr / s - mr * mr, 3e-5); cv = sbr / s - mb * mr; ok = true;
  }
  return { mb, mr, vb, vr, cv, ok, my };
}
function skinProb(R, G, B, cs) {
  const n = R.length, p = new Float32Array(n);
  const det = cs.vb * cs.vr - cs.cv * cs.cv, ib = cs.vr / det, ir = cs.vb / det, ic = -cs.cv / det;
  for (let i = 0; i < n; i++) {
    const r = R[i], g = G[i], b = B[i], y = 0.299 * r + 0.587 * g + 0.114 * b;
    if (y < 0.07) continue;
    const ly = sm(cs.my * 0.42, cs.my * 0.68, y);
    if (ly <= 0) continue;
    const db = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b - cs.mb, dr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b - cs.mr;
    const d = ib * db * db + ir * dr * dr + 2 * ic * db * dr;
    p[i] = (1 - sm(4, 11, d)) * ly;
  }
  return p;
}
function buildMask() {
  const { R, G, B } = cache, { oval, ex, fw: fw0 } = cache.shapes, person = cache.person, hasFace = cache.faces.length > 0;
  const n = W * H, fw = fw0 || Math.min(W, H) * 0.3;
  const cs = colorStats(R, G, B, hasFace ? (i => oval[i] > 0.99 && ex[i] < 0.01) : person ? (i => person[i] > 0.8) : (() => true));
  let prob = skinProb(R, G, B, cs);
  const probF = gauss(prob, Math.max(2, Math.round(fw / 28)));
  prob = gauss(prob, Math.max(1, Math.round(fw / 160)));
  const ovB = gauss(oval, Math.max(2, Math.round(fw / 40)));
  const exB = gauss(ex, Math.max(1, Math.round(fw / 90)));
  let pers = person;
  if (pers) pers = gauss(pers, Math.max(1, Math.round(fw / 120)));
  const body = $('body').checked;
  const m = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const pr = prob[i];
    let face = ovB[i] * sm(0.05, 0.45, Math.max(pr, probF[i]));
    let bd = 0;
    if (pers) bd = body ? pr * sm(0.35, 0.75, pers[i]) : 0;
    else if (!hasFace) bd = body ? pr : 0;
    if (!body && pers) bd = 0;
    const e = Math.min(1, exB[i] * 1.7);
    m[i] = Math.max(face, bd) * (1 - e);
  }
  mask = gauss(m, 1);
  return fw;
}

/* ---------- analysis ---------- */
function baseCanvas() { const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(base), W, H), 0, 0); return c; }
function setBusy(b) {
  busy = b;
  for (const id of ['undo', 'save', 'pick2', 'crop-apply', 'erase-run']) { const e = $(id); if (b) { e.dataset.was = e.disabled ? '1' : ''; e.disabled = true; } else if (e.dataset.was !== undefined) { e.disabled = e.dataset.was === '1'; delete e.dataset.was; } }
  if (!b) { $('undo').disabled = !undoStack.length; $('save').disabled = !I; $('pick2').disabled = false; $('crop-apply').disabled = false; $('erase-run').disabled = !sessReady; }
}
async function analyze() {
  setBusy(true);
  const n = W * H, R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) { R[i] = base[i * 4] / 255; G[i] = base[i * 4 + 1] / 255; B[i] = base[i * 4 + 2] / 255; }
  orig.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(base), W, H), 0, 0);
  const wc = baseCanvas();
  st('얼굴과 사람을 찾고 있어요… (처음엔 10초쯤 걸려요)'); await wait();
  let faces = [], person = null, faceOk = true;
  try { faces = await detectFaces(wc); } catch (e) { console.warn('face', e); faceOk = false; }
  try { person = await segmentPerson(wc); } catch (e) { console.warn('person', e); }
  st('피부 영역을 계산하고 있어요…'); await wait();
  cache = { R, G, B, faces, person, shapes: analyzeShapes(faces) };
  const fw = buildMask();
  st('예쁘게 다듬는 중이에요…'); await wait();
  const r = Math.max(3, Math.round(fw / 26)), r2 = Math.max(3, Math.round(fw / 22)), rt = Math.max(1, Math.round(fw / 320));
  const L = new Float32Array(n); for (let i = 0; i < n; i++) L[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
  const Ls = gauss(L, rt), Lb = gauss(L, r2);
  let spot = new Float32Array(n);
  for (let i = 0; i < n; i++) spot[i] = sm(0.01, 0.045, Lb[i] - Ls[i]);
  spot = gauss(spot, Math.max(1, Math.round(fw / 130)));
  for (let i = 0; i < n; i++) spot[i] = Math.min(1, spot[i] * 2.5);
  const g = [], fill = [], hp = [];
  for (const c of [R, G, B]) {
    const g1 = guided(c, r, 0.02), g2 = guided(g1, Math.max(2, r >> 1), 0.01);
    g.push(g2); fill.push(gauss(g2, r2));
    const lo = gauss(c, rt), h = new Float32Array(n); for (let i = 0; i < n; i++) h[i] = c[i] - lo[i];
    hp.push(h); await wait();
  }
  I = [R, G, B]; S = { g, fill, hp, spot };
  render();
  setBusy(false);
  const who = person ? '' : ' (사람 영역 인식 실패)';
  st(!faceOk ? '얼굴 인식을 못 불러와 피부색 기준으로 보정했어요' + who : faces.length ? `얼굴 ${faces.length}개를 찾아 피부만 보정했어요 ✨${who}` : person ? '얼굴을 못 찾아 사람 영역 안의 피부색 기준으로 보정했어요' : '얼굴·사람을 못 찾아 피부색 기준으로 보정했어요');
}

/* ---------- render ---------- */
const val = id => +$(id).value;
function renderTo(ctx, forSave) {
  if (!I) return;
  const s = val('str') / 100, t = val('tex') / 100, sp = val('spot') / 100, br = val('bright') / 100;
  const show = !forSave && $('area').checked;
  const ex = val('exp') / 100 * 2, bri = val('bri') / 100, con = val('con') / 100, tmp = val('tmp') / 100, hi = val('hi') / 100, mid = val('mid') / 100, sh = val('sh') / 100;
  const N = 1024, lut = new Float32Array(N + 1), ge = Math.pow(2, ex), gm = Math.pow(2, -mid * 0.8);
  const ck = con >= 0 ? 1 + con * 0.9 : 1 + con * 0.6;
  for (let k = 0; k <= N; k++) {
    let x = k / N;
    x = Math.pow(Math.pow(x, 2.2) * ge, 1 / 2.2);
    x = x + bri * 0.18;
    x = 0.5 + (x - 0.5) * ck;
    x = clamp(x, 0, 1);
    lut[k] = Math.pow(x, gm);
  }
  const tr = 1 + tmp * 0.14, tg = 1 + tmp * 0.02, tb = 1 - tmp * 0.14;
  const n = W * H, img = ctx.createImageData(W, H), o = img.data;
  const [R, G, B] = I, gg = S.g, ff = S.fill, hh = S.hp, spot = S.spot;
  const gR = gg[0], gG = gg[1], gB = gg[2], fR = ff[0], fG = ff[1], fB = ff[2], hR = hh[0], hG = hh[1], hB = hh[2];
  for (let i = 0; i < n; i++) {
    const mk = mask[i], k = mk * s, q = spot[i] * sp, mb = mk * br * 0.8;
    let r = R[i], g = G[i], b = B[i];
    if (mk > 0.002) {
      const sr = gR[i] + (fR[i] - gR[i]) * q + hR[i] * t, sg = gG[i] + (fG[i] - gG[i]) * q + hG[i] * t, sb = gB[i] + (fB[i] - gB[i]) * q + hB[i] * t;
      r += (sr - r) * k; g += (sg - g) * k; b += (sb - b) * k;
      if (mb > 0) { const e = 1 + mb; r = 1 - Math.pow(1 - clamp(r, 0, 1), e); g = 1 - Math.pow(1 - clamp(g, 0, 1), e * 0.98); b = 1 - Math.pow(1 - clamp(b, 0, 1), e * 0.96); }
    }
    r = lut[(clamp(r * tr, 0, 1) * N) | 0]; g = lut[(clamp(g * tg, 0, 1) * N) | 0]; b = lut[(clamp(b * tb, 0, 1) * N) | 0];
    if (hi || sh) {
      const L = 0.299 * r + 0.587 * g + 0.114 * b, iL = 1 - L;
      const d = sh * 0.32 * iL * iL * (sh > 0 ? 1 : L * 2) + hi * 0.3 * L * L * (hi > 0 ? iL * 2 : 1);
      r += d; g += d; b += d;
    }
    if (show) { const a = mk * 0.6; r += (0.18 - r) * a; g += (0.86 - g) * a; b += (0.62 - b) * a; }
    const j = i * 4; o[j] = r * 255; o[j + 1] = g * 255; o[j + 2] = b * 255; o[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
let rq = 0;
function render() { if (rq) return; rq = requestAnimationFrame(() => { rq = 0; if (I) renderTo(out.getContext('2d'), false); }); }

/* ---------- layout ---------- */
function setSize() { for (const c of [out, orig, ov, maskC]) { c.width = W; c.height = H; } }
function layoutCmp() {
  const on = cmpOn && (mode === 'skin' || mode === 'color');
  for (const id of ['orig', 'bar', 'tl', 'tr']) $(id).style.display = on ? 'block' : 'none';
  orig.style.clipPath = `inset(0 ${(1 - split) * 100}% 0 0)`; $('bar').style.left = split * 100 + '%';
  $('cmp').classList.toggle('on', cmpOn);
  ov.classList.toggle('grab', mode === 'crop' || mode === 'erase' || on);
}
function pt(e) { const r = ov.getBoundingClientRect(); return { x: (e.clientX - r.left) / r.width * W, y: (e.clientY - r.top) / r.height * H, k: W / r.width }; }
function drawOv() {
  const c = ov.getContext('2d'); c.clearRect(0, 0, W, H);
  if (mode === 'crop' && crop) {
    const k = W / Math.max(1, ov.getBoundingClientRect().width);
    c.fillStyle = 'rgba(16,48,52,.5)'; c.fillRect(0, 0, W, H); c.clearRect(crop.x, crop.y, crop.w, crop.h);
    c.strokeStyle = 'rgba(255,255,255,.55)'; c.lineWidth = 1 * k; c.beginPath();
    for (let i = 1; i < 3; i++) { c.moveTo(crop.x + crop.w * i / 3, crop.y); c.lineTo(crop.x + crop.w * i / 3, crop.y + crop.h); c.moveTo(crop.x, crop.y + crop.h * i / 3); c.lineTo(crop.x + crop.w, crop.y + crop.h * i / 3); }
    c.stroke(); c.strokeStyle = '#fff'; c.lineWidth = 2 * k; c.strokeRect(crop.x, crop.y, crop.w, crop.h);
    c.lineWidth = 6 * k; c.lineCap = 'round'; c.lineJoin = 'round'; const L = 24 * k; c.beginPath();
    for (const [x, y, sx, sy] of [[crop.x, crop.y, 1, 1], [crop.x + crop.w, crop.y, -1, 1], [crop.x, crop.y + crop.h, 1, -1], [crop.x + crop.w, crop.y + crop.h, -1, -1]]) { c.moveTo(x, y + sy * L); c.lineTo(x, y); c.lineTo(x + sx * L, y); }
    c.stroke();
  } else if (mode === 'erase') { c.globalAlpha = 0.55; c.drawImage(maskC, 0, 0); c.globalAlpha = 1; }
}

/* ---------- tabs ---------- */
for (const b of document.querySelectorAll('nav button')) b.onclick = () => {
  mode = b.dataset.tab;
  for (const x of document.querySelectorAll('nav button')) x.setAttribute('aria-selected', x === b);
  for (const t of ['skin', 'color', 'crop', 'erase']) $('t-' + t).hidden = t !== mode;
  if (mode === 'crop' && !crop && W) setRatio(ratio);
  layoutCmp(); drawOv();
};

/* ---------- sliders ---------- */
for (const id of ['str', 'tex', 'spot', 'bright', 'exp', 'bri', 'con', 'tmp', 'hi', 'mid', 'sh', 'brush']) {
  $(id).addEventListener('input', () => { $(id + '-v').textContent = $(id).value; if (id !== 'brush') render(); });
}
$('area').onchange = render;
$('body').onchange = () => { if (cache && !busy) { buildMask(); render(); } };
$('full').onchange = () => { stage.classList.toggle('full', $('full').checked); drawOv(); };
$('color-reset').onclick = () => { for (const id of ['exp', 'bri', 'con', 'tmp', 'hi', 'mid', 'sh']) { $(id).value = 0; $(id + '-v').textContent = 0; if (window.__fillRange) window.__fillRange($(id)); } render(); };
$('cmp').onclick = () => { cmpOn = !cmpOn; layoutCmp(); };

/* ---------- crop ---------- */
function setRatio(r) {
  ratio = r; const rr = r === 'orig' ? W / H : +r;
  if (!rr) { crop = { x: 0, y: 0, w: W, h: H }; }
  else { let w = W, h = W / rr; if (h > H) { h = H; w = H * rr; } crop = { x: (W - w) / 2, y: (H - h) / 2, w, h }; }
  for (const b of document.querySelectorAll('#ratios .btn')) b.classList.toggle('on', b.dataset.r === String(r));
  drawOv();
}
for (const b of document.querySelectorAll('#ratios .btn')) b.onclick = () => setRatio(b.dataset.r === 'orig' ? 'orig' : +b.dataset.r);
$('flip').onclick = () => { const rr = ratio === 'orig' ? W / H : +ratio; if (!rr) return; ratio = 1 / rr; const keep = ratio; setRatio(keep); for (const b of document.querySelectorAll('#ratios .btn')) b.classList.toggle('on', Math.abs(+b.dataset.r - keep) < 0.001); };
$('crop-reset').onclick = () => setRatio(0);
function curRatio() { return ratio === 'orig' ? W / H : +ratio; }
function cropDown(p) {
  if (!crop) setRatio(ratio);
  const hs = 30 * p.k, cs = [[crop.x, crop.y], [crop.x + crop.w, crop.y], [crop.x, crop.y + crop.h], [crop.x + crop.w, crop.y + crop.h]];
  for (let i = 0; i < 4; i++) if (Math.hypot(p.x - cs[i][0], p.y - cs[i][1]) < hs) { const o = cs[3 - i]; return { t: 'c', ax: o[0], ay: o[1] }; }
  if (p.x > crop.x && p.x < crop.x + crop.w && p.y > crop.y && p.y < crop.y + crop.h) return { t: 'm', dx: p.x - crop.x, dy: p.y - crop.y };
  return { t: 'c', ax: clamp(p.x, 0, W), ay: clamp(p.y, 0, H) };
}
function cropMove(p) {
  if (drag.t === 'm') { crop.x = clamp(p.x - drag.dx, 0, W - crop.w); crop.y = clamp(p.y - drag.dy, 0, H - crop.h); }
  else {
    const r = curRatio(), sx = p.x >= drag.ax ? 1 : -1, sy = p.y >= drag.ay ? 1 : -1;
    let w = Math.min(Math.abs(p.x - drag.ax), sx > 0 ? W - drag.ax : drag.ax), h = Math.min(Math.abs(p.y - drag.ay), sy > 0 ? H - drag.ay : drag.ay);
    if (r) { if (w / Math.max(h, 1e-6) > r) w = h * r; else h = w / r; }
    if (w < 16 || h < 16) return;
    crop = { x: sx > 0 ? drag.ax : drag.ax - w, y: sy > 0 ? drag.ay : drag.ay - h, w, h };
  }
  drawOv();
}
$('crop-apply').onclick = async () => {
  if (!crop || busy || !base) return;
  const x = Math.round(crop.x), y = Math.round(crop.y), w = Math.round(crop.w), h = Math.round(crop.h);
  if (x === 0 && y === 0 && w === W && h === H) { st('자를 영역을 먼저 정해 주세요 ✂️'); return; }
  pushUndo();
  const nb = new Uint8ClampedArray(w * h * 4);
  for (let j = 0; j < h; j++) nb.set(base.subarray(((y + j) * W + x) * 4, ((y + j) * W + x + w) * 4), j * w * 4);
  base = nb; W = w; H = h; setSize(); crop = null; ratio = ratio === 'orig' ? 0 : ratio; setRatio(0); maskC.getContext('2d').clearRect(0, 0, W, H);
  await analyze(); drawOv();
};

/* ---------- erase ---------- */
let sessP = null, sessReady = false, sess = null, ep = '';
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('script ' + src)); document.head.appendChild(s); }); }
async function makeSession(buf, prov) { return await ort.InferenceSession.create(buf, { executionProviders: [prov], graphOptimizationLevel: 'all' }); }
let modelBuf = null;
function loadModel() {
  if (!sessP) sessP = (async () => {
    $('prog').style.display = 'block'; $('erase-load').disabled = true;
    if (typeof ort === 'undefined') await loadScript('ort.webgpu.min.js');
    ort.env.wasm.wasmPaths = new URL('./', location.href).href;
    ort.env.wasm.numThreads = 1;
    let got = 0; const parts = [];
    for (const f of CHUNKS) {
      const res = await fetch(f); if (!res.ok) throw new Error('model ' + res.status);
      const rd = res.body.getReader();
      for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; $('prog').firstChild.style.width = Math.min(100, got / MODEL_BYTES * 100) + '%'; $('erase-hint').textContent = `지우기 기능 받는 중이에요… ${Math.round(got / 1048576)} / ${Math.round(MODEL_BYTES / 1048576)}MB`; }
    }
    modelBuf = new Uint8Array(got); let o = 0; for (const p of parts) { modelBuf.set(p, o); o += p.length; } parts.length = 0;
    $('erase-hint').textContent = '지우기 기능 여는 중이에요…'; await wait();
    if (navigator.gpu) { try { sess = await makeSession(modelBuf, 'webgpu'); ep = 'webgpu'; } catch (e) { console.warn('webgpu', e); sess = null; } }
    if (!sess) { sess = await makeSession(modelBuf, 'wasm'); ep = 'wasm'; modelBuf = null; }
    sessReady = true; $('erase-run').disabled = busy; $('erase-load').hidden = true; $('prog').style.display = 'none';
    $('erase-hint').textContent = '준비 완료! 지울 곳을 칠하고 "칠한 곳 지우기"를 눌러 주세요.' + (ep === 'webgpu' ? '' : ' (이 기기에서는 한 번에 10~40초쯤 걸려요)');
    return sess;
  })().catch(e => { console.error(e); sessP = null; $('erase-load').disabled = false; $('prog').style.display = 'none'; $('erase-hint').textContent = '지우기 기능을 받지 못했어요. 인터넷 연결을 확인하고 다시 눌러 주세요.'; throw e; });
  return sessP;
}
$('erase-load').onclick = () => loadModel().catch(() => {});
$('erase-clear').onclick = () => { maskC.getContext('2d').clearRect(0, 0, W, H); painted = false; drawOv(); };
function paint(a, b) {
  const c = maskC.getContext('2d'), r = val('brush') * a.k / 2;
  c.strokeStyle = c.fillStyle = '#4cc3f0'; c.lineCap = c.lineJoin = 'round'; c.lineWidth = r * 2;
  c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
  c.beginPath(); c.arc(b.x, b.y, r, 0, Math.PI * 2); c.fill(); painted = true; drawOv();
}
async function runModel(img, msk) {
  const feeds = { image: new ort.Tensor('float32', img, [1, 3, 512, 512]), mask: new ort.Tensor('float32', msk, [1, 1, 512, 512]) };
  try { const r = await sess.run(feeds); return r[sess.outputNames[0]].data; }
  catch (e) {
    if (ep !== 'webgpu' || !modelBuf) throw e;
    console.warn('webgpu run failed, using wasm', e);
    sess = await makeSession(modelBuf, 'wasm'); ep = 'wasm'; modelBuf = null;
    const r = await sess.run(feeds); return r[sess.outputNames[0]].data;
  }
}
$('erase-run').onclick = async () => {
  if (busy || !sessReady || !base) return;
  const md = maskC.getContext('2d').getImageData(0, 0, W, H).data;
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (md[(y * W + x) * 4 + 3] > 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) { st('지울 곳을 먼저 칠해 주세요 🖌️'); return; }
  setBusy(true); st('지우는 중이에요…'); await wait();
  try {
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, side = Math.max(bw, bh) * 2.2, minSide = Math.min(Math.max(W, H), 256);
    const rw = Math.round(clamp(Math.max(side, minSide), 1, W)), rh = Math.round(clamp(Math.max(side, minSide), 1, H));
    const rx = Math.round(clamp((x0 + x1) / 2 - rw / 2, 0, W - rw)), ry = Math.round(clamp((y0 + y1) / 2 - rh / 2, 0, H - rh));
    const bc = baseCanvas(), c5 = document.createElement('canvas'); c5.width = c5.height = 512;
    const x5 = c5.getContext('2d'); x5.imageSmoothingQuality = 'high'; x5.drawImage(bc, rx, ry, rw, rh, 0, 0, 512, 512);
    const id5 = x5.getImageData(0, 0, 512, 512).data, P = 512 * 512, img = new Float32Array(3 * P);
    for (let i = 0; i < P; i++) { img[i] = id5[i * 4] / 255; img[P + i] = id5[i * 4 + 1] / 255; img[2 * P + i] = id5[i * 4 + 2] / 255; }
    x5.clearRect(0, 0, 512, 512); x5.drawImage(maskC, rx, ry, rw, rh, 0, 0, 512, 512);
    const m5d = x5.getImageData(0, 0, 512, 512).data; let m5 = new Float32Array(P);
    for (let i = 0; i < P; i++) m5[i] = m5d[i * 4 + 3] > 0 ? 1 : 0;
    m5 = box(m5, 3, 512, 512); for (let i = 0; i < P; i++) m5[i] = m5[i] > 0 ? 1 : 0;
    const o = await runModel(img, m5);
    const rd = x5.createImageData(512, 512);
    for (let i = 0; i < P; i++) { rd.data[i * 4] = o[i]; rd.data[i * 4 + 1] = o[P + i]; rd.data[i * 4 + 2] = o[2 * P + i]; rd.data[i * 4 + 3] = 255; }
    x5.putImageData(rd, 0, 0);
    const rc = document.createElement('canvas'); rc.width = rw; rc.height = rh; const rcx = rc.getContext('2d'); rcx.imageSmoothingQuality = 'high'; rcx.drawImage(c5, 0, 0, rw, rh);
    const res = rcx.getImageData(0, 0, rw, rh).data;
    const mr = maskC.getContext('2d').getImageData(rx, ry, rw, rh).data; let a = new Float32Array(rw * rh);
    for (let i = 0; i < a.length; i++) a[i] = mr[i * 4 + 3] > 0 ? 1 : 0;
    const dil = Math.max(2, Math.round(rw / 512 * 5)), fe = Math.max(1, Math.round(dil / 2));
    a = box(a, dil, rw, rh); for (let i = 0; i < a.length; i++) a[i] = a[i] > 0 ? 1 : 0;
    a = gauss(a, fe, rw, rh);
    pushUndo();
    const nb = new Uint8ClampedArray(base);
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) {
      const k = a[y * rw + x]; if (k <= 0) continue;
      const j = ((ry + y) * W + rx + x) * 4, q = (y * rw + x) * 4;
      for (let c = 0; c < 3; c++) nb[j + c] = nb[j + c] * (1 - k) + res[q + c] * k;
    }
    base = nb; maskC.getContext('2d').clearRect(0, 0, W, H); painted = false;
    busy = false; await analyze(); drawOv();
  } catch (e) { console.error(e); setBusy(false); st('지우기에 실패했어요: ' + (e.message || e)); }
};

/* ---------- pointer ---------- */
let down = false;
ov.addEventListener('pointerdown', e => {
  if (!W || busy) return;
  const p = pt(e);
  if (mode === 'crop') { drag = cropDown(p); }
  else if (mode === 'erase') { lastPt = p; paint(p, p); }
  else if (cmpOn) { split = clamp(p.x / W, 0, 1); layoutCmp(); }
  else return;
  down = true; ov.setPointerCapture(e.pointerId); e.preventDefault();
});
ov.addEventListener('pointermove', e => {
  if (!down) return; const p = pt(e);
  if (mode === 'crop' && drag) cropMove(p);
  else if (mode === 'erase') { paint(lastPt, p); lastPt = p; }
  else if (cmpOn) { split = clamp(p.x / W, 0, 1); layoutCmp(); }
});
const up = () => { down = false; drag = null; };
ov.addEventListener('pointerup', up); ov.addEventListener('pointercancel', up);

/* ---------- undo / save / load ---------- */
function pushUndo() { undoStack.push({ base: new Uint8ClampedArray(base), W, H }); if (undoStack.length > 6) undoStack.shift(); $('undo').disabled = false; }
$('undo').onclick = async () => {
  if (busy || !undoStack.length) return;
  const u = undoStack.pop(); base = u.base; W = u.W; H = u.H; setSize(); crop = null; if (mode === 'crop') setRatio(0);
  await analyze(); drawOv();
};
let saveBlob = null, saveUrl = null;
$('save').onclick = () => {
  if (!I || busy) return;
  const c = document.createElement('canvas'); c.width = W; c.height = H; renderTo(c.getContext('2d'), true);
  c.toBlob(b => {
    saveBlob = b; if (saveUrl) URL.revokeObjectURL(saveUrl); saveUrl = URL.createObjectURL(b);
    $('save-img').src = saveUrl; $('savebox').hidden = false;
  }, 'image/jpeg', 0.95);
};
$('save-close').onclick = () => { $('savebox').hidden = true; };
$('save-go').onclick = async () => {
  if (!saveBlob) return;
  const d = new Date(), name = `광년이_${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}_${String(d.getHours()).padStart(2, '0')}${String(d.getMinutes()).padStart(2, '0')}${String(d.getSeconds()).padStart(2, '0')}.jpg`;
  const file = new File([saveBlob], name, { type: 'image/jpeg' });
  try { if (navigator.canShare && navigator.canShare({ files: [file] }) && /iPhone|iPad|Android/i.test(navigator.userAgent)) { await navigator.share({ files: [file] }); return; } } catch (e) { if (e.name === 'AbortError') return; }
  const a = document.createElement('a'); a.href = saveUrl; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  $('save-hint').textContent = '저장이 안 되면 사진을 길게 누르거나 오른쪽 클릭해서 저장하세요.';
};
function loadFile(f) {
  if (!f || busy) return;
  const u = URL.createObjectURL(f), img = new Image();
  img.onload = async () => {
    URL.revokeObjectURL(u);
    const sc = Math.min(1, MAXW / Math.max(img.naturalWidth, img.naturalHeight));
    W = Math.round(img.naturalWidth * sc); H = Math.round(img.naturalHeight * sc);
    const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d');
    x.imageSmoothingQuality = 'high'; x.drawImage(img, 0, 0, W, H); base = x.getImageData(0, 0, W, H).data;
    setSize(); undoStack.length = 0; crop = null; painted = false; I = null;
    $('drop').style.display = 'none'; $('wrap').style.display = 'block';
    out.getContext('2d').drawImage(c, 0, 0);
    if (mode === 'crop') setRatio(0);
    layoutCmp();
    try { await analyze(); } catch (e) { console.error(e); setBusy(false); st('처리 중 오류가 났어요: ' + (e.message || e)); }
    drawOv();
  };
  img.onerror = () => { URL.revokeObjectURL(u); st('이 형식은 열 수 없어요. JPG나 PNG로 해 주세요'); };
  img.src = u;
}
$('pick1').onclick = $('pick2').onclick = () => $('file').click();
$('file').onchange = e => { loadFile(e.target.files[0]); e.target.value = ''; };
stage.addEventListener('dragover', e => e.preventDefault());
stage.addEventListener('drop', e => { e.preventDefault(); loadFile(e.dataTransfer.files[0]); });
addEventListener('resize', () => drawOv());

/* ---------- start ---------- */
window.__app = { loadFile, get state() { return { W, H, busy, mode, ep, sessReady, faces: cache && cache.faces.length, person: !!(cache && cache.person) }; }, mask: () => mask, setCrop: c => { crop = c; } };
if (typeof FaceMesh === 'undefined') st('얼굴 인식을 못 불러왔어요. 피부색 기준으로만 보정돼요');
else { st('얼굴 인식 준비 중이에요…'); getSS().then(() => { if (!I) st('준비 완료! 사진을 골라 주세요'); }).catch(e => { console.warn(e); if (!I) st('일부 인식 기능을 못 불러왔어요. 피부색 기준으로 보정돼요'); }); }
try { if ('serviceWorker' in navigator && location.protocol === 'https:' && !location.hostname.endsWith('claudeusercontent.com')) navigator.serviceWorker.register('sw.js').catch(() => {}); } catch (e) {}
layoutCmp();
}
