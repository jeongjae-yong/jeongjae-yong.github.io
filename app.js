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
  const n = W * H, mk = () => { const c = document.createElement('canvas'); c.width = W; c.height = H; return c.getContext('2d'); };
  const oc = mk(), cc = mk(), zc = mk();
  let fw = 0;
  for (const lm of faces) {
    const pts = lm.map(p => [p.x * W, p.y * H]);
    const w = Math.hypot(pts[234][0] - pts[454][0], pts[234][1] - pts[454][1]); fw = Math.max(fw, w);
    oc.fillStyle = '#fff'; poly(oc, pts, OVAL); oc.fill();
    for (const [c, ids, lw] of [[cc, [0, 1, 4], 0.012], [zc, [0, 1], 0.035], [zc, [2, 3], 0.06]]) {
      c.fillStyle = c.strokeStyle = '#fff'; c.lineJoin = 'round'; c.lineWidth = w * lw;
      for (const k of ids) { poly(c, pts, PARTS[k]); c.fill(); c.stroke(); }
    }
  }
  const od = oc.getImageData(0, 0, W, H).data, cd = cc.getImageData(0, 0, W, H).data, zd = zc.getImageData(0, 0, W, H).data;
  const oval = new Float32Array(n), core = new Float32Array(n), zone = new Float32Array(n);
  for (let i = 0; i < n; i++) { oval[i] = od[i * 4 + 3] / 255; core[i] = cd[i * 4 + 3] / 255; zone[i] = zd[i * 4 + 3] / 255; }
  return { oval, core, zone, fw };
}
function colorStats(R, G, B, sel) {
  let mb = 0.42, mr = 0.59, vb = 0.0016, vr = 0.0009, cv = -0.0003, ok = false, my = 0.5;
  const hist = new Uint32Array(256); let hn = 0;
  for (let i = 0; i < R.length; i += 2) if (sel(i)) { hist[Math.min(255, (0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]) * 255 | 0)]++; hn++; }
  let med = 0.5; for (let k = 0, c = 0; k < 256; k++) { c += hist[k]; if (c >= hn / 2) { med = k / 255; break; } }
  const ylo = Math.max(0.12, med * 0.6);
  for (let pass = 0; pass < 2; pass++) {
    let s = 0, sb = 0, sr = 0, sbb = 0, srr = 0, sbr = 0, sy = 0;
    const det = vb * vr - cv * cv, ib = vr / det, ir = vb / det, ic = -cv / det;
    for (let i = 0; i < R.length; i += 2) {
      if (!sel(i)) continue;
      const r = R[i], g = G[i], b = B[i], y = 0.299 * r + 0.587 * g + 0.114 * b;
      if (y < ylo || y > 0.97) continue;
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
    const ly = sm(cs.my * 0.34, cs.my * 0.6, y);
    if (ly <= 0) continue;
    const db = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b - cs.mb, dr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b - cs.mr;
    const d = ib * db * db + ir * dr * dr + 2 * ic * db * dr;
    p[i] = (1 - sm(4, 11, d)) * ly;
  }
  return p;
}
function buildMask() {
  const { R, G, B } = cache, { oval, core, zone, fw: fw0 } = cache.shapes, person = cache.person, hasFace = cache.faces.length > 0;
  const n = W * H, fw = fw0 || Math.min(W, H) * 0.3;
  const cs = colorStats(R, G, B, hasFace ? (i => oval[i] > 0.99 && zone[i] < 0.01 && core[i] < 0.01) : person ? (i => person[i] > 0.8) : (() => true));
  const raw = skinProb(R, G, B, cs), fine = gauss(raw, 1);
  const prob = gauss(raw, Math.max(1, Math.round(fw / 160)));
  const rc = Math.max(2, Math.round(fw / 60));
  let cl = new Float32Array(n);
  for (let i = 0; i < n; i++) cl[i] = prob[i] > 0.35 ? 1 : 0;
  cl = gauss(cl, rc); for (let i = 0; i < n; i++) cl[i] = cl[i] > 0.02 ? 1 : 0;
  cl = gauss(cl, rc); for (let i = 0; i < n; i++) cl[i] = cl[i] > 0.98 ? 1 : 0;
  cl = gauss(cl, Math.max(1, Math.round(fw / 160)));
  const ovB = gauss(oval, Math.max(2, Math.round(fw / 40)));
  const coreB = gauss(core, Math.max(1, Math.round(fw / 220)));
  const zoneB = gauss(zone, Math.max(1, Math.round(fw / 100)));
  let pers = person;
  if (pers) pers = gauss(pers, Math.max(1, Math.round(fw / 120)));
  const body = $('body').checked, my = cs.my, Y = new Float32Array(n);
  for (let i = 0; i < n; i++) Y[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
  const Yl = gauss(Y, Math.max(3, Math.round(fw / 20)));
  const m = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const pr = prob[i], y = Y[i];
    const gate = Math.max(pr, cl[i] * sm(0.25, 0.5, y / my), sm(1.05, 1.3, y / my) * sm(0.5, 0.9, ovB[i]));
    const face = ovB[i] * sm(0.1, 0.5, gate);
    let bd = 0;
    if (pers) bd = body ? pr * sm(0.35, 0.75, pers[i]) : 0;
    else if (!hasFace) bd = body ? pr : 0;
    const hair = Math.max(1 - sm(0.15, 0.55, fine[i]), sm(0.04, 0.14, 1 - y / Math.max(Yl[i], 1e-3)));
    const e = Math.max(coreB[i], zoneB[i] * hair);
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
function render() { if (rq) return; rq = requestAnimationFrame(() => { rq = 0; if (I) { renderTo(out.getContext('2d'), false); scheduleBlob(); } }); }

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
  if (mode === 'crop') zoomReset();
  if (mode === 'crop' && !crop && W) setRatio(ratio);
  zoomApply(); layoutCmp(); drawOv();
};

/* ---------- sliders ---------- */
for (const id of ['str', 'tex', 'spot', 'bright', 'exp', 'bri', 'con', 'tmp', 'hi', 'mid', 'sh', 'brush', 'hsize']) {
  $(id).addEventListener('input', () => { $(id + '-v').textContent = $(id).value; if (id !== 'brush' && id !== 'hsize') render(); });
}
$('area').onchange = render;
$('body').onchange = () => { if (cache && !busy) { buildMask(); render(); } };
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
  base = nb; W = w; H = h; setSize(); zoomReset(); crop = null; ratio = ratio === 'orig' ? 0 : ratio; setRatio(0); maskC.getContext('2d').clearRect(0, 0, W, H);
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

/* ---------- zoom ---------- */
const wrap = $('wrap');
let zs = 1, tx = 0, ty = 0;
function zoomApply() {
  if (zs <= 1.001) { zs = 1; tx = 0; ty = 0; }
  const w0 = wrap.offsetWidth, h0 = wrap.offsetHeight, mx = w0 * (zs - 1) / 2, my = h0 * (zs - 1) / 2;
  tx = clamp(tx, -mx, mx); ty = clamp(ty, -my, my);
  wrap.style.transform = zs === 1 ? '' : `translate(${tx}px,${ty}px) scale(${zs})`;
  $('zlv').textContent = (Math.round(zs * 10) / 10) + 'x';
  $('zoombar').hidden = !W || mode === 'crop';
}
function zoomAt(px, py, ns) {
  ns = clamp(ns, 1, 8);
  const r = wrap.getBoundingClientRect(), qx = (px - r.left - r.width / 2) / zs, qy = (py - r.top - r.height / 2) / zs;
  const cx = r.left + r.width / 2 - tx, cy = r.top + r.height / 2 - ty;
  tx = px - cx - ns * qx; ty = py - cy - ns * qy; zs = ns; zoomApply(); drawOv();
}
function zoomReset() { zs = 1; tx = 0; ty = 0; zoomApply(); }
function stageMid() { const r = stage.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }
$('zin').onclick = () => { const [x, y] = stageMid(); zoomAt(x, y, zs * 1.6); };
$('zout').onclick = () => { const [x, y] = stageMid(); zoomAt(x, y, zs / 1.6); };
$('zfit').onclick = () => { zoomReset(); drawOv(); };
stage.addEventListener('wheel', e => { if (!W || mode === 'crop') return; e.preventDefault(); zoomAt(e.clientX, e.clientY, zs * Math.exp(-e.deltaY * 0.0022)); }, { passive: false });
for (const ev of ['gesturestart', 'gesturechange']) stage.addEventListener(ev, e => e.preventDefault());

/* ---------- spot heal ---------- */
let healOn = false;
const layers = () => [I[0], I[1], I[2], S.g[0], S.g[1], S.g[2], S.fill[0], S.fill[1], S.fill[2], S.hp[0], S.hp[1], S.hp[2], S.spot];
function snapRegion(x0, y0, w, h) {
  const arrs = layers().map(a => { const o = new Float32Array(w * h); for (let y = 0; y < h; y++) o.set(a.subarray((y0 + y) * W + x0, (y0 + y) * W + x0 + w), y * w); return o; });
  const b = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) b.set(base.subarray(((y0 + y) * W + x0) * 4, ((y0 + y) * W + x0 + w) * 4), y * w * 4);
  return { kind: 'region', x0, y0, w, h, arrs, b, W, H };
}
function restoreRegion(u) {
  const { x0, y0, w, h } = u;
  layers().forEach((a, k) => { for (let y = 0; y < h; y++) a.set(u.arrs[k].subarray(y * w, y * w + w), (y0 + y) * W + x0); });
  for (let y = 0; y < h; y++) base.set(u.b.subarray(y * w * 4, (y + 1) * w * 4), ((y0 + y) * W + x0) * 4);
}
function heal(cx, cy, r) {
  if (!I || !S) return false;
  r = Math.max(2, r); cx = Math.round(cx); cy = Math.round(cy);
  const R0 = Math.ceil(r * 1.4), stp = Math.max(1, Math.floor(r / 6)), ring = [], disk = [];
  for (let dy = -R0; dy <= R0; dy += stp) for (let dx = -R0; dx <= R0; dx += stp) { const d = Math.hypot(dx, dy); if (d >= r * 1.05 && d <= R0) ring.push([dx, dy]); else if (d < r) disk.push([dx, dy]); }
  const inb = (x, y) => x - R0 >= 0 && y - R0 >= 0 && x + R0 < W && y + R0 < H;
  if (!inb(cx, cy) || !ring.length || !disk.length) return false;
  const [R, G, B] = I;
  const mean = (x, y) => { let a = 0, b = 0, c = 0; for (const [dx, dy] of ring) { const i = (y + dy) * W + x + dx; a += R[i]; b += G[i]; c += B[i]; } const n = ring.length; return [a / n, b / n, c / n]; };
  const mt = mean(cx, cy);
  let best = null, bestS = Infinity;
  for (const f of [2.4, 3.2, 4.2]) for (let k = 0; k < 16; k++) {
    const an = k / 16 * Math.PI * 2, sx = Math.round(cx + Math.cos(an) * r * f), sy = Math.round(cy + Math.sin(an) * r * f);
    if (!inb(sx, sy)) continue;
    const ms = mean(sx, sy);
    let ssd = 0, pen = 0, sk = 0;
    for (const [dx, dy] of ring) { const it = (cy + dy) * W + cx + dx, is = (sy + dy) * W + sx + dx; const a = R[is] - ms[0] - R[it] + mt[0], b = G[is] - ms[1] - G[it] + mt[1], c = B[is] - ms[2] - B[it] + mt[2]; ssd += a * a + b * b + c * c; }
    let ir = 0, ig = 0, ib = 0, lv = 0;
    for (const [dx, dy] of disk) { const is = (sy + dy) * W + sx + dx; pen += S.spot[is]; sk += 1 - mask[is]; ir += R[is]; ig += G[is]; ib += B[is]; const l = R[is] + G[is] + B[is] - ms[0] - ms[1] - ms[2]; lv += l * l; }
    const n = disk.length, tone = (ms[0] - mt[0]) ** 2 + (ms[1] - mt[1]) ** 2 + (ms[2] - mt[2]) ** 2;
    const flat = (ir / n - ms[0]) ** 2 + (ig / n - ms[1]) ** 2 + (ib / n - ms[2]) ** 2;
    const score = ssd / ring.length + tone * 0.5 + flat * 3 + lv / n * 0.3 + pen / n * 0.02 + sk / n * 0.05 + f * 0.0004;
    if (score < bestS) { bestS = score; best = [sx, sy, ms]; }
  }
  if (!best) return false;
  const [sx, sy, ms] = best, d = [mt[0] - ms[0], mt[1] - ms[1], mt[2] - ms[2]];
  pushUndo(snapRegion(cx - R0, cy - R0, R0 * 2 + 1, R0 * 2 + 1));
  const A = layers();
  for (let dy = -R0; dy <= R0; dy++) for (let dx = -R0; dx <= R0; dx++) {
    const wt = 1 - sm(r * 0.75, R0, Math.hypot(dx, dy)); if (wt <= 0) continue;
    const it = (cy + dy) * W + cx + dx, is = (sy + dy) * W + sx + dx;
    for (let k = 0; k < 13; k++) A[k][it] += (A[k][is] + (k < 9 ? d[k % 3] : 0) - A[k][it]) * wt;
    for (let c = 0; c < 3; c++) base[it * 4 + c] = clamp(A[c][it], 0, 1) * 255;
  }
  return true;
}
function ripple(x, y, r) { const e = document.createElement('i'); e.className = 'ripple'; e.style.cssText = `left:${x / W * 100}%;top:${y / H * 100}%;width:${2 * r / W * 100}%`; wrap.appendChild(e); setTimeout(() => e.remove(), 700); }
$('heal').onclick = () => {
  healOn = !healOn; $('heal').classList.toggle('on', healOn);
  $('heal').textContent = healOn ? '🫧 콕콕 켜짐 · 잡티를 톡!' : '🫧 콕콕 잡티 지우기';
  if (healOn && cmpOn) { cmpOn = false; layoutCmp(); }
  if (healOn) st('두 손가락으로 확대하고 잡티를 톡 눌러 주세요');
};

/* ---------- pointer ---------- */
const ptrs = new Map(); let gest = null;
function pinch() { const [a, b] = [...ptrs.values()]; return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }
ov.addEventListener('pointerdown', e => {
  if (!W || busy) return;
  ov.setPointerCapture(e.pointerId); e.preventDefault();
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (ptrs.size === 2 && mode !== 'crop') { const p = pinch(); gest = { t: 'pinch', d: p.d, x: p.x, y: p.y, s: zs }; drag = null; return; }
  if (ptrs.size > 1) return;
  const p = pt(e);
  if (mode === 'crop') { gest = { t: 'crop' }; drag = cropDown(p); }
  else if (mode === 'erase') { gest = { t: 'paint' }; lastPt = p; paint(p, p); }
  else if (cmpOn && zs === 1) { gest = { t: 'split' }; split = clamp(p.x / W, 0, 1); layoutCmp(); }
  else gest = { t: 'tap', x0: e.clientX, y0: e.clientY, tx0: tx, ty0: ty, moved: false, p };
});
ov.addEventListener('pointermove', e => {
  if (!ptrs.has(e.pointerId) || !gest) return;
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (gest.t === 'pinch') { if (ptrs.size < 2) return; const p = pinch(); zoomAt(p.x, p.y, gest.s * p.d / gest.d); tx += p.x - gest.x; ty += p.y - gest.y; gest.x = p.x; gest.y = p.y; zoomApply(); return; }
  const p = pt(e);
  if (gest.t === 'crop') { if (drag) cropMove(p); }
  else if (gest.t === 'paint') { paint(lastPt, p); lastPt = p; }
  else if (gest.t === 'split') { split = clamp(p.x / W, 0, 1); layoutCmp(); }
  else if (gest.t === 'tap') {
    const dx = e.clientX - gest.x0, dy = e.clientY - gest.y0;
    if (!gest.moved && Math.hypot(dx, dy) > 8) gest.moved = true;
    if (gest.moved && zs > 1) { tx = gest.tx0 + dx; ty = gest.ty0 + dy; zoomApply(); }
  }
});
const up = e => {
  if (!ptrs.has(e.pointerId)) return;
  ptrs.delete(e.pointerId);
  if (gest && gest.t === 'tap' && !gest.moved && e.type === 'pointerup' && mode === 'skin' && healOn && !busy) {
    const p = gest.p, r = val('hsize') / 2 * p.k;
    if (heal(p.x, p.y, r)) { ripple(p.x, p.y, r); render(); }
  }
  if (!ptrs.size) { gest = null; drag = null; }
};
ov.addEventListener('pointerup', up); ov.addEventListener('pointercancel', up);

/* ---------- undo / save / load ---------- */
function pushUndo(entry) {
  undoStack.push(entry || { kind: 'full', base: new Uint8ClampedArray(base), W, H });
  let full = 0;
  for (let i = undoStack.length - 1; i >= 0; i--) if (undoStack[i].kind === 'full' && ++full > 4) undoStack.splice(i, 1);
  while (undoStack.length > 40) undoStack.shift();
  $('undo').disabled = false;
}
$('undo').onclick = async () => {
  if (busy || !undoStack.length) return;
  const u = undoStack.pop();
  if (u.kind === 'region') { if (u.W === W && u.H === H && I) { restoreRegion(u); render(); } $('undo').disabled = !undoStack.length; return; }
  base = u.base; W = u.W; H = u.H; setSize(); zoomReset(); crop = null; if (mode === 'crop') setRatio(0);
  await analyze(); drawOv();
};

/* ---------- save ---------- */
let readyBlob = null, blobTimer = 0, blobTok = 0, saveUrl = null, toastT = 0;
const isIOS = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
function makeBlob() { return new Promise(res => { const c = document.createElement('canvas'); c.width = W; c.height = H; renderTo(c.getContext('2d'), true); c.toBlob(res, 'image/jpeg', 0.95); }); }
function scheduleBlob() { readyBlob = null; clearTimeout(blobTimer); const tok = ++blobTok; if (!I) return; blobTimer = setTimeout(async () => { const b = await makeBlob(); if (tok === blobTok) readyBlob = b; }, 900); }
function fileName() { const d = new Date(), p = n => String(n).padStart(2, '0'); return `광년이_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.jpg`; }
function toast(t) { const e = $('toast'); e.textContent = t; e.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => e.classList.remove('show'), 2200); }
function sparkle() { const b = $('save'); b.classList.remove('shine'); void b.offsetWidth; b.classList.add('shine'); setTimeout(() => b.classList.remove('shine'), 1200); }
function showSaveBox(blob) { if (saveUrl) URL.revokeObjectURL(saveUrl); saveUrl = URL.createObjectURL(blob); $('save-img').src = saveUrl; $('savebox').hidden = false; }
$('save').onclick = async () => {
  if (!I || busy) return;
  sparkle();
  let blob = readyBlob; const name = fileName();
  if (isIOS && navigator.canShare) {
    if (!blob) blob = await makeBlob();
    const file = new File([blob], name, { type: 'image/jpeg' });
    try { if (navigator.canShare({ files: [file] })) { await navigator.share({ files: [file] }); toast('완료! ✨'); return; } }
    catch (e) { if (e.name === 'AbortError') return; }
    showSaveBox(blob); return;
  }
  if (!blob) blob = await makeBlob();
  const url = URL.createObjectURL(blob), a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  toast('사진을 저장했어요 ✨');
};
$('save-close').onclick = () => { $('savebox').hidden = true; };
function loadFile(f) {
  if (!f || busy) return;
  const u = URL.createObjectURL(f), img = new Image();
  img.onload = async () => {
    URL.revokeObjectURL(u);
    const sc = Math.min(1, MAXW / Math.max(img.naturalWidth, img.naturalHeight));
    W = Math.round(img.naturalWidth * sc); H = Math.round(img.naturalHeight * sc);
    const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d');
    x.imageSmoothingQuality = 'high'; x.drawImage(img, 0, 0, W, H); base = x.getImageData(0, 0, W, H).data;
    setSize(); zoomReset(); undoStack.length = 0; crop = null; painted = false; I = null;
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
addEventListener('resize', () => { zoomApply(); drawOv(); });

/* ---------- start ---------- */
window.__app = { loadFile, get state() { return { W, H, busy, mode, ep, sessReady, faces: cache && cache.faces.length, person: !!(cache && cache.person) }; }, mask: () => mask, setCrop: c => { crop = c; } };
if (typeof FaceMesh === 'undefined') st('얼굴 인식을 못 불러왔어요. 피부색 기준으로만 보정돼요');
else { st('얼굴 인식 준비 중이에요…'); getSS().then(() => { if (!I) st('준비 완료! 사진을 골라 주세요'); }).catch(e => { console.warn(e); if (!I) st('일부 인식 기능을 못 불러왔어요. 피부색 기준으로 보정돼요'); }); }
try {
  if ('serviceWorker' in navigator && location.protocol === 'https:' && !location.hostname.endsWith('claudeusercontent.com')) {
    const had = !!navigator.serviceWorker.controller;
    navigator.serviceWorker.register('sw.js').catch(() => {});
    navigator.serviceWorker.addEventListener('controllerchange', () => { if (!had) return; if (!I) location.reload(); else toast('새 버전이 준비됐어요. 다음에 열면 바뀌어요'); });
  }
} catch (e) {}
layoutCmp();
}
