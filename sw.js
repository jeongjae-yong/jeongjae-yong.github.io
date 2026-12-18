const V='bojeong-v4';
const CORE=['./', 'index.html', 'app.js', 'manifest.webmanifest', 'PretendardVariable.woff2', 'icon-192.png', 'icon-512.png', 'face_mesh.js', 'face_mesh_assets_data.txt', 'face_mesh_binarypb.txt', 'face_mesh_solution_packed_assets_loader.js', 'face_mesh_solution_simd_wasm_bin.js', 'face_mesh_solution_simd_wasm_bin.wasm', 'face_mesh_solution_wasm_bin.js', 'face_mesh_solution_wasm_bin.wasm', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm', 'ort.webgpu.min.js', 'selfie_segmentation.js', 'selfie_segmentation_binarypb.txt', 'selfie_segmentation_landscape_tflite.txt', 'selfie_segmentation_solution_simd_wasm_bin.js', 'selfie_segmentation_solution_simd_wasm_bin.wasm', 'selfie_segmentation_solution_wasm_bin.js', 'selfie_segmentation_solution_wasm_bin.wasm', 'selfie_segmentation_tflite.txt'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(V).then(c=>c.addAll(CORE)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==V&&k!=='bojeong-model').map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);
  if(e.request.method!=='GET'||u.origin!==location.origin)return;
  const model=/\/lama\.\d\.txt$/.test(u.pathname);
  e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(r=>r||fetch(e.request).then(res=>{
    if(res.ok){const cl=res.clone();caches.open(model?'bojeong-model':V).then(c=>c.put(e.request,cl))}
    return res;
  }).catch(()=>caches.match('./'))));
});
