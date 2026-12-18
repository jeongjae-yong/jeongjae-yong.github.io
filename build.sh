#!/usr/bin/env bash
# 광년이 앱 조립: 소스 파일 + 공식 배포처(npm, Hugging Face)에서 받은 라이브러리·모델을 _site 폴더에 모은다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/_site"
WORK="$(mktemp -d)"
rm -rf "$OUT"; mkdir -p "$OUT"
cp "$ROOT"/index.html "$ROOT"/app.js "$ROOT"/sw.js "$ROOT"/manifest.webmanifest "$OUT"/
for s in 192 512; do python3 -c "import cairosvg,sys; cairosvg.svg2png(url=sys.argv[1], write_to=sys.argv[2], output_width=int(sys.argv[3]), output_height=int(sys.argv[3]))" "$ROOT/icon.svg" "$OUT/icon-$s.png" $s; done

cd "$WORK"
npm pack --silent @mediapipe/face_mesh@0.4.1633559619 @mediapipe/selfie_segmentation@0.1.1675465747 onnxruntime-web@1.31.1 pretendard@1.3.9 >/dev/null
for f in *.tgz; do d="${f%.tgz}"; mkdir -p "$d"; tar xzf "$f" -C "$d"; done

FM=mediapipe-face_mesh-0.4.1633559619/package
cp $FM/face_mesh.js $FM/face_mesh_solution_packed_assets_loader.js $FM/face_mesh_solution_simd_wasm_bin.js $FM/face_mesh_solution_simd_wasm_bin.wasm $FM/face_mesh_solution_wasm_bin.js $FM/face_mesh_solution_wasm_bin.wasm "$OUT"/
cp $FM/face_mesh.binarypb "$OUT"/face_mesh_binarypb.txt
cp $FM/face_mesh_solution_packed_assets.data "$OUT"/face_mesh_assets_data.txt

SS=mediapipe-selfie_segmentation-0.1.1675465747/package
cp $SS/selfie_segmentation.js $SS/selfie_segmentation_solution_simd_wasm_bin.js $SS/selfie_segmentation_solution_simd_wasm_bin.wasm $SS/selfie_segmentation_solution_wasm_bin.js $SS/selfie_segmentation_solution_wasm_bin.wasm "$OUT"/
cp $SS/selfie_segmentation.binarypb "$OUT"/selfie_segmentation_binarypb.txt
cp $SS/selfie_segmentation.tflite "$OUT"/selfie_segmentation_tflite.txt
cp $SS/selfie_segmentation_landscape.tflite "$OUT"/selfie_segmentation_landscape_tflite.txt

ORT=onnxruntime-web-1.31.1/package/dist
cp $ORT/ort.webgpu.min.js $ORT/ort-wasm-simd-threaded.asyncify.mjs $ORT/ort-wasm-simd-threaded.asyncify.wasm "$OUT"/
cp pretendard-1.3.9/package/dist/web/variable/woff2/PretendardVariable.woff2 "$OUT"/

curl -sSL -o lama_fp32.onnx "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"
echo "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6  lama_fp32.onnx" | sha256sum -c -
python3 "$ROOT"/fp16.py lama_fp32.onnx lama_f16.onnx
split -b 22000000 -d -a 1 lama_f16.onnx "$OUT"/lama.
for f in "$OUT"/lama.?; do mv "$f" "$f.txt"; done

rm -rf "$WORK"
ls -la "$OUT"
