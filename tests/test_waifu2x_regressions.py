"""Regression tests for client-side local Waifu2x and local image background/sync."""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _latest_chat_core_source() -> Path:
    candidates = sorted(p for p in (ROOT / "static" / "js").glob("chat_core.v4.8.*.js") if ".min." not in p.name)
    assert candidates, "chat_core source file not found"
    return candidates[-1]


def test_waifu2x_registered_and_rejected_on_server_chat_stream():
    sys.path.insert(0, str(ROOT))
    import app as app_mod

    assert "waifu2x" in app_mod.ALL_VALID_MODEL_IDS
    assert app_mod.is_waifu2x_model_key("waifu2x")
    assert app_mod.is_local_tool_model_key("waifu2x")
    assert app_mod.is_local_tool_model_key("anime-denoise")
    assert app_mod.get_model_api_provider("waifu2x") == "local"

    meta = app_mod._mobile_model_metadata("waifu2x")
    assert meta["id"] == "waifu2x"
    assert meta["name"] == "Waifu2x (Local)"
    assert meta["provider"] == "local"
    assert meta["mode"] == "image"
    assert meta["selectable"] is True
    assert "local" in meta["capabilities"]

    # Ensure server /chat_stream explicitly rejects waifu2x (zero server-side inference).
    src = (ROOT / "server" / "routes_stream.py").read_text(encoding="utf-8")
    assert "if is_waifu2x_model_key(model_key):" in src
    assert "サーバーでは実行されません" in src


def test_local_model_save_route_registered_for_web_and_mobile():
    sys.path.insert(0, str(ROOT))
    import app as app_mod

    assert "save_local_model_turn" in app_mod.MOBILE_ENDPOINT_METHODS
    assert "POST" in app_mod.MOBILE_ENDPOINT_METHODS["save_local_model_turn"]

    rules = {r.rule for r in app_mod.app.url_map.iter_rules()}
    assert "/api/local_model/save" in rules

    # Logging schema parity across server, Web, Android.
    schema = json.loads((ROOT / "server" / "logging_schema.json").read_text(encoding="utf-8"))
    for ev in ("waifu2x.start", "waifu2x.fallback", "waifu2x.done", "waifu2x.cancelled", "waifu2x.error"):
        assert ev in schema["events"]
    assert "/api/local_model/save" in schema["routes"]

    act_js = (ROOT / "static" / "js" / "activity_log.js").read_text(encoding="utf-8")
    assert '"waifu2x.start"' in act_js
    assert '"waifu2x.fallback"' in act_js
    assert '"/api/local_model/save"' in act_js

    log_kt = (
        ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120"
        / "aiplayground" / "data" / "LogPolicy.kt"
    ).read_text(encoding="utf-8")
    assert '"waifu2x.start"' in log_kt
    assert '"waifu2x.fallback"' in log_kt
    assert '"/api/local_model/save"' in log_kt


def test_waifu2x_worker_math_and_catalog_via_node():
    worker_path = ROOT / "static" / "js" / "waifu2x_worker.js"
    script = f"""
const w = require({json.dumps(str(worker_path))});
const keys = Object.keys(w.MODEL_CATALOG);
if (keys.length !== 51) throw new Error('Expected 51 models, got ' + keys.length);
for (const k of keys) {{
  const m = w.MODEL_CATALOG[k];
  if (!/^[0-9a-f]{{64}}$/.test(m.sha256)) throw new Error('Invalid sha256 for ' + k);
  if (m.size <= 0) throw new Error('Invalid size for ' + k);
}}
// Normalization rules
const c = w.normalizeOptions({{ arch: 'cunet', style: 'photo', scale: 4, noise: -1 }});
if (c.arch !== 'cunet' || c.style !== 'art' || c.scale !== 2 || c.noise !== -1) {{
  throw new Error('Bad cunet normalization: ' + JSON.stringify(c));
}}
const s1 = w.normalizeOptions({{ arch: 'swin_unet', style: 'art', scale: 1, noise: -1 }});
if (s1.noise !== 1) throw new Error('1x without noise must default to 1');

// SeamBlending config check (swin_unet 2x)
const cfg = w.createSeamConfig(256, 256, 2, 16, 112, 8);
if (cfg.yW !== 512 || cfg.yH !== 512 || cfg.outTileSize !== 192) {{
  throw new Error('Bad seam config: ' + JSON.stringify(cfg));
}}
const bf = w.createBlendFilter(cfg.outTileSize, 8);
if (!bf || bf.length !== 192 * 192) throw new Error('Bad blend filter length');
if (Math.abs(bf[0] - 1 / 9) > 1e-5) throw new Error('Bad corner blend weight: ' + bf[0]);
if (Math.abs(bf[96 * 192 + 96] - 1.0) > 1e-5) throw new Error('Bad center blend weight');

// Large bucketed tile sizing, FP16 converter, and symbolic dim parser
const swinEntry = w.resolveModelEntry({{ arch: 'swin_unet', style: 'art', scale: 2, noise: 1 }});
const optSwin = w.chooseOptimalTileSize(swinEntry, 'webgpu', 512, 512);
if ((optSwin - 16) % 48 !== 0 || optSwin !== 400) throw new Error('Bad adaptive swin tile: ' + optSwin);
const optSwinMid = w.chooseOptimalTileSize(swinEntry, 'webgpu', 280, 280);
if (optSwinMid !== 304) throw new Error('Bad mid swin tile: ' + optSwinMid);
const optSwinSmall = w.chooseOptimalTileSize(swinEntry, 'webgpu', 96, 96);
if (optSwinSmall !== 112) throw new Error('Bad small swin tile: ' + optSwinSmall);
const cunetEntry = w.resolveModelEntry({{ arch: 'cunet', style: 'art', scale: 2, noise: 1 }});
const optCunet = w.chooseOptimalTileSize(cunetEntry, 'webgpu', 1024, 1024);
if (optCunet % 4 !== 0 || optCunet < 256) throw new Error('Bad adaptive cunet tile: ' + optCunet);

// FP16 scalar conversion & ONNX ModelProto FP32->FP16 conversion
if (w.floatToHalfBits(0) !== 0x0000) throw new Error('Bad half 0');
if (w.floatToHalfBits(1.0) !== 0x3c00) throw new Error('Bad half 1.0');
if (w.floatToHalfBits(-2.0) !== 0xc000) throw new Error('Bad half -2.0');
if (w.floatToHalfBits(100000.0) !== 0x7bff) throw new Error('Bad half +clamp');
if (w.floatToHalfBits(-100000.0) !== 0xfbff) throw new Error('Bad half -clamp');
const pbLd = (fn, payload) => {{
  const out = [(fn << 3) | 2];
  let v = payload.length;
  while (v >= 0x80) {{ out.push((v & 0x7f) | 0x80); v >>>= 7; }}
  out.push(v);
  return Buffer.concat([Buffer.from(out), payload]);
}};
const pbVar = (fn, v) => Buffer.from([(fn << 3) & 0xff, v & 0x7f]);
const pbVi = (nm) => Buffer.concat([pbLd(1, Buffer.from(nm)), pbLd(2, pbLd(1, pbVar(1, 1)))]);
const f32Raw = Buffer.alloc(8);
f32Raw.writeFloatLE(1.0, 0);
f32Raw.writeFloatLE(-2.0, 4);
const initProto = Buffer.concat([pbVar(1, 2), pbVar(2, 1), pbLd(8, Buffer.from('w')), pbLd(9, f32Raw)]);
const nodeProto = Buffer.concat([pbLd(1, Buffer.from('x')), pbLd(1, Buffer.from('w')), pbLd(2, Buffer.from('y')), pbLd(4, Buffer.from('Conv'))]);
const fp32Model = pbLd(7, Buffer.concat([pbLd(1, nodeProto), pbLd(5, initProto), pbLd(11, pbVi('x')), pbLd(12, pbVi('y'))]));
const fp16Model = Buffer.from(w.convertOnnxToFp16(fp32Model));
const fp16Str = fp16Model.toString('latin1');
if (!fp16Str.includes('__fp16_cast_in') || !fp16Str.includes('__fp16_cast_out')) {{
  throw new Error('Missing FP16 cast wrapper nodes');
}}
if (!fp16Model.includes(Buffer.from([0x00, 0x3c, 0x00, 0xc0]))) {{
  throw new Error('Missing FP16 converted raw initializer bytes');
}}
const pbDimP = (s) => pbLd(1, pbLd(2, Buffer.from(s)));
const pbDimV = (n) => pbLd(1, Buffer.from([0x08, n]));
const shapeBuf = Buffer.concat([pbDimP('batch_size'), pbDimV(3), pbDimP('input_height'), pbDimP('input_width')]);
const modelBuf = pbLd(7, pbLd(11, Buffer.concat([pbLd(1, Buffer.from('x')), pbLd(2, pbLd(1, pbLd(2, shapeBuf)))])));
const sym = w.readOnnxPrimaryInputSymbolicDims(new Uint8Array(modelBuf), 'x');
if (sym.batchDim !== 'batch_size' || sym.heightDim !== 'input_height' || sym.widthDim !== 'input_width') {{
  throw new Error('Bad symbolic dims: ' + JSON.stringify(sym));
}}

// Any positive dimensions (tiny 1x1 up to ultra high-res outputs) must be allowed.
w.validateDimensions(1, 1, 2);
w.validateDimensions(8, 8, 4);
w.validateDimensions(15, 16, 2);
w.validateDimensions(4096, 4096, 2);
w.validateDimensions(4096, 4096, 4);
w.validateDimensions(8192, 8192, 2);

// Non-positive or invalid dimensions must still be rejected.
for (const [bw, bh, bs] of [[0, 64, 2], [64, 0, 2], [-10, 64, 2], [64, 64, 0]]) {{
  let threw = false;
  try {{ w.validateDimensions(bw, bh, bs); }} catch (_) {{ threw = true; }}
  if (!threw) throw new Error('Expected invalid dimensions to throw: ' + [bw, bh, bs].join('x'));
}}

// Alpha bleed check
const rgba = new Uint8ClampedArray([
  200, 100, 50, 255,   0, 0, 0, 0,
  200, 100, 50, 255,   0, 0, 0, 0,
]);
const bled = w.bleedTransparentRgb(rgba, 2, 2);
if (!bled.hasAlpha || bled.rgb[4] !== 200 || bled.rgb[5] !== 100 || bled.rgb[6] !== 50 || bled.rgb[7] !== 0) {{
  throw new Error('Alpha edge bleed failed');
}}

(async () => {{
  // Streaming PNG encoder (RGB & RGBA with bilinear alpha upscale)
  const testRgb = async (disableCompressionStream) => {{
    const origCS = globalThis.CompressionStream;
    if (disableCompressionStream) globalThis.CompressionStream = undefined;
    try {{
      const enc = w.createStreamingPngEncoder(3, 2, false);
      const strip = new Float32Array([
        1.0, 0.0, 0.0,   0.0, 1.0, 0.0,   0.0, 0.0, 1.0,
        0.5, 0.5, 0.5,   1.0, 1.0, 0.0,   0.0, 1.0, 1.0,
      ]);
      const raw = new Uint8Array(3 * 3);
      const scan0 = new Uint8Array(1 + 3 * 3);
      const scan1 = new Uint8Array(1 + 3 * 3);
      w.encodeStripRowSubFilter(strip, 0, 3, 0, raw, scan0, false, null, 3, 2, 1, null);
      w.encodeStripRowSubFilter(strip, 1, 3, 1, raw, scan1, false, null, 3, 2, 1, null);
      await enc.write(scan0);
      await enc.write(scan1);
      const out = await enc.finish();
      const buf = out instanceof Uint8Array ? out : new Uint8Array(await out.arrayBuffer());
      return Buffer.from(buf).toString('base64');
    }} finally {{
      globalThis.CompressionStream = origCS;
    }}
  }};

  const testRgba2x = async () => {{
    const inW = 2, inH = 2, scale = 2, outW = 4, outH = 4;
    const orig = new Uint8ClampedArray([
      10, 20, 30, 0,    40, 50, 60, 255,
      70, 80, 90, 128,  100, 110, 120, 255,
    ]);
    const alphaX = w.buildAlphaBilinearX(inW, outW, scale);
    const strip = new Float32Array(outW * outH * 3);
    for (let i = 0; i < outW * outH; i++) {{
      strip[i * 3] = 0.2;
      strip[i * 3 + 1] = 0.4;
      strip[i * 3 + 2] = 0.6;
    }}
    const enc = w.createStreamingPngEncoder(outW, outH, true);
    const raw = new Uint8Array(outW * 4);
    for (let y = 0; y < outH; y++) {{
      const scan = new Uint8Array(1 + outW * 4);
      w.encodeStripRowSubFilter(strip, y, outW, y, raw, scan, true, orig, inW, inH, scale, alphaX);
      await enc.write(scan);
    }}
    const out = await enc.finish();
    const buf = out instanceof Uint8Array ? out : new Uint8Array(await out.arrayBuffer());
    return Buffer.from(buf).toString('base64');
  }};

  const payload = {{
    rgb: await testRgb(false),
    rgbFallback: await testRgb(true),
    rgba2x: await testRgba2x(),
  }};
  console.log(JSON.stringify(payload));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node check failed:\n{res.stdout}\n{res.stderr}"

    import base64

    def decode_and_verify_png(png_bytes: bytes):
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        pos = 8
        ihdr = None
        idat = bytearray()
        saw_iend = False
        while pos < len(png_bytes):
            length, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
            data = png_bytes[pos + 8 : pos + 8 + length]
            (crc_actual,) = struct.unpack(">I", png_bytes[pos + 8 + length : pos + 12 + length])
            crc_expected = zlib.crc32(ctype + data) & 0xFFFFFFFF
            assert crc_actual == crc_expected, f"CRC mismatch for {ctype}"
            if ctype == b"IHDR":
                ihdr = struct.unpack(">IIBBBBB", data)
            elif ctype == b"IDAT":
                idat.extend(data)
            elif ctype == b"IEND":
                saw_iend = True
            pos += 12 + length
        assert ihdr is not None and saw_iend
        width, height, bit_depth, color_type, comp, filt, interlace = ihdr
        assert (bit_depth, comp, filt, interlace) == (8, 0, 0, 0)
        bpp = 4 if color_type == 6 else 3
        raw_stream = zlib.decompress(bytes(idat))
        stride = 1 + width * bpp
        assert len(raw_stream) == height * stride
        pixels = bytearray()
        for y in range(height):
            row = raw_stream[y * stride : (y + 1) * stride]
            assert row[0] == 1  # Sub filter
            out_row = bytearray(width * bpp)
            for i in range(width * bpp):
                left = out_row[i - bpp] if i >= bpp else 0
                out_row[i] = (row[1 + i] + left) & 0xFF
            pixels.extend(out_row)
        return width, height, color_type, bytes(pixels)

    out_map = json.loads(res.stdout.strip())
    expected_rgb = bytes([
        255, 0, 0,   0, 255, 0,   0, 0, 255,
        128, 128, 128, 255, 255, 0, 0, 255, 255,
    ])
    for key in ("rgb", "rgbFallback"):
        w, h, ct, px = decode_and_verify_png(base64.b64decode(out_map[key]))
        assert (w, h, ct) == (3, 2, 2)
        assert px == expected_rgb

    w, h, ct, px = decode_and_verify_png(base64.b64decode(out_map["rgba2x"]))
    assert (w, h, ct) == (4, 4, 6)
    # Corner alphas must match original corners (top-left=0, top-right=255, bottom-left=128, bottom-right=255).
    assert px[3] == 0
    assert px[3 * 4 + 3] == 255
    assert px[(3 * 4 + 0) * 4 + 3] == 128
    assert px[(3 * 4 + 3) * 4 + 3] == 255
    # Center pixels must be smoothly interpolated between corners.
    assert 0 < px[(0 * 4 + 1) * 4 + 3] < 255


def test_web_and_android_waifu2x_catalog_sha256_parity():
    worker_js = (ROOT / "static" / "js" / "waifu2x_worker.js").read_text(encoding="utf-8")
    kt_cat = (
        ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120"
        / "aiplayground" / "data" / "Waifu2xCatalog.kt"
    ).read_text(encoding="utf-8")

    js_hashes = set(re.findall(r'"sha256":\s*"([0-9a-f]{64})"', worker_js))
    kt_hashes = set(re.findall(r'sha256\s*=\s*"([0-9a-f]{64})"', kt_cat))
    assert len(js_hashes) == 51
    assert js_hashes == kt_hashes


def test_web_ui_background_and_sync_wiring():
    gen_html = (ROOT / "templates" / "chat" / "composer_gen_image.html").read_text(encoding="utf-8")
    for elem_id in ("waifu2x-options", "waifu2x-arch", "waifu2x-style", "waifu2x-scale", "waifu2x-noise", "waifu2x-clear-cache-btn"):
        assert f'id="{elem_id}"' in gen_html

    denoise_html = (ROOT / "templates" / "chat" / "overlay_anime_denoise.html").read_text(encoding="utf-8")
    assert 'id="anime-denoise-bg-btn"' in denoise_html
    assert 'id="anime-denoise-sync-chat-btn"' in denoise_html

    chat_core = _latest_chat_core_source().read_text(encoding="utf-8")
    assert "sendWaifu2xLocalMessage" in chat_core
    assert "waifu2xLocalFiles" in chat_core
    assert "isWaifu2xModel" in chat_core

    for asset in (
        "static/js/waifu2x.min.js",
        "static/js/waifu2x_worker.min.js",
        "static/js/local_image_sync.min.js",
        "static/js/anime_denoise.min.js",
    ):
        assert (ROOT / asset).is_file(), f"Missing minified asset: {asset}"


def test_android_manifest_and_serverless_defaults_include_waifu2x_and_bg_service():
    manifest = (ROOT / "android" / "app" / "src" / "main" / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert ".Waifu2xOverlayActivity" in manifest
    assert 'android:label="Waifu2xで高画質化"' in manifest
    assert ".LocalImageProcessingService" in manifest

    defaults = json.loads(
        (ROOT / "android" / "app" / "src" / "main" / "assets" / "serverless-defaults.json").read_text(encoding="utf-8")
    )
    model_ids = {m["id"]: m for m in defaults["models"]}
    assert "waifu2x" in model_ids
    assert model_ids["waifu2x"]["selectable"] is True
    assert model_ids["waifu2x"]["provider"] == "local"

    android_only = (ROOT / "android" / "ANDROID_ONLY.md").read_text(encoding="utf-8")
    assert "Waifu2xの共有シート連携" in android_only
    assert "Waifu2xのGPU最大活用モードと大容量画像処理" in android_only
    assert "画像のローカル処理のバックグラウンド継続" in android_only
    assert 'android:largeHeap="true"' in manifest


def test_android_ncnn_native_and_fp16_wiring():
    cmake = (ROOT / "android" / "app" / "src" / "main" / "cpp" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'set(NCNN_TAG "20261020")' in cmake
    assert 'EXPECTED_HASH "SHA256=${NCNN_SHA256}"' in cmake
    assert "waifu2x_ncnn" in cmake

    jni_cpp = (ROOT / "android" / "app" / "src" / "main" / "cpp" / "waifu2x_ncnn_jni.cpp").read_text(encoding="utf-8")
    assert "Waifu2xNcnnNative_nativeProcessImage" in jni_cpp
    assert "support_fp16_storage" in jni_cpp
    assert "support_fp16_arithmetic" in jni_cpp
    assert "use_parallel_gpu" in jni_cpp
    assert "Waifu2xNcnnNative_nativeInitDawnCache" in jni_cpp
    assert "Waifu2xNcnnNative_nativeGetVulkanVendorId" in jni_cpp
    assert "Waifu2xNcnnNative_nativeGetVulkanMaxStorageBufMb" in jni_cpp

    gradle = (ROOT / "android" / "app" / "build.gradle.kts").read_text(encoding="utf-8")
    assert "externalNativeBuild" in gradle
    assert "src/main/cpp/CMakeLists.txt" in gradle

    data_dir = ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "data"
    for name in ("Waifu2xNcnnCatalog.kt", "Waifu2xNcnnNative.kt", "Waifu2xNcnnRunner.kt", "Waifu2xLogging.kt", "OnnxFp16Converter.kt"):
        assert (data_dir / name).is_file(), f"Missing Android acceleration file: {name}"

    session_utils = (data_dir / "LocalOnnxSessionUtils.kt").read_text(encoding="utf-8")
    for key in (
        "ep.webgpuexecutionprovider.uniformBufferCacheMode",
        "ep.webgpuexecutionprovider.defaultBufferCacheMode",
        "ep.webgpuexecutionprovider.maxNumPendingDispatches",
        "ep.webgpuexecutionprovider.enableGraphCapture",
        "ep.webgpuexecutionprovider.dawnCacheInterface",
        "optimization.enable_gelu_approximation",
        "inspectOptimizedOnnxGraph",
    ):
        assert key in session_utils, f"Missing WebGPU optimization or inspection wiring: {key}"


def test_web_fp16_converter_preserves_static_subgraph_for_constant_folding():
    script = r"""
const assert = require('assert');
const w = require('./static/js/waifu2x_worker.js');

function varint(n) {
  const out = [];
  let v = n >>> 0;
  while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v >>>= 7; }
  out.push(v);
  return Buffer.from(out);
}
function ld(fn, buf) {
  return Buffer.concat([varint((fn << 3) | 2), varint(buf.length), buf]);
}
function vi(fn, v) {
  return Buffer.concat([varint(fn << 3), varint(v)]);
}
function str(fn, s) {
  return ld(fn, Buffer.from(s, 'utf8'));
}
function tensorF32(name, vals) {
  const raw = Buffer.alloc(vals.length * 4);
  vals.forEach((v, i) => raw.writeFloatLE(v, i * 4));
  const parts = [vi(1, vals.length), vi(2, 1)];
  if (name) parts.push(str(8, name));
  parts.push(ld(9, raw));
  return Buffer.concat(parts);
}
function attrTensor(name, tbuf) {
  return Buffer.concat([str(1, name), ld(5, tbuf), vi(20, 4)]);
}
function attrInt(name, val) {
  return Buffer.concat([str(1, name), vi(3, val), vi(20, 2)]);
}
function valueInfo(name) {
  return Buffer.concat([str(1, name), ld(2, ld(1, vi(1, 1)))]);
}

// Graph mimicking SwinUNet:
// Static branch: Shape(x) -> Cast(to=FLOAT) -> Pow(static_exp) => static_scale (kept FP32 + boundary Cast to FP16)
// Dynamic branch: Mul(x, static_scale) + Add(dyn_const) => y (all FP16)
const shapeNode = Buffer.concat([str(1, 'x'), str(2, 's0'), str(4, 'Shape')]);
const castNode = Buffer.concat([str(1, 's0'), str(2, 's1'), str(4, 'Cast'), ld(5, attrInt('to', 1))]);
const staticConst = Buffer.concat([str(2, 'c_exp'), str(4, 'Constant'), ld(5, attrTensor('value', tensorF32('', [-0.5])))]);
const powNode = Buffer.concat([str(1, 's1'), str(1, 'c_exp'), str(2, 'scale'), str(4, 'Pow')]);
const dynConst = Buffer.concat([str(2, 'c_bias'), str(4, 'Constant'), ld(5, attrTensor('value', tensorF32('', [1.0])))]);
const mulNode = Buffer.concat([str(1, 'x'), str(1, 'scale'), str(2, 'm0'), str(4, 'Mul')]);
const addNode = Buffer.concat([str(1, 'm0'), str(1, 'c_bias'), str(2, 'y'), str(4, 'Add')]);

const graph = Buffer.concat([
  ld(1, shapeNode), ld(1, castNode), ld(1, staticConst), ld(1, powNode),
  ld(1, dynConst), ld(1, mulNode), ld(1, addNode),
  ld(11, valueInfo('x')), ld(12, valueInfo('y')),
]);
const model = ld(7, graph);
const fp16 = Buffer.from(w.convertOnnxToFp16(model));
const txt = fp16.toString('latin1');

assert.ok(txt.includes('__fp16_cast_in'), 'input cast missing');
assert.ok(txt.includes('__fp16_cast_out'), 'output cast missing');
assert.ok(txt.includes('__fp16_static_scale'), 'static boundary cast missing');
assert.ok(!txt.includes('__fp16_static_c_bias'), 'dynamic-only constant should convert directly to FP16 without boundary cast');
// Static Cast(to=FLOAT=1) must remain FLOAT (0x18 0x01 inside castNode), not FLOAT16 (0x18 0x0a)
assert.ok(fp16.includes(castNode), 'static Cast(to=FLOAT) must stay untouched for CPU ConstantFolding');
console.log('OK');
"""
    res = subprocess.run(["node", "-e", script], cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    assert res.stdout.strip() == "OK"


