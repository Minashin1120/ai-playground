"""Regression tests for client-side local Real-ESRGAN (Server, Web, Android parity)."""
from __future__ import annotations

import base64
import json
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _latest_chat_core_source() -> Path:
    candidates = sorted(p for p in (ROOT / "static" / "js").glob("chat_core.v4.8.*.js") if ".min." not in p.name)
    assert candidates, "chat_core source file not found"
    return candidates[-1]


def test_realesrgan_registered_and_rejected_on_server_chat_stream():
    sys.path.insert(0, str(ROOT))
    import app as app_mod

    assert "realesrgan" in app_mod.ALL_VALID_MODEL_IDS
    assert app_mod.is_realesrgan_model_key("realesrgan")
    assert app_mod.is_local_tool_model_key("realesrgan")
    assert app_mod.get_model_api_provider("realesrgan") == "local"

    meta = app_mod._mobile_model_metadata("realesrgan")
    assert meta["id"] == "realesrgan"
    assert meta["name"] == "Real-ESRGAN (Local)"
    assert meta["provider"] == "local"
    assert meta["mode"] == "image"
    assert meta["selectable"] is True
    assert "local" in meta["capabilities"]

    # Server /chat_stream must explicitly reject realesrgan (zero server-side inference).
    src = (ROOT / "server" / "routes_stream.py").read_text(encoding="utf-8")
    assert "if is_realesrgan_model_key(model_key):" in src
    assert "Real-ESRGAN は端末内ローカル処理専用モデルです" in src

    # Prompt options & pricing registered.
    bf_src = (ROOT / "server" / "routes_browser_fast.py").read_text(encoding="utf-8")
    for key in ("realesrgan_model", "realesrgan_outscale", "realesrgan_denoise"):
        assert f"'{key}'" in bf_src

    pricing = json.loads((ROOT / "static" / "model_pricing.json").read_text(encoding="utf-8"))
    assert pricing["models"]["realesrgan"]["provider"] == "local"
    assert pricing["models"]["realesrgan"]["image_rates"]["generate"] == 0


def test_realesrgan_logging_schema_parity():
    schema = json.loads((ROOT / "server" / "logging_schema.json").read_text(encoding="utf-8"))
    for ev in ("realesrgan.start", "realesrgan.done", "realesrgan.cancelled", "realesrgan.error"):
        assert ev in schema["events"]

    act_js = (ROOT / "static" / "js" / "activity_log.js").read_text(encoding="utf-8")
    for ev in ("realesrgan.start", "realesrgan.done", "realesrgan.cancelled", "realesrgan.error"):
        assert f'"{ev}"' in act_js

    log_kt = (
        ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120"
        / "aiplayground" / "data" / "LogPolicy.kt"
    ).read_text(encoding="utf-8")
    for ev in ("realesrgan.start", "realesrgan.done", "realesrgan.cancelled", "realesrgan.error"):
        assert f'"{ev}"' in log_kt


def test_realesrgan_worker_math_catalog_resampler_and_png_via_node():
    worker_path = ROOT / "static" / "js" / "realesrgan_worker.js"
    script = f"""
const w = require({json.dumps(str(worker_path))});
const keys = Object.keys(w.MODEL_CATALOG);
if (keys.length !== 5) throw new Error('Expected 5 models, got ' + keys.length);
for (const k of keys) {{
  const m = w.MODEL_CATALOG[k];
  if (!/^[0-9a-f]{{64}}$/.test(m.sha256)) throw new Error('Invalid sha256 for ' + k);
  if (m.size <= 0) throw new Error('Invalid size for ' + k);
  if (!m.url.startsWith('https://huggingface.co/')) throw new Error('Invalid url for ' + k);
  if (m.netScale !== 2 && m.netScale !== 4) throw new Error('Invalid netScale for ' + k);
}}

// Normalization rules
const d = w.normalizeOptions({{}});
if (d.model !== 'realesr-general-x4v3' || d.outscale !== 'auto' || d.effectiveScale !== 4 || d.denoise !== 1.0) {{
  throw new Error('Bad default normalization: ' + JSON.stringify(d));
}}
const x2 = w.normalizeOptions({{ model: 'RealESRGAN_x2plus', outscale: 'auto', denoise: -5 }});
if (x2.model !== 'RealESRGAN_x2plus' || x2.effectiveScale !== 2 || x2.denoise !== 0) {{
  throw new Error('Bad x2plus normalization: ' + JSON.stringify(x2));
}}
const custom = w.normalizeOptions({{ model: 'RealESRGAN_x4plus_anime_6B', outscale: '2', denoise: 0.5 }});
if (custom.outscale !== '2' || custom.effectiveScale !== 2 || custom.denoise !== 0.5) {{
  throw new Error('Bad custom outscale normalization: ' + JSON.stringify(custom));
}}

// Tile config & crop/blend checks
for (const tier of ['compact', 'medium', 'heavy']) {{
  for (const backend of ['webgpu', 'wasm']) {{
    const ts = w.chooseTileSize(tier, backend, 512, 512);
    if (!w.isValidTileSize(ts) || ts % 16 !== 0) throw new Error('Invalid tileSize ' + ts);
  }}
}}
const cfg = w.createTileConfig(256, 256, 4, 128, 12, 4);
if (cfg.yW !== 1024 || cfg.yH !== 1024 || cfg.outputCrop !== 48 || cfg.blendSize !== 16 || cfg.outTileSize !== 416) {{
  throw new Error('Bad tile config: ' + JSON.stringify(cfg));
}}
const bf = w.createBlendFilter(cfg.outTileSize, cfg.blendSize);
if (!bf || bf.length !== 416 * 416) throw new Error('Bad blend filter length');
if (Math.abs(bf[0] - 1 / 17) > 1e-5) throw new Error('Bad corner blend weight: ' + bf[0]);
if (Math.abs(bf[208 * 416 + 208] - 1.0) > 1e-5) throw new Error('Bad center blend weight');

// Dimension validation (no arbitrary cap)
w.validateDimensions(1, 1, 4);
w.validateDimensions(4096, 4096, 4);
for (const [bw, bh, bs] of [[0, 64, 4], [64, 0, 4], [-10, 64, 2], [64, 64, 0]]) {{
  let threw = false;
  try {{ w.validateDimensions(bw, bh, bs); }} catch (_) {{ threw = true; }}
  if (!threw) throw new Error('Expected invalid dimensions to throw');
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
  // Streaming Lanczos-3 row resampler tests across downscale & upscale ratios
  for (const [srcW, srcH, dstW, dstH] of [[16, 16, 8, 8], [16, 16, 12, 12], [16, 16, 4, 4], [8, 8, 16, 16]]) {{
    const resampler = w.createStreamingRowResampler(srcW, srcH, dstW, dstH);
    const emitted = [];
    const constRow = new Float32Array(srcW * 3);
    for (let x = 0; x < srcW; x++) {{
      constRow[x * 3] = 0.25;
      constRow[x * 3 + 1] = 0.5;
      constRow[x * 3 + 2] = 0.75;
    }}
    for (let sy = 0; sy < srcH; sy++) {{
      await resampler.pushRow(sy, constRow, 0, async (dy, outRow) => {{
        emitted.push(dy);
        for (let dx = 0; dx < dstW; dx++) {{
          if (Math.abs(outRow[dx * 3] - 0.25) > 1e-3 ||
              Math.abs(outRow[dx * 3 + 1] - 0.5) > 1e-3 ||
              Math.abs(outRow[dx * 3 + 2] - 0.75) > 1e-3) {{
            throw new Error('Resampler constant-color drift at ' + [srcW, srcH, dstW, dstH].join('x'));
          }}
        }}
      }});
    }}
    if (emitted.length !== dstH || resampler.getEmittedCount() !== dstH) {{
      throw new Error('Resampler emitted ' + emitted.length + ' rows, expected ' + dstH);
    }}
  }}

  // Streaming PNG encoder (RGB & RGBA 2x)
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
      w.encodeStripRowSubFilter(strip, 0, 3, 0, 2, raw, scan0, false, null, 3, 2, null);
      w.encodeStripRowSubFilter(strip, 9, 3, 1, 2, raw, scan1, false, null, 3, 2, null);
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
    const inW = 2, inH = 2, outW = 4, outH = 4;
    const orig = new Uint8ClampedArray([
      10, 20, 30, 0,    40, 50, 60, 255,
      70, 80, 90, 128,  100, 110, 120, 255,
    ]);
    const alphaX = w.buildAlphaBilinearX(inW, outW, 2);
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
      w.encodeStripRowSubFilter(strip, y * outW * 3, outW, y, outH, raw, scan, true, orig, inW, inH, alphaX);
      await enc.write(scan);
    }}
    const out = await enc.finish();
    const buf = out instanceof Uint8Array ? out : new Uint8Array(await out.arrayBuffer());
    return Buffer.from(buf).toString('base64');
  }};

  console.log(JSON.stringify({{
    rgb: await testRgb(false),
    rgbFallback: await testRgb(true),
    rgba2x: await testRgba2x(),
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node check failed:\n{res.stdout}\n{res.stderr}"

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
            assert row[0] == 1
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
    assert px[3] == 0
    assert px[3 * 4 + 3] == 255
    assert px[(3 * 4 + 0) * 4 + 3] == 128
    assert px[(3 * 4 + 3) * 4 + 3] == 255
    assert 0 < px[(0 * 4 + 1) * 4 + 3] < 255


def test_web_and_android_realesrgan_catalog_sha256_and_url_parity():
    worker_js = (ROOT / "static" / "js" / "realesrgan_worker.js").read_text(encoding="utf-8")
    kt_cat = (
        ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120"
        / "aiplayground" / "data" / "RealEsrganCatalog.kt"
    ).read_text(encoding="utf-8")

    js_hashes = set(re.findall(r"sha256:\s*'([0-9a-f]{64})'", worker_js))
    kt_hashes = set(re.findall(r'sha256\s*=\s*"([0-9a-f]{64})"', kt_cat))
    assert len(js_hashes) == 5
    assert js_hashes == kt_hashes

    js_urls = set(re.findall(r"url:\s*'(https://huggingface\.co/[^']+)'", worker_js))
    kt_urls = set(re.findall(r'url\s*=\s*"(https://huggingface\.co/[^"]+)"', kt_cat))
    assert len(js_urls) == 5
    assert js_urls == kt_urls


def test_web_realesrgan_ui_and_assets_wiring():
    gen_html = (ROOT / "templates" / "chat" / "composer_gen_image.html").read_text(encoding="utf-8")
    for elem_id in (
        "realesrgan-options",
        "realesrgan-model",
        "realesrgan-outscale",
        "realesrgan-denoise",
        "realesrgan-clear-cache-btn",
    ):
        assert f'id="{elem_id}"' in gen_html

    scripts_html = (ROOT / "templates" / "chat" / "scripts.html").read_text(encoding="utf-8")
    assert "realesrganScript:" in scripts_html
    assert "realesrganWorker:" in scripts_html

    chat_core = _latest_chat_core_source().read_text(encoding="utf-8")
    assert "sendRealEsrganLocalMessage" in chat_core
    assert "isRealEsrganModel" in chat_core
    assert "updateRealEsrganUi" in chat_core

    for asset in ("static/js/realesrgan.min.js", "static/js/realesrgan_worker.min.js"):
        assert (ROOT / asset).is_file(), f"Missing minified asset: {asset}"


def test_android_manifest_assets_and_docs_include_realesrgan():
    manifest = (ROOT / "android" / "app" / "src" / "main" / "AndroidManifest.xml").read_text(encoding="utf-8")
    assert manifest.count(".RealEsrganOverlayActivity") == 1
    assert 'android:label="Real-ESRGANで高画質化"' in manifest

    defaults = json.loads(
        (ROOT / "android" / "app" / "src" / "main" / "assets" / "serverless-defaults.json").read_text(encoding="utf-8")
    )
    model_ids = {m["id"]: m for m in defaults["models"]}
    assert "realesrgan" in model_ids
    assert model_ids["realesrgan"]["selectable"] is True
    assert model_ids["realesrgan"]["provider"] == "local"

    catalog = json.loads(
        (ROOT / "android" / "app" / "src" / "main" / "assets" / "web-model-catalog.json").read_text(encoding="utf-8")
    )
    cat_ids = {m["id"] for m in catalog}
    assert "realesrgan" in cat_ids

    pricing = json.loads(
        (ROOT / "android" / "app" / "src" / "main" / "assets" / "model-pricing.json").read_text(encoding="utf-8")
    )
    assert pricing["models"]["realesrgan"]["provider"] == "local"

    android_only = (ROOT / "android" / "ANDROID_ONLY.md").read_text(encoding="utf-8")
    assert "Real-ESRGANの共有シート連携" in android_only
    assert "realesrgan_compute" in android_only
