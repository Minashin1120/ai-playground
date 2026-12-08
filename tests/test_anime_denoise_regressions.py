"""Regression tests for client-side anime image denoising (Web, server model route, licenses)."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _latest_chat_core_source() -> Path:
    candidates = sorted(p for p in (ROOT / "static" / "js").glob("chat_core.v4.8.*.js") if ".min." not in p.name)
    assert candidates, "chat_core source file not found"
    return candidates[-1]


def test_fetch_denoise_model_verifies_sha256(tmp_path: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_denoise_model as fetcher

    payload = b"mock-esrgan-onnx-bytes-for-test"
    good_hash = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "esrgan.onnx"

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    with mock.patch("urllib.request.urlopen", return_value=_FakeResp(payload)):
        out = fetcher.fetch_model(dest=dest, url="https://example.test/esrgan.onnx", expected_sha256=good_hash)
    assert out == dest
    assert dest.read_bytes() == payload
    assert fetcher.verify_model(dest, good_hash)

    # Corrupted hash must raise ValueError and not overwrite / leave .part behind.
    bad_dest = tmp_path / "bad.onnx"
    with mock.patch("urllib.request.urlopen", return_value=_FakeResp(b"corrupted")):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            fetcher.fetch_model(dest=bad_dest, url="https://example.test/esrgan.onnx", expected_sha256=good_hash)
    assert not bad_dest.exists()
    assert not bad_dest.with_name("bad.onnx.part").exists()


def test_server_model_route_caching_etag_and_missing(tmp_path: Path, monkeypatch):
    sys.path.insert(0, str(ROOT))
    import app as app_mod

    missing_path = tmp_path / "missing.onnx"
    monkeypatch.setattr(app_mod, "_anime_denoise_model_path", lambda: str(missing_path))
    monkeypatch.setitem(app_mod.app.config, "TRUSTED_HOSTS", None)
    client = app_mod.app.test_client()
    base_url = "https://ai.minashin1120.com"

    r404 = client.get("/models/anime-denoise/esrgan.onnx", base_url=base_url)
    assert r404.status_code == 404
    assert r404.get_json()["error"] == "denoise_model_not_installed"

    model_path = tmp_path / "esrgan.onnx"
    model_path.write_bytes(b"ONNX-TEST-DATA")
    monkeypatch.setattr(app_mod, "_anime_denoise_model_path", lambda: str(model_path))

    r200 = client.get("/models/anime-denoise/esrgan.onnx", base_url=base_url)
    assert r200.status_code == 200
    assert r200.data == b"ONNX-TEST-DATA"
    assert "public" in (r200.headers.get("Cache-Control") or "")
    assert "immutable" in (r200.headers.get("Cache-Control") or "")
    assert "Set-Cookie" not in r200.headers
    etag = r200.headers.get("ETag")
    assert etag and app_mod._ANIME_DENOISE_MODEL_SHA256 in etag

    r304 = client.get("/models/anime-denoise/esrgan.onnx", base_url=base_url, headers={"If-None-Match": etag})
    assert r304.status_code == 304


def test_web_worker_pure_js_l0_and_minified_registration():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');

// 1) Verify minified worker registers self.onmessage in a Worker-like context.
const workerCtx = {
  self: null,
  importScripts: () => {},
  console,
  performance: { now: () => 0 },
  setTimeout,
};
workerCtx.self = workerCtx;
vm.runInNewContext(
  fs.readFileSync(path.join(process.cwd(), 'static/js/anime_denoise_worker.min.js'), 'utf8'),
  workerCtx
);
if (typeof workerCtx.onmessage !== 'function') {
  throw new Error('minified worker did not register self.onmessage');
}

// 2) Verify pure-JS FFT and L0 smoothing behavior in non-worker test context.
const testCtx = { console, setTimeout, Math, Float32Array, Float64Array, Array, Number, Error, Promise };
testCtx.globalThis = testCtx;
vm.runInNewContext(
  fs.readFileSync(path.join(process.cwd(), 'static/js/anime_denoise_worker.js'), 'utf8'),
  testCtx
);
const exp = testCtx.__animeDenoiseWorkerExports;
if (!exp || typeof exp.cpuL0Smooth !== 'function') {
  throw new Error('__animeDenoiseWorkerExports missing');
}

(async () => {
  // FFT roundtrip
  const re = new Float64Array([0.1, 0.7, 0.3, 0.9, 0.2, 0.5, 0.8, 0.4]);
  const im = new Float64Array(8);
  const orig = re.slice();
  exp.radix2Fft(re, im, false);
  exp.radix2Fft(re, im, true);
  for (let i = 0; i < orig.length; i++) {
    if (Math.abs(re[i] - orig[i]) > 1e-9 || Math.abs(im[i]) > 1e-9) {
      throw new Error('FFT roundtrip failed at ' + i);
    }
  }

  // lam=0 identity
  const w = 32, h = 32;
  const img = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const base = x < 16 ? 0.15 : 0.85;
      const ripple = ((x + y) & 1) === 0 ? 0.015 : -0.015;
      const v = Math.max(0, Math.min(1, base + ripple));
      const idx = (y * w + x) * 3;
      img[idx] = img[idx + 1] = img[idx + 2] = v;
    }
  }
  const same = await exp.cpuL0Smooth(img, w, h, 0);
  for (let i = 0; i < img.length; i++) {
    if (same[i] !== img[i]) throw new Error('lam=0 changed pixel ' + i);
  }

  // L0 smoothing flattens small ripple while preserving strong step edge
  const out = await exp.cpuL0Smooth(img, w, h, 0.005);
  let errSum = 0, cnt = 0;
  for (let y = 4; y < 28; y++) {
    for (let x = 4; x < 12; x++) {
      errSum += Math.abs(out[(y * w + x) * 3] - 0.15);
      cnt++;
    }
  }
  const meanErr = errSum / cnt;
  const edgeDiff = out[(16 * w + 20) * 3] - out[(16 * w + 12) * 3];
  console.log(JSON.stringify({ meanErr, edgeDiff }));
  if (!(meanErr < 0.006)) throw new Error('Expected noise flattening, meanErr=' + meanErr);
  if (!(edgeDiff > 0.60)) throw new Error('Expected preserved step edge, edgeDiff=' + edgeDiff);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"""
    res = subprocess.run(["node", "-e", script], cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node test failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    metrics = json.loads(res.stdout.strip().splitlines()[-1])
    assert metrics["meanErr"] < 0.006
    assert metrics["edgeDiff"] > 0.60


def test_web_ui_wiring_sw_and_license_compliance():
    chat_html = (ROOT / "templates" / "chat.html").read_text(encoding="utf-8")
    assert "overlay_anime_denoise.html" in chat_html

    overlay_html = (ROOT / "templates" / "chat" / "overlay_anime_denoise.html").read_text(encoding="utf-8")
    assert 'id="anime-denoise-modal"' in overlay_html
    assert "gpt-anime-denoise (MIT)" in overlay_html
    assert "Real-ESRGAN" in overlay_html
    assert "anime-denoise-wasm-proceed" in overlay_html

    upload_html = (ROOT / "templates" / "chat" / "overlay_upload.html").read_text(encoding="utf-8")
    assert 'id="upload-denoise-btn"' in upload_html
    assert 'id="anime-denoise-input"' in upload_html

    chrome_html = (ROOT / "templates" / "chat" / "chrome.html").read_text(encoding="utf-8")
    assert 'id="viewer-denoise-image"' in chrome_html

    scripts_html = (ROOT / "templates" / "chat" / "scripts.html").read_text(encoding="utf-8")
    assert "animeDenoiseModel" in scripts_html
    assert "animeDenoiseScript" in scripts_html
    assert "animeDenoiseWorker" in scripts_html

    sw_js = (ROOT / "static" / "sw.js").read_text(encoding="utf-8")
    assert "anime-denoise-model-" in sw_js

    chat_core = _latest_chat_core_source().read_text(encoding="utf-8")
    assert "attachGptImageDenoiseButtons" in chat_core
    assert "openAnimeDenoiseForRow" in chat_core
    assert "denoiseCurrentViewerImage" in chat_core

    for asset in ("static/js/anime_denoise.min.js", "static/js/anime_denoise_worker.min.js"):
        text = (ROOT / asset).read_text(encoding="utf-8")
        assert "Copyright (c) 2026 CXP-2024" in text, f"Missing MIT copyright in {asset}"
        assert "Xintao Wang" in text, f"Missing Real-ESRGAN BSD copyright in {asset}"

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "CXP-2024/gpt-anime-denoise" in notices
    assert "hhxki/GPT-anime-denoise-web" in notices
    assert "RealESRGAN_x4plus_anime_6B" in notices
    assert "onnxruntime-web" in notices
    assert "onnxruntime-android" in notices

    mit_txt = (ROOT / "LICENSES" / "MIT-third-party.txt").read_text(encoding="utf-8")
    assert "CXP-2024" in mit_txt
    assert "ONNX Runtime" in mit_txt

    bsd_txt = (ROOT / "LICENSES" / "BSD-3-Clause-Real-ESRGAN.txt").read_text(encoding="utf-8")
    assert "Copyright (c) 2021, Xintao Wang" in bsd_txt
