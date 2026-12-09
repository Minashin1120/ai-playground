/*!
 * Client-side Real-ESRGAN ONNX Web Worker (WebGPU with automatic WASM fallback)
 *
 * Models & Architecture:
 * - Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN) — BSD-3-Clause License, Copyright (c) 2021, Xintao Wang
 * - ONNX exports: universonic/RealESRGAN & SceneWorks/real-esrgan-onnx (BSD-3-Clause, Opset 17, FP32)
 * - ONNX Runtime Web — MIT License, Copyright (c) Microsoft Corporation
 */
(function (rootScope) {
  'use strict';

  const MODEL_CACHE_NAME = 'realesrgan-model-v1';
  const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';
  const ORT_SCRIPT_URL = ORT_CDN_BASE + 'ort.webgpu.min.js';
  const MAX_PNG_DIM = 0x7fffffff;
  const INPUT_CROP = 12;
  const INPUT_BLEND = 4;

  const MODEL_CATALOG = {
    'realesr-general-x4v3': {
      key: 'realesr-general-x4v3',
      name: 'General v3 (軽量・汎用 4x)',
      url: 'https://huggingface.co/universonic/RealESRGAN/resolve/main/realesr-general-x4v3_fp32.onnx',
      size: 9740663,
      sha256: 'a28b28e5746ccdfc37c2f9b72b1a72b99971863c2f478bb3df8ef6c6f28d00d8',
      netScale: 4,
      supportsDenoise: true,
      archTier: 'compact'
    },
    'RealESRGAN_x4plus': {
      key: 'RealESRGAN_x4plus',
      name: 'x4plus (高精細・写真/汎用 4x)',
      url: 'https://huggingface.co/universonic/RealESRGAN/resolve/main/RealESRGAN_x4plus_fp32.onnx',
      size: 67051997,
      sha256: 'da8f300d2199427a57821ac34762b4f3fbab8f6df1c6d189422f885b59ff5d23',
      netScale: 4,
      supportsDenoise: false,
      archTier: 'heavy'
    },
    'RealESRGAN_x2plus': {
      key: 'RealESRGAN_x2plus',
      name: 'x2plus (高精細・写真/汎用 2x)',
      url: 'https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x2.onnx',
      size: 67073434,
      sha256: '7115ba92e8a1bfa63d68558ef006ef3d91273a068d321b1439f8bb1c9179002c',
      netScale: 2,
      supportsDenoise: false,
      archTier: 'heavy'
    },
    'RealESRGAN_x4plus_anime_6B': {
      key: 'RealESRGAN_x4plus_anime_6B',
      name: 'x4plus Anime 6B (アニメ・イラスト 4x)',
      url: 'https://huggingface.co/universonic/RealESRGAN/resolve/main/RealESRGAN_x4plus_anime_6B_fp32.onnx',
      size: 17940340,
      sha256: '02dd2b6bf200f50ac95dfd4c2e03210a66c912001fb9639d8081d23519a10f13',
      netScale: 4,
      supportsDenoise: false,
      archTier: 'medium'
    },
    'realesr-animevideov3': {
      key: 'realesr-animevideov3',
      name: 'AnimeVideo v3 (超軽量・アニメ 4x)',
      url: 'https://huggingface.co/universonic/RealESRGAN/resolve/main/realesr-animevideov3_fp32.onnx',
      size: 2493261,
      sha256: '0a25cdd3cdfded5566850fe9d9dcb5e08335fbf2e7bb0da73adbb12b020c7ba2',
      netScale: 4,
      supportsDenoise: false,
      archTier: 'compact'
    }
  };

  let ortLoaded = false;
  let activeSession = null;
  let activeSessionKey = null;
  let activeSessionBackend = null;
  const cancelledIds = new Set();

  function normalizeOptions(raw) {
    const opts = raw || {};
    const rawModel = String(opts.model || 'realesr-general-x4v3').trim();
    const model = Object.prototype.hasOwnProperty.call(MODEL_CATALOG, rawModel)
      ? rawModel
      : 'realesr-general-x4v3';
    const spec = MODEL_CATALOG[model];
    const rawOutscale = opts.outscale == null || opts.outscale === '' ? 'auto' : String(opts.outscale).trim().toLowerCase();
    let outscale = 'auto';
    let effectiveScale = spec.netScale;
    if (rawOutscale === '1' || rawOutscale === '2' || rawOutscale === '3' || rawOutscale === '4') {
      outscale = rawOutscale;
      effectiveScale = Number(rawOutscale);
    }
    let denoise = Number(opts.denoise);
    if (!Number.isFinite(denoise)) denoise = 1.0;
    if (denoise < 0) denoise = 0;
    else if (denoise > 1) denoise = 1;
    // Quantize to 2 decimals for clean UI/prompt_options parity
    denoise = Math.round(denoise * 100) / 100;
    return { model, outscale, effectiveScale, denoise };
  }

  function resolveModelEntry(rawOpts) {
    const norm = normalizeOptions(rawOpts);
    const entry = MODEL_CATALOG[norm.model];
    if (!entry) {
      throw new Error(`未対応のReal-ESRGANモデル構成です: ${norm.model}`);
    }
    return Object.assign({}, entry, {
      outscale: norm.outscale,
      effectiveScale: norm.effectiveScale,
      denoise: norm.denoise
    });
  }

  function chooseTileSize(archTier, backend, w, h) {
    const maxDim = Math.max(w || 0, h || 0);
    if (archTier === 'compact') {
      if (backend === 'webgpu') return maxDim <= 256 ? 128 : 192;
      return 128;
    }
    if (archTier === 'medium') {
      if (backend === 'webgpu') return maxDim <= 256 ? 128 : 160;
      return 128;
    }
    // heavy (23-block RRDBNet)
    if (backend === 'webgpu') return maxDim <= 256 ? 128 : 160;
    return 96;
  }

  function isValidTileSize(size) {
    return Number.isInteger(size) && size >= 64 && size % 16 === 0 && (size - INPUT_CROP * 2 - INPUT_BLEND) > 0;
  }

  function createTileConfig(w, h, netScale, tileSize, inputCrop, inputBlend) {
    const crop = Number.isInteger(inputCrop) ? inputCrop : INPUT_CROP;
    const blend = Number.isInteger(inputBlend) ? inputBlend : INPUT_BLEND;
    const inputTileStep = tileSize - (crop * 2 + blend);
    if (inputTileStep <= 0) {
      throw new Error(`タイルサイズが小さすぎます (tile=${tileSize}, step=${inputTileStep})`);
    }
    let hBlocks = 0;
    let coveredH = 0;
    while (coveredH < h + crop * 2) {
      coveredH = hBlocks * inputTileStep + tileSize;
      hBlocks += 1;
    }
    let wBlocks = 0;
    let coveredW = 0;
    while (coveredW < w + crop * 2) {
      coveredW = wBlocks * inputTileStep + tileSize;
      wBlocks += 1;
    }
    const outputCrop = crop * netScale;
    const blendSize = blend * netScale;
    return {
      yW: Math.floor(w * netScale),
      yH: Math.floor(h * netScale),
      hBlocks,
      wBlocks,
      padLeft: crop,
      padTop: crop,
      inputCrop: crop,
      outputCrop,
      blendSize,
      inputTileStep,
      outputTileStep: inputTileStep * netScale,
      outTileSize: (tileSize - crop * 2) * netScale
    };
  }

  function createBlendFilter(outTileSize, blendSize) {
    if (blendSize <= 0) return null;
    const filter = new Float32Array(outTileSize * outTileSize);
    const denom = blendSize + 1;
    for (let y = 0; y < outTileSize; y++) {
      const dy = Math.min(y, outTileSize - 1 - y);
      const row = y * outTileSize;
      for (let x = 0; x < outTileSize; x++) {
        const dx = Math.min(x, outTileSize - 1 - x);
        const d = dy < dx ? dy : dx;
        filter[row + x] = d < blendSize ? (d + 1) / denom : 1.0;
      }
    }
    return filter;
  }

  function validateDimensions(w, h, scale) {
    if (
      !Number.isFinite(w) || !Number.isFinite(h) || !Number.isFinite(scale) ||
      w <= 0 || h <= 0 || scale <= 0
    ) {
      throw new Error(`画像サイズが不正です（入力 ${w}×${h}）`);
    }
    const outW = Math.floor(w * scale);
    const outH = Math.floor(h * scale);
    if (outW <= 0 || outH <= 0 || outW > MAX_PNG_DIM || outH > MAX_PNG_DIM) {
      throw new Error(`出力サイズが有効範囲を超えています（入力 ${w}×${h} → 出力 ${outW}×${outH}）`);
    }
  }

  function lanczos3(x) {
    const ax = Math.abs(x);
    if (ax < 1e-7) return 1.0;
    if (ax >= 3.0) return 0.0;
    const pix = Math.PI * ax;
    const pix3 = pix / 3.0;
    return (Math.sin(pix) / pix) * (Math.sin(pix3) / pix3);
  }

  function buildLanczosTable(srcLen, dstLen) {
    const ratio = srcLen / dstLen;
    const filterScale = ratio > 1.0 ? ratio : 1.0;
    const support = 3.0 * filterScale;
    const starts = new Int32Array(dstLen);
    const counts = new Int32Array(dstLen);
    const weightsList = new Array(dstLen);
    for (let d = 0; d < dstLen; d++) {
      const center = (d + 0.5) * ratio - 0.5;
      let left = Math.floor(center - support);
      let right = Math.ceil(center + support);
      if (left < 0) left = 0;
      if (right >= srcLen) right = srcLen - 1;
      if (right < left) right = left;
      const count = right - left + 1;
      const w = new Float32Array(count);
      let sum = 0;
      for (let i = 0; i < count; i++) {
        const val = lanczos3(((left + i) - center) / filterScale);
        w[i] = val;
        sum += val;
      }
      if (Math.abs(sum) > 1e-8) {
        const inv = 1.0 / sum;
        for (let i = 0; i < count; i++) w[i] *= inv;
      } else {
        w[0] = 1.0;
      }
      starts[d] = left;
      counts[d] = count;
      weightsList[d] = w;
    }
    return { starts, counts, weightsList };
  }

  function createStreamingRowResampler(srcW, srcH, dstW, dstH) {
    const hTable = buildLanczosTable(srcW, dstW);
    const vTable = buildLanczosTable(srcH, dstH);
    const bufferedRows = new Map();
    let nextDstY = 0;
    const outRowBuf = new Float32Array(dstW * 3);

    function resampleHorizontal(srcFloatRgb, srcRowOffset) {
      const row = new Float32Array(dstW * 3);
      for (let dx = 0; dx < dstW; dx++) {
        const left = hTable.starts[dx];
        const count = hTable.counts[dx];
        const weights = hTable.weightsList[dx];
        let r = 0, g = 0, b = 0;
        for (let i = 0; i < count; i++) {
          const w = weights[i];
          const s3 = srcRowOffset + (left + i) * 3;
          r += srcFloatRgb[s3] * w;
          g += srcFloatRgb[s3 + 1] * w;
          b += srcFloatRgb[s3 + 2] * w;
        }
        const d3 = dx * 3;
        row[d3] = r;
        row[d3 + 1] = g;
        row[d3 + 2] = b;
      }
      return row;
    }

    async function pushRow(srcY, srcFloatRgb, srcRowOffset, onOutRow) {
      bufferedRows.set(srcY, resampleHorizontal(srcFloatRgb, srcRowOffset));
      while (nextDstY < dstH) {
        const top = vTable.starts[nextDstY];
        const count = vTable.counts[nextDstY];
        const bottom = top + count - 1;
        if (bottom > srcY) break;
        const weights = vTable.weightsList[nextDstY];
        outRowBuf.fill(0);
        for (let i = 0; i < count; i++) {
          const w = weights[i];
          const rRow = bufferedRows.get(top + i);
          if (!rRow) continue;
          for (let j = 0; j < outRowBuf.length; j++) {
            outRowBuf[j] += rRow[j] * w;
          }
        }
        for (let j = 0; j < outRowBuf.length; j++) {
          const v = outRowBuf[j];
          if (v < 0) outRowBuf[j] = 0;
          else if (v > 1) outRowBuf[j] = 1;
        }
        await onOutRow(nextDstY, outRowBuf);
        nextDstY += 1;
      }
      const keepFrom = nextDstY < dstH ? vTable.starts[nextDstY] : srcH;
      for (const k of bufferedRows.keys()) {
        if (k < keepFrom) bufferedRows.delete(k);
      }
    }

    return { pushRow, getEmittedCount() { return nextDstY; } };
  }

  const CRC32_TABLE = (function () {
    const t = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) {
        c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      }
      t[i] = c >>> 0;
    }
    return t;
  })();

  function crc32Of(typeBytes, dataBytes) {
    let c = 0xffffffff;
    for (let i = 0; i < typeBytes.length; i++) {
      c = CRC32_TABLE[(c ^ typeBytes[i]) & 0xff] ^ (c >>> 8);
    }
    if (dataBytes) {
      for (let i = 0; i < dataBytes.length; i++) {
        c = CRC32_TABLE[(c ^ dataBytes[i]) & 0xff] ^ (c >>> 8);
      }
    }
    return (c ^ 0xffffffff) >>> 0;
  }

  function makePngChunk(typeStr, dataBytes) {
    const len = dataBytes ? dataBytes.length : 0;
    const out = new Uint8Array(12 + len);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, len, false);
    const typeBytes = new Uint8Array(4);
    for (let i = 0; i < 4; i++) {
      const code = typeStr.charCodeAt(i);
      typeBytes[i] = code;
      out[4 + i] = code;
    }
    if (len > 0) out.set(dataBytes, 8);
    dv.setUint32(8 + len, crc32Of(typeBytes, dataBytes), false);
    return out;
  }

  function createStreamingPngEncoder(width, height, hasAlpha) {
    const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    const ihdr = new Uint8Array(13);
    const ihdrDv = new DataView(ihdr.buffer);
    ihdrDv.setUint32(0, width, false);
    ihdrDv.setUint32(4, height, false);
    ihdr[8] = 8;
    ihdr[9] = hasAlpha ? 6 : 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;

    const ihdrChunk = makePngChunk('IHDR', ihdr);
    const iendChunk = makePngChunk('IEND', null);

    if (typeof CompressionStream === 'function') {
      const cs = new CompressionStream('deflate');
      const writer = cs.writable.getWriter();
      const reader = cs.readable.getReader();
      const idatChunks = [];
      let pendingBuf = [];
      let pendingBytes = 0;
      const IDAT_TARGET = 131072;

      const flushPending = () => {
        if (pendingBytes === 0) return;
        let payload;
        if (pendingBuf.length === 1) {
          payload = pendingBuf[0];
        } else {
          payload = new Uint8Array(pendingBytes);
          let off = 0;
          for (let i = 0; i < pendingBuf.length; i++) {
            payload.set(pendingBuf[i], off);
            off += pendingBuf[i].length;
          }
        }
        idatChunks.push(makePngChunk('IDAT', payload));
        pendingBuf = [];
        pendingBytes = 0;
      };

      const readPromise = (async () => {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            pendingBuf.push(value);
            pendingBytes += value.byteLength;
            if (pendingBytes >= IDAT_TARGET) flushPending();
          }
        }
        flushPending();
      })();

      return {
        async write(bytes) {
          if (!bytes || bytes.byteLength === 0) return;
          await writer.write(bytes);
        },
        async finish() {
          await writer.close();
          await readPromise;
          const parts = [PNG_SIG, ihdrChunk, ...idatChunks, iendChunk];
          if (typeof Blob !== 'undefined') {
            return new Blob(parts, { type: 'image/png' });
          }
          let total = 0;
          for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
          const merged = new Uint8Array(total);
          let off = 0;
          for (let i = 0; i < parts.length; i++) {
            merged.set(parts[i], off);
            off += parts[i].byteLength;
          }
          return merged;
        },
        async abort() {
          try { await writer.abort(); } catch (_) {}
          try { await reader.cancel(); } catch (_) {}
          try { await readPromise; } catch (_) {}
        }
      };
    }

    const idatChunks = [makePngChunk('IDAT', new Uint8Array([0x78, 0x01]))];
    let adlerA = 1;
    let adlerB = 0;
    const MOD_ADLER = 65521;
    const MAX_STORED = 65535;
    return {
      async write(bytes) {
        if (!bytes || bytes.byteLength === 0) return;
        for (let i = 0; i < bytes.length; i++) {
          adlerA = (adlerA + bytes[i]) % MOD_ADLER;
          adlerB = (adlerB + adlerA) % MOD_ADLER;
        }
        let off = 0;
        while (off < bytes.length) {
          const chunkLen = Math.min(MAX_STORED, bytes.length - off);
          const nlen = (~chunkLen) & 0xffff;
          const block = new Uint8Array(5 + chunkLen);
          block[0] = 0x00;
          block[1] = chunkLen & 0xff;
          block[2] = (chunkLen >>> 8) & 0xff;
          block[3] = nlen & 0xff;
          block[4] = (nlen >>> 8) & 0xff;
          block.set(bytes.subarray(off, off + chunkLen), 5);
          idatChunks.push(makePngChunk('IDAT', block));
          off += chunkLen;
        }
      },
      async finish() {
        const trailer = new Uint8Array(9);
        trailer[0] = 0x01;
        trailer[1] = 0x00;
        trailer[2] = 0x00;
        trailer[3] = 0xff;
        trailer[4] = 0xff;
        const adler = ((adlerB << 16) | adlerA) >>> 0;
        const dv = new DataView(trailer.buffer);
        dv.setUint32(5, adler, false);
        idatChunks.push(makePngChunk('IDAT', trailer));
        const parts = [PNG_SIG, ihdrChunk, ...idatChunks, iendChunk];
        if (typeof Blob !== 'undefined') {
          return new Blob(parts, { type: 'image/png' });
        }
        let total = 0;
        for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
        const merged = new Uint8Array(total);
        let off = 0;
        for (let i = 0; i < parts.length; i++) {
          merged.set(parts[i], off);
          off += parts[i].byteLength;
        }
        return merged;
      },
      async abort() {}
    };
  }

  function buildAlphaBilinearX(inW, outW, scale) {
    const x0 = new Int32Array(outW);
    const x1 = new Int32Array(outW);
    const fx = new Float32Array(outW);
    const maxX = inW - 1;
    const ratio = inW / outW;
    for (let x = 0; x < outW; x++) {
      let sx = (x + 0.5) * ratio - 0.5;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const i0 = Math.floor(sx);
      const i1 = i0 + 1 < inW ? i0 + 1 : maxX;
      x0[x] = i0;
      x1[x] = i1;
      fx[x] = sx - i0;
    }
    return { x0, x1, fx };
  }

  function encodeStripRowSubFilter(rgbBuf, rowOffset, outW, dstY, outH, rawRow, scanline, hasAlpha, origData, inW, inH, alphaX) {
    const bpp = hasAlpha ? 4 : 3;
    if (!hasAlpha) {
      for (let x = 0; x < outW; x++) {
        const s3 = rowOffset + x * 3;
        rawRow[x * 3] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3])) * 255);
        rawRow[x * 3 + 1] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 1])) * 255);
        rawRow[x * 3 + 2] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 2])) * 255);
      }
    } else if (outW === inW && outH === inH) {
      const aRowBase = dstY * inW * 4;
      for (let x = 0; x < outW; x++) {
        const s3 = rowOffset + x * 3;
        const p4 = x * 4;
        rawRow[p4] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3])) * 255);
        rawRow[p4 + 1] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 1])) * 255);
        rawRow[p4 + 2] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 2])) * 255);
        rawRow[p4 + 3] = origData[aRowBase + x * 4 + 3];
      }
    } else {
      let sy = (dstY + 0.5) * (inH / outH) - 0.5;
      if (sy < 0) sy = 0;
      else if (sy > inH - 1) sy = inH - 1;
      const y0 = Math.floor(sy);
      const y1 = y0 + 1 < inH ? y0 + 1 : inH - 1;
      const fy = sy - y0;
      const row0 = y0 * inW;
      const row1 = y1 * inW;
      const ax0 = alphaX.x0;
      const ax1 = alphaX.x1;
      const afx = alphaX.fx;
      for (let x = 0; x < outW; x++) {
        const s3 = rowOffset + x * 3;
        const p4 = x * 4;
        rawRow[p4] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3])) * 255);
        rawRow[p4 + 1] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 1])) * 255);
        rawRow[p4 + 2] = Math.round(Math.max(0, Math.min(1, rgbBuf[s3 + 2])) * 255);
        const ix0 = ax0[x];
        const ix1 = ax1[x];
        const f = afx[x];
        const a00 = origData[(row0 + ix0) * 4 + 3];
        const a10 = origData[(row0 + ix1) * 4 + 3];
        const a01 = origData[(row1 + ix0) * 4 + 3];
        const a11 = origData[(row1 + ix1) * 4 + 3];
        const top = a00 + (a10 - a00) * f;
        const bot = a01 + (a11 - a01) * f;
        rawRow[p4 + 3] = Math.round(top + (bot - top) * fy);
      }
    }
    scanline[0] = 1; // Sub filter
    for (let i = 0; i < bpp; i++) {
      scanline[1 + i] = rawRow[i];
    }
    const rowLen = outW * bpp;
    for (let i = bpp; i < rowLen; i++) {
      scanline[1 + i] = (rawRow[i] - rawRow[i - bpp]) & 0xff;
    }
  }

  function bleedTransparentRgb(rgba, w, h) {
    let hasTransparent = false;
    for (let i = 3; i < rgba.length; i += 4) {
      if (rgba[i] < 255) {
        hasTransparent = true;
        break;
      }
    }
    if (!hasTransparent) return { rgb: rgba, hasAlpha: false };

    const out = new Uint8ClampedArray(rgba);
    let mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      mask[i] = out[i * 4 + 3] > 0 ? 1 : 0;
    }
    for (let pass = 0; pass < 4; pass++) {
      const nextMask = new Uint8Array(mask);
      let changed = false;
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          if (mask[idx]) continue;
          let r = 0, g = 0, b = 0, cnt = 0;
          if (x > 0 && mask[idx - 1]) { const p = (idx - 1) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (x + 1 < w && mask[idx + 1]) { const p = (idx + 1) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (y > 0 && mask[idx - w]) { const p = (idx - w) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (y + 1 < h && mask[idx + w]) { const p = (idx + w) * 4; r += out[p]; g += out[p + 1]; b += out[p + 2]; cnt++; }
          if (cnt > 0) {
            const dst = idx * 4;
            out[dst] = Math.round(r / cnt);
            out[dst + 1] = Math.round(g / cnt);
            out[dst + 2] = Math.round(b / cnt);
            nextMask[idx] = 1;
            changed = true;
          }
        }
      }
      mask = nextMask;
      if (!changed) break;
    }
    return { rgb: out, hasAlpha: true };
  }

  async function sha256Hex(buffer) {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  }

  function ensureOrtLoaded() {
    if (ortLoaded && rootScope.ort) return rootScope.ort;
    importScripts(ORT_SCRIPT_URL);
    if (!rootScope.ort) throw new Error('ONNX Runtime Web の読み込みに失敗しました');
    rootScope.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
    rootScope.ort.env.wasm.numThreads = 1;
    ortLoaded = true;
    return rootScope.ort;
  }

  async function probeWebGpu() {
    if (typeof navigator === 'undefined' || !navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter();
      return Boolean(adapter);
    } catch (_) {
      return false;
    }
  }

  async function loadModelBytes(entry, onProgress, checkCancel) {
    let cache = null;
    try {
      if (typeof caches !== 'undefined') cache = await caches.open(MODEL_CACHE_NAME);
    } catch (_) {
      cache = null;
    }

    if (cache) {
      try {
        const cachedResp = await cache.match(entry.url);
        if (cachedResp) {
          const cachedBytes = await cachedResp.arrayBuffer();
          const digest = await sha256Hex(cachedBytes);
          if (digest === entry.sha256) {
            return { bytes: cachedBytes, fromCache: true };
          }
          await cache.delete(entry.url);
        }
      } catch (_) {
        // Ignore broken cache entries and re-fetch cleanly.
      }
    }

    if (checkCancel) checkCancel();
    const resp = await fetch(entry.url, { mode: 'cors', credentials: 'omit' });
    if (!resp.ok) {
      throw new Error(`Real-ESRGAN モデルの取得に失敗しました (HTTP ${resp.status})`);
    }

    const total = Number(resp.headers.get('content-length') || entry.size || 0);
    let bytes;
    if (resp.body && typeof resp.body.getReader === 'function') {
      const reader = resp.body.getReader();
      const chunks = [];
      let loaded = 0;
      while (true) {
        if (checkCancel) {
          try { checkCancel(); } catch (err) {
            try { await reader.cancel(); } catch (_) {}
            throw err;
          }
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        if (onProgress) onProgress(loaded, total);
      }
      const merged = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      bytes = merged.buffer;
    } else {
      bytes = await resp.arrayBuffer();
      if (onProgress) onProgress(bytes.byteLength, total || bytes.byteLength);
    }

    const digest = await sha256Hex(bytes);
    if (digest !== entry.sha256) {
      throw new Error('Real-ESRGAN モデルのSHA-256検証に失敗しました。再試行してください。');
    }

    if (cache) {
      try {
        await cache.put(
          entry.url,
          new Response(bytes.slice(0), {
            headers: {
              'Content-Type': 'application/octet-stream',
              'X-Content-SHA256': entry.sha256
            }
          })
        );
      } catch (_) {
        // Cache quota exceeded is non-fatal.
      }
    }
    return { bytes, fromCache: false };
  }

  async function ensureSession(entry, preferredBackend, postStage, checkCancel) {
    if (activeSession && activeSessionKey === entry.key && (!preferredBackend || activeSessionBackend === preferredBackend)) {
      return { net: activeSession, backend: activeSessionBackend, fromCache: true };
    }
    if (activeSession) {
      try { await activeSession.release(); } catch (_) {}
      activeSession = null;
      activeSessionKey = null;
      activeSessionBackend = null;
    }

    const ort = ensureOrtLoaded();
    postStage('model_download', `モデルを確認中 (${entry.key})...`, 0.04);
    const { bytes, fromCache } = await loadModelBytes(
      entry,
      (loaded, total) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totalMb = ((total || entry.size) / (1024 * 1024)).toFixed(1);
        const frac = total > 0 ? Math.min(1, loaded / total) : 0.5;
        postStage('model_download', `初回モデルを取得中 (${mb} / ${totalMb} MB)...`, 0.04 + frac * 0.18);
      },
      checkCancel
    );
    if (checkCancel) checkCancel();

    const tryWebGpu = preferredBackend !== 'wasm' && (await probeWebGpu());
    if (tryWebGpu) {
      try {
        postStage('model_init', 'WebGPU で Real-ESRGAN モデルを初期化中...', 0.24);
        activeSession = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all'
        });
        activeSessionKey = entry.key;
        activeSessionBackend = 'webgpu';
        return { net: activeSession, backend: 'webgpu', fromCache };
      } catch (_) {
        activeSession = null;
      }
    }

    if (checkCancel) checkCancel();
    postStage('model_init', 'CPU (WASM) で Real-ESRGAN モデルを初期化中...', 0.24);
    activeSession = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    activeSessionKey = entry.key;
    activeSessionBackend = 'wasm';
    return { net: activeSession, backend: 'wasm', fromCache };
  }

  function checkCancelled(jobId) {
    if (cancelledIds.has(jobId)) {
      const err = new Error('処理がキャンセルされました');
      err.cancelled = true;
      throw err;
    }
  }

  async function runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard) {
    const ort = rootScope.ort;
    const inputNames = Array.isArray(net.inputNames) ? net.inputNames : [];
    const inputName = inputNames.find((n) => !String(n).toLowerCase().includes('denoise')) || inputNames[0] || 'input';
    const denoiseInputName = entry.supportsDenoise
      ? (inputNames.find((n) => String(n).toLowerCase().includes('denoise')) || null)
      : null;
    const outputName = (net.outputNames && net.outputNames[0]) || 'output';

    const tileSize = chooseTileSize(entry.archTier, backend, w, h);
    const cfg = createTileConfig(w, h, entry.netScale, tileSize, INPUT_CROP, INPUT_BLEND);
    const blendFilter = createBlendFilter(cfg.outTileSize, cfg.blendSize);

    const outW = Math.max(1, Math.floor(w * entry.effectiveScale));
    const outH = Math.max(1, Math.floor(h * entry.effectiveScale));
    const needsResample = outW !== cfg.yW || outH !== cfg.yH;
    const resampler = needsResample ? createStreamingRowResampler(cfg.yW, cfg.yH, outW, outH) : null;

    const stripH = cfg.outTileSize;
    const overlapH = Math.max(0, cfg.outTileSize - cfg.outputTileStep);
    const stripPixels = new Float32Array(stripH * cfg.yW * 3);
    const stripWeights = blendFilter ? new Float32Array(stripH * cfg.yW) : null;
    const tilePlane = tileSize * tileSize;
    const tensorBuf = new Float32Array(tilePlane * 3);

    const bpp = hasAlpha ? 4 : 3;
    const stride = 1 + outW * bpp;
    const rawRow = new Uint8Array(outW * bpp);
    const alphaX = (hasAlpha && (outW !== w || outH !== h)) ? buildAlphaBilinearX(w, outW, entry.effectiveScale) : null;
    const pngEncoder = createStreamingPngEncoder(outW, outH, hasAlpha);

    const totalTiles = cfg.hBlocks * cfg.wBlocks;
    let doneTiles = 0;
    const backendLabel = backend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)';
    const MAX_CHUNK_BYTES = 1024 * 1024;
    const rowsPerWrite = Math.max(1, Math.floor(MAX_CHUNK_BYTES / stride));

    // Pending encoded scanlines batch for resampled streaming output
    let pendingScanlines = new Uint8Array(rowsPerWrite * stride);
    let pendingCount = 0;
    const flushScanlineBatch = async () => {
      if (pendingCount === 0) return;
      const view = pendingScanlines.subarray(0, pendingCount * stride);
      await pngEncoder.write(view);
      pendingCount = 0;
    };
    const emitFinalRow = async (dstY, rgbBuf, rowOffset) => {
      const scanlineView = pendingScanlines.subarray(pendingCount * stride, (pendingCount + 1) * stride);
      encodeStripRowSubFilter(
        rgbBuf, rowOffset, outW, dstY, outH, rawRow, scanlineView,
        hasAlpha, origData, w, h, alphaX
      );
      pendingCount += 1;
      if (pendingCount >= rowsPerWrite) {
        await flushScanlineBatch();
      }
    };

    try {
      for (let hi = 0; hi < cfg.hBlocks; hi++) {
        const inTop = hi * cfg.inputTileStep;
        const outTop = hi * cfg.outputTileStep;
        if (outTop >= cfg.yH) break;

        for (let wi = 0; wi < cfg.wBlocks; wi++) {
          guard();
          doneTiles += 1;
          postStage(
            'infer',
            `${backendLabel} Real-ESRGAN 処理中 (${doneTiles}/${totalTiles} タイル)...`,
            0.26 + ((doneTiles - 1) / totalTiles) * 0.68
          );
          const inLeft = wi * cfg.inputTileStep;
          const outLeft = wi * cfg.outputTileStep;

          for (let ty = 0; ty < tileSize; ty++) {
            let sy = inTop + ty - cfg.padTop;
            if (sy < 0) sy = 0;
            else if (sy >= h) sy = h - 1;
            const srcRow = sy * w;
            const dstRow = ty * tileSize;
            for (let tx = 0; tx < tileSize; tx++) {
              let sx = inLeft + tx - cfg.padLeft;
              if (sx < 0) sx = 0;
              else if (sx >= w) sx = w - 1;
              const pIdx = (srcRow + sx) * 4;
              const tIdx = dstRow + tx;
              tensorBuf[tIdx] = srcRgb[pIdx] / 255.0;
              tensorBuf[tilePlane + tIdx] = srcRgb[pIdx + 1] / 255.0;
              tensorBuf[2 * tilePlane + tIdx] = srcRgb[pIdx + 2] / 255.0;
            }
          }

          const inputTensor = new ort.Tensor('float32', tensorBuf, [1, 3, tileSize, tileSize]);
          const denoiseTensor = denoiseInputName
            ? new ort.Tensor('float32', new Float32Array([entry.denoise]), [1])
            : null;
          let outputs = null;
          try {
            const feeds = { [inputName]: inputTensor };
            if (denoiseInputName && denoiseTensor) {
              feeds[denoiseInputName] = denoiseTensor;
            }
            outputs = await net.run(feeds);
            const outTensor = outputs[outputName] || outputs[Object.keys(outputs)[0]];
            const outData = outTensor.data;
            const dims = outTensor.dims;
            const rawH = dims[dims.length - 2];
            const rawW = dims[dims.length - 1];
            const outPlane = rawH * rawW;

            const cropY = Math.min(cfg.outputCrop, Math.max(0, rawH - 1));
            const cropX = Math.min(cfg.outputCrop, Math.max(0, rawW - 1));
            const usableH = Math.max(0, rawH - cropY * 2);
            const usableW = Math.max(0, rawW - cropX * 2);
            const yMax = Math.min(usableH, stripH, cfg.yH - outTop);
            const xMax = Math.min(usableW, cfg.yW - outLeft);

            for (let oy = 0; oy < yMax; oy++) {
              const dstRow = oy * cfg.yW;
              const srcRow = (oy + cropY) * rawW + cropX;
              for (let ox = 0; ox < xMax; ox++) {
                const dstX = outLeft + ox;
                const dstIdx = dstRow + dstX;
                const dst3 = dstIdx * 3;
                const sIdx = srcRow + ox;
                let r = outData[sIdx];
                let g = outData[outPlane + sIdx];
                let b = outData[2 * outPlane + sIdx];
                if (r < 0) r = 0; else if (r > 1) r = 1;
                if (g < 0) g = 0; else if (g > 1) g = 1;
                if (b < 0) b = 0; else if (b > 1) b = 1;

                if (blendFilter && stripWeights) {
                  const fw = blendFilter[oy * cfg.outTileSize + ox];
                  const oldW = stripWeights[dstIdx];
                  const nextW = oldW + fw;
                  const prevRatio = oldW / nextW;
                  const curRatio = 1.0 - prevRatio;
                  stripPixels[dst3] = stripPixels[dst3] * prevRatio + r * curRatio;
                  stripPixels[dst3 + 1] = stripPixels[dst3 + 1] * prevRatio + g * curRatio;
                  stripPixels[dst3 + 2] = stripPixels[dst3 + 2] * prevRatio + b * curRatio;
                  stripWeights[dstIdx] = nextW;
                } else {
                  stripPixels[dst3] = r;
                  stripPixels[dst3 + 1] = g;
                  stripPixels[dst3 + 2] = b;
                }
              }
            }
          } finally {
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                try { if (outputs[key] && typeof outputs[key].dispose === 'function') outputs[key].dispose(); } catch (_) {}
              }
            }
            try { if (typeof inputTensor.dispose === 'function') inputTensor.dispose(); } catch (_) {}
            try { if (denoiseTensor && typeof denoiseTensor.dispose === 'function') denoiseTensor.dispose(); } catch (_) {}
          }
        }

        const isLastBlock = (hi === cfg.hBlocks - 1) || ((hi + 1) * cfg.outputTileStep >= cfg.yH);
        const flushRows = isLastBlock ? (cfg.yH - outTop) : Math.min(cfg.outputTileStep, cfg.yH - outTop);
        for (let sy = 0; sy < flushRows; sy++) {
          guard();
          const netY = outTop + sy;
          const rowOff = sy * cfg.yW * 3;
          if (resampler) {
            await resampler.pushRow(netY, stripPixels, rowOff, async (dstY, resampledRgb) => {
              await emitFinalRow(dstY, resampledRgb, 0);
            });
          } else {
            await emitFinalRow(netY, stripPixels, rowOff);
          }
        }
        await flushScanlineBatch();

        if (!isLastBlock) {
          const shiftStartPx = cfg.outputTileStep * cfg.yW;
          const overlapPx = overlapH * cfg.yW;
          if (overlapH > 0) {
            stripPixels.copyWithin(0, shiftStartPx * 3, (shiftStartPx + overlapPx) * 3);
            stripPixels.fill(0, overlapPx * 3);
            if (stripWeights) {
              stripWeights.copyWithin(0, shiftStartPx, shiftStartPx + overlapPx);
              stripWeights.fill(0, overlapPx);
            }
          } else {
            stripPixels.fill(0);
            if (stripWeights) stripWeights.fill(0);
          }
        }
      }

      await flushScanlineBatch();
      guard();
      postStage('encode', 'PNG画像を生成中...', 0.96);
      const blob = await pngEncoder.finish();
      return { blob, outW, outH };
    } catch (err) {
      await pngEncoder.abort();
      throw err;
    }
  }

  async function runUpscaleJob(msg) {
    const jobId = msg.id;
    const startedAt = performance.now();
    const entry = resolveModelEntry(msg.options);
    const guard = () => checkCancelled(jobId);
    const postStage = (phase, label, progress) => {
      rootScope.postMessage({ id: jobId, type: 'progress', phase, label, progress });
    };

    const bitmap = await createImageBitmap(msg.blob);
    const w = bitmap.width;
    const h = bitmap.height;
    try {
      validateDimensions(w, h, Math.max(entry.netScale, entry.effectiveScale));
    } catch (err) {
      bitmap.close();
      throw err;
    }

    const origCanvas = new OffscreenCanvas(w, h);
    const og = origCanvas.getContext('2d');
    og.drawImage(bitmap, 0, 0);
    bitmap.close();
    const origData = og.getImageData(0, 0, w, h).data;
    origCanvas.width = 1;
    origCanvas.height = 1;
    const { rgb: srcRgb, hasAlpha } = bleedTransparentRgb(origData, w, h);

    let { net, backend } = await ensureSession(entry, msg.backend || null, postStage, guard);
    let result;
    try {
      result = await runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard);
    } catch (err) {
      if (err && err.cancelled) throw err;
      if (backend === 'webgpu') {
        postStage('model_init', 'WebGPU推論に失敗したため CPU (WASM) へ切替中...', 0.25);
        const fb = await ensureSession(entry, 'wasm', postStage, guard);
        net = fb.net;
        backend = fb.backend;
        result = await runTilesToPng(net, entry, backend, srcRgb, origData, hasAlpha, w, h, postStage, guard);
      } else {
        throw err;
      }
    }

    const elapsed = (performance.now() - startedAt) / 1000;
    rootScope.postMessage({
      id: jobId,
      type: 'done',
      blob: result.blob,
      inputWidth: w,
      inputHeight: h,
      width: result.outW,
      height: result.outH,
      elapsed,
      backend,
      modelKey: entry.key
    });
  }

  if (typeof rootScope.addEventListener === 'function' && typeof module === 'undefined') {
    rootScope.onmessage = function (event) {
      const msg = event && event.data ? event.data : {};
      if (msg.type === 'cancel') {
        if (msg.id) cancelledIds.add(msg.id);
        return;
      }
      if (msg.type === 'upscale') {
        runUpscaleJob(msg).catch((err) => {
          if (err && err.cancelled) {
            rootScope.postMessage({ id: msg.id, type: 'cancelled' });
          } else {
            rootScope.postMessage({
              id: msg.id,
              type: 'error',
              error: (err && err.message) ? err.message : 'Real-ESRGAN 処理に失敗しました。'
            });
          }
        }).finally(() => {
          if (msg.id) cancelledIds.delete(msg.id);
        });
      }
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      MODEL_CACHE_NAME,
      MODEL_CATALOG,
      INPUT_CROP,
      INPUT_BLEND,
      normalizeOptions,
      resolveModelEntry,
      chooseTileSize,
      isValidTileSize,
      createTileConfig,
      createBlendFilter,
      validateDimensions,
      createStreamingRowResampler,
      bleedTransparentRgb,
      createStreamingPngEncoder,
      buildAlphaBilinearX,
      encodeStripRowSubFilter
    };
  }
})(typeof self !== 'undefined' ? self : globalThis);
