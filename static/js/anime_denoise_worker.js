/*!
 * Client-side Anime Image Denoise Worker (WebGPU + WASM/CPU fallback)
 *
 * Pipeline & WebGPU L0 smoothing adapted from:
 * - gpt-anime-denoise (https://github.com/CXP-2024/gpt-anime-denoise)
 * - GPT-anime-denoise-web (https://github.com/hhxki/GPT-anime-denoise-web)
 *   MIT License, Copyright (c) 2026 CXP-2024
 *
 * Super-resolution model:
 * - Real-ESRGAN (RealESRGAN_x4plus_anime_6B)
 *   BSD 3-Clause License, Copyright (c) 2021, Xintao Wang
 *
 * Inference runtime:
 * - ONNX Runtime Web (https://github.com/microsoft/onnxruntime)
 *   MIT License, Copyright (c) Microsoft Corporation
 */
(function (rootScope) {
  'use strict';

  const MODEL_CACHE_NAME = 'anime-denoise-model-v1';
  const MODEL_SHA256 = '80b3a3b92d69ab457220925f5deb5b9c8b113cb41b075603139a4234c912344d';
  const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';
  const ORT_SCRIPT_URL = ORT_CDN_BASE + 'ort.webgpu.min.js';
  const MAX_PIXELS = 16777216;
  const MAX_SIDE = 16384;
  const MIN_SIDE = 16;
  const SR_CACHE_MAX_BYTES = 96 * 1024 * 1024;
  const GPU_L0_MAX_FFT_PIXELS = 1048576;

  let ortLoaded = false;
  let session = null;
  let sessionBackend = null;
  let srCache = null;
  let activeJobId = null;
  const cancelledIds = new Set();

  // ---- Pure JS Radix-2 FFT & CPU L0 Smoothing (zero external dependencies) ----

  function radix2Fft(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    const dir = inverse ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const angle = (dir * 2 * Math.PI) / len;
      const wStepRe = Math.cos(angle);
      const wStepIm = Math.sin(angle);
      for (let start = 0; start < n; start += len) {
        let wRe = 1;
        let wIm = 0;
        for (let k = 0; k < half; k++) {
          const u = start + k;
          const v = u + half;
          const tRe = re[v] * wRe - im[v] * wIm;
          const tIm = re[v] * wIm + im[v] * wRe;
          re[v] = re[u] - tRe;
          im[v] = im[u] - tIm;
          re[u] += tRe;
          im[u] += tIm;
          const nextWRe = wRe * wStepRe - wIm * wStepIm;
          wIm = wRe * wStepIm + wIm * wStepRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      const invN = 1 / n;
      for (let i = 0; i < n; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }

  function fft2d(re, im, w, h, inverse, rowRe, rowIm, colRe, colIm) {
    for (let y = 0; y < h; y++) {
      const off = y * w;
      for (let x = 0; x < w; x++) {
        rowRe[x] = re[off + x];
        rowIm[x] = im[off + x];
      }
      radix2Fft(rowRe, rowIm, inverse);
      for (let x = 0; x < w; x++) {
        re[off + x] = rowRe[x];
        im[off + x] = rowIm[x];
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        colRe[y] = re[y * w + x];
        colIm[y] = im[y * w + x];
      }
      radix2Fft(colRe, colIm, inverse);
      for (let y = 0; y < h; y++) {
        re[y * w + x] = colRe[y];
        im[y * w + x] = colIm[y];
      }
    }
  }

  function nextPow2(v) {
    let p = 2;
    while (p < v) p <<= 1;
    return p;
  }

  async function cpuL0Smooth(rgb, width, height, lam, checkCancel, onProgress) {
    if (!Number.isFinite(lam) || lam < 0) throw new Error('無効なL0強度です');
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || rgb.length !== width * height * 3) {
      throw new Error('無効なRGB画像データです');
    }
    if (lam === 0) return rgb.slice();
    const w = nextPow2(width);
    const h = nextPow2(height);
    const n = w * h;
    const rowRe = new Float64Array(w);
    const rowIm = new Float64Array(w);
    const colRe = new Float64Array(h);
    const colIm = new Float64Array(h);

    const s = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    const origRe = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
    const origIm = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
    for (let y = 0; y < h; y++) {
      const sy = Math.min(y, height - 1);
      for (let x = 0; x < w; x++) {
        const sx = Math.min(x, width - 1);
        const src = (sy * width + sx) * 3;
        const dst = y * w + x;
        for (let c = 0; c < 3; c++) {
          const val = rgb[src + c];
          s[c][dst] = val;
          origRe[c][dst] = val;
        }
      }
    }
    for (let c = 0; c < 3; c++) {
      fft2d(origRe[c], origIm[c], w, h, false, rowRe, rowIm, colRe, colIm);
    }

    const otf = new Float64Array(n);
    for (let y = 0; y < h; y++) {
      const cy = Math.cos((2 * Math.PI * y) / h);
      for (let x = 0; x < w; x++) {
        otf[y * w + x] = 4 - 2 * Math.cos((2 * Math.PI * x) / w) - 2 * cy;
      }
    }

    const dx = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    const dy = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    const workRe = new Float64Array(n);
    const workIm = new Float64Array(n);
    const iterations = Math.max(1, Math.ceil(Math.log2(1e5 / (2 * lam))));
    let iter = 0;

    for (let beta = 2 * lam; beta < 1e5; beta *= 2) {
      if (checkCancel) checkCancel();
      const thresh = lam / beta;
      for (let y = 0; y < h; y++) {
        const nextY = (y + 1) % h;
        const rowOff = y * w;
        const nextRowOff = nextY * w;
        for (let x = 0; x < w; x++) {
          const i = rowOff + x;
          const right = rowOff + ((x + 1) % w);
          const below = nextRowOff + x;
          let energy = 0;
          for (let c = 0; c < 3; c++) {
            const a = s[c][right] - s[c][i];
            const b = s[c][below] - s[c][i];
            dx[c][i] = a;
            dy[c][i] = b;
            energy += a * a + b * b;
          }
          if (energy < thresh) {
            dx[0][i] = dy[0][i] = 0;
            dx[1][i] = dy[1][i] = 0;
            dx[2][i] = dy[2][i] = 0;
          }
        }
      }

      for (let c = 0; c < 3; c++) {
        const dxc = dx[c];
        const dyc = dy[c];
        for (let y = 0; y < h; y++) {
          const prevY = (y + h - 1) % h;
          const rowOff = y * w;
          const prevRowOff = prevY * w;
          for (let x = 0; x < w; x++) {
            const i = rowOff + x;
            const left = rowOff + ((x + w - 1) % w);
            const above = prevRowOff + x;
            workRe[i] = dxc[left] - dxc[i] + dyc[above] - dyc[i];
            workIm[i] = 0;
          }
        }
        fft2d(workRe, workIm, w, h, false, rowRe, rowIm, colRe, colIm);
        const oRe = origRe[c];
        const oIm = origIm[c];
        for (let i = 0; i < n; i++) {
          const den = 1 + beta * otf[i];
          workRe[i] = (oRe[i] + beta * workRe[i]) / den;
          workIm[i] = (oIm[i] + beta * workIm[i]) / den;
        }
        fft2d(workRe, workIm, w, h, true, rowRe, rowIm, colRe, colIm);
        const sc = s[c];
        for (let i = 0; i < n; i++) sc[i] = workRe[i];
      }

      iter += 1;
      if (onProgress) onProgress(Math.min(1, iter / iterations));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }

    if (checkCancel) checkCancel();
    const out = new Float32Array(rgb.length);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const src = y * w + x;
        const dst = (y * width + x) * 3;
        for (let c = 0; c < 3; c++) {
          const v = s[c][src];
          out[dst + c] = v < 0 ? 0 : (v > 1 ? 1 : v);
        }
      }
    }
    return out;
  }

  async function smoothLargeWithSolver(rgb, w, h, lam, solver, core, halo, checkCancel, onTileProgress) {
    if (lam === 0) return rgb.slice();
    if (nextPow2(w) * nextPow2(h) <= GPU_L0_MAX_FFT_PIXELS) {
      return solver(rgb, w, h, lam, checkCancel, (frac) => {
        if (onTileProgress) onTileProgress(frac, 1, 1);
      });
    }
    const out = new Float32Array(rgb.length);
    const total = Math.ceil(w / core) * Math.ceil(h / core);
    let done = 0;
    for (let y = 0; y < h; y += core) {
      for (let x = 0; x < w; x += core) {
        if (checkCancel) checkCancel();
        const a = Math.max(0, x - halo);
        const b = Math.max(0, y - halo);
        const r = Math.min(w, x + core + halo);
        const d = Math.min(h, y + core + halo);
        const tw = r - a;
        const th = d - b;
        const tile = new Float32Array(tw * th * 3);
        for (let j = 0; j < th; j++) {
          tile.set(rgb.subarray(((b + j) * w + a) * 3, ((b + j) * w + r) * 3), j * tw * 3);
        }
        const tileIndex = done;
        const filtered = await solver(tile, tw, th, lam, checkCancel, (frac) => {
          if (onTileProgress) onTileProgress((tileIndex + frac) / total, tileIndex + 1, total);
        });
        const yEnd = Math.min(h, y + core);
        const xEnd = Math.min(w, x + core);
        for (let j = y; j < yEnd; j++) {
          out.set(
            filtered.subarray(((j - b) * tw + (x - a)) * 3, ((j - b) * tw + (xEnd - a)) * 3),
            (j * w + x) * 3
          );
        }
        done += 1;
      }
    }
    return out;
  }

  // ---- WebGPU Compute Shader L0 Solver ----

  let gpuDevicePromise = null;
  const gpuKernels = new Map();

  async function getGpuDevice() {
    if (!gpuDevicePromise) {
      gpuDevicePromise = (async () => {
        if (typeof navigator === 'undefined' || !navigator.gpu) {
          throw new Error('WebGPUが利用できません');
        }
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('WebGPUアダプターを取得できません');
        const device = await adapter.requestDevice();
        device.lost.then(() => {
          gpuDevicePromise = null;
          gpuKernels.clear();
        });
        return device;
      })().catch((err) => {
        gpuDevicePromise = null;
        throw err;
      });
    }
    return gpuDevicePromise;
  }

  async function compileGpuL0Kernels(device, w, h) {
    const key = w + 'x' + h;
    if (gpuKernels.has(key)) return gpuKernels.get(key);
    const n = w * h;
    const common = [
      `const W:u32=${w}u; const H:u32=${h}u; const N:u32=${n}u;`,
      'struct Params { stage:u32, axis:u32, inverse:u32, beta:f32, lam:f32, pad:u32, pad2:u32, pad3:u32 }',
      '@group(0) @binding(0) var<storage,read> a:array<vec2f>;',
      '@group(0) @binding(1) var<storage,read_write> b:array<vec2f>;',
      '@group(0) @binding(2) var<storage,read> original:array<vec2f>;',
      '@group(0) @binding(3) var<uniform> p:Params;'
    ].join('\n');

    const sources = {
      reverse: `let size=select(W,H,p.axis==1u); let stride=select(1u,W,p.axis==1u);
        let pos=(i/stride)%size; let bits=u32(log2(f32(size)));
        let rev=reverseBits(pos)>>(32u-bits); b[i]=a[i-pos*stride+rev*stride];`,
      fft: `let stride=select(1u,W,p.axis==1u); let size=select(W,H,p.axis==1u);
        let pos=(i/stride)%size; let spanHalf=p.stage/2u; let j=pos%spanHalf;
        let low=i-(pos%p.stage)*stride+j*stride;
        let angle=select(-1.0,1.0,p.inverse==1u)*6.283185307179586*f32(j)/f32(p.stage);
        let z=a[low+spanHalf*stride]; let cs=cos(angle); let sn=sin(angle);
        let t=vec2f(z.x*cs-z.y*sn,z.x*sn+z.y*cs);
        b[i]=a[low]+select(t,-t,pos%p.stage>=spanHalf);`,
      gradient: `if(i>=N){return;} let x=i%W; let y=i/W;
        let right=y*W+(x+1u)%W; let below=((y+1u)%H)*W+x;
        var energy=0.0; var g:array<vec2f,3>;
        for(var c=0u;c<3u;c++){let off=c*N;g[c]=vec2f(a[off+right].x-a[off+i].x,a[off+below].x-a[off+i].x);energy+=dot(g[c],g[c]);}
        for(var c=0u;c<3u;c++){b[c*N+i]=select(g[c],vec2f(0.0),energy<p.lam/p.beta);}`,
      divergence: `let off=(i/N)*N;let j=i%N;let x=j%W;let y=j/W;
        let left=off+y*W+(x+W-1u)%W;let above=off+((y+H-1u)%H)*W+x;
        b[i]=vec2f(a[left].x-a[i].x+a[above].y-a[i].y,0.0);`,
      update: `let j=i%N;let sx=sin(3.141592653589793*f32(j%W)/f32(W));let sy=sin(3.141592653589793*f32(j/W)/f32(H));
        let den=1.0+p.beta*4.0*(sx*sx+sy*sy);b[i]=(original[i]+p.beta*a[i])/den;`,
      normalize: `b[i]=vec2f(a[i].x/f32(N),0.0);`
    };

    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }
      ]
    });

    const pipelines = {};
    for (const [name, body] of Object.entries(sources)) {
      const module = device.createShaderModule({
        code: `${common}\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3u){let i=id.x;if(i>=3u*N){return;}${body}}`
      });
      pipelines[name] = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: 'main' }
      });
    }
    const compiled = { layout, pipelines };
    gpuKernels.set(key, compiled);
    return compiled;
  }

  async function gpuL0Smooth(rgb, width, height, lam, checkCancel, onProgress) {
    if (!Number.isFinite(lam) || lam < 0) throw new Error('無効なL0強度です');
    if (width < 1 || height < 1 || rgb.length !== width * height * 3) throw new Error('無効なRGB画像データです');
    if (lam === 0) return rgb.slice();

    const w = nextPow2(width);
    const h = nextPow2(height);
    const n = w * h;
    if (n > GPU_L0_MAX_FFT_PIXELS) throw new Error('GPU L0 タイルがメモリ上限を超過しました');

    const device = await getGpuDevice();
    const { layout, pipelines } = await compileGpuL0Kernels(device, w, h);
    const bytes = n * 3 * 8;
    const buffers = [];
    const uniforms = new Map();
    const alloc = (size, usage) => {
      const buf = device.createBuffer({ size, usage });
      buffers.push(buf);
      return buf;
    };
    const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const state = alloc(bytes, storageUsage);
    const original = alloc(bytes, storageUsage);
    const bufA = alloc(bytes, storageUsage);
    const bufB = alloc(bytes, storageUsage);
    const grad = alloc(bytes, storageUsage);
    const readBuf = alloc(bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    try {
      const data = new Float32Array(n * 6);
      for (let y = 0; y < h; y++) {
        const sy = Math.min(y, height - 1);
        for (let x = 0; x < w; x++) {
          const sx = Math.min(x, width - 1);
          const src = (sy * width + sx) * 3;
          for (let c = 0; c < 3; c++) {
            data[(c * n + y * w + x) * 2] = rgb[src + c];
          }
        }
      }
      device.queue.writeBuffer(state, 0, data);

      const workgroups = Math.ceil((3 * n) / 256);
      const gradWorkgroups = Math.ceil(n / 256);

      const dispatch = (enc, name, src, dst, stage, axis, inverse, beta) => {
        const uKey = `${stage},${axis},${inverse},${beta}`;
        let uniform = uniforms.get(uKey);
        if (!uniform) {
          const raw = new ArrayBuffer(32);
          const u32 = new Uint32Array(raw);
          const f32 = new Float32Array(raw);
          u32[0] = stage;
          u32[1] = axis;
          u32[2] = inverse;
          f32[3] = beta;
          f32[4] = lam;
          uniform = alloc(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
          device.queue.writeBuffer(uniform, 0, raw);
          uniforms.set(uKey, uniform);
        }
        const bindGroup = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: src } },
            { binding: 1, resource: { buffer: dst } },
            { binding: 2, resource: { buffer: original } },
            { binding: 3, resource: { buffer: uniform } }
          ]
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipelines[name]);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(name === 'gradient' ? gradWorkgroups : workgroups);
        pass.end();
      };

      const runFft2d = (enc, inputBuf, outputBuf, inverse) => {
        let cur = inputBuf;
        let next = bufB;
        dispatch(enc, 'reverse', cur, bufA, 0, 0, inverse, 0);
        cur = bufA;
        for (let stage = 2; stage <= w; stage <<= 1) {
          dispatch(enc, 'fft', cur, next, stage, 0, inverse, 0);
          const tmp = cur; cur = next; next = tmp;
        }
        dispatch(enc, 'reverse', cur, next, 0, 1, inverse, 0);
        const tmp2 = cur; cur = next; next = tmp2;
        for (let stage = 2; stage <= h; stage <<= 1) {
          dispatch(enc, 'fft', cur, next, stage, 1, inverse, 0);
          const tmp = cur; cur = next; next = tmp;
        }
        if (inverse) {
          dispatch(enc, 'normalize', cur, outputBuf, 0, 0, 0, 0);
        } else {
          enc.copyBufferToBuffer(cur, 0, outputBuf, 0, bytes);
        }
      };

      const initEnc = device.createCommandEncoder();
      runFft2d(initEnc, state, original, 0);
      device.queue.submit([initEnc.finish()]);

      const iterations = Math.max(1, Math.ceil(Math.log2(1e5 / (2 * lam))));
      let iter = 0;
      for (let beta = 2 * lam; beta < 1e5; beta *= 2) {
        if (checkCancel) checkCancel();
        const enc = device.createCommandEncoder();
        dispatch(enc, 'gradient', state, grad, 0, 0, 0, beta);
        dispatch(enc, 'divergence', grad, bufA, 0, 0, 0, beta);
        runFft2d(enc, bufA, grad, 0);
        dispatch(enc, 'update', grad, bufA, 0, 0, 0, beta);
        runFft2d(enc, bufA, state, 1);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        iter += 1;
        if (onProgress) onProgress(Math.min(1, iter / iterations));
      }

      if (checkCancel) checkCancel();
      const copyEnc = device.createCommandEncoder();
      copyEnc.copyBufferToBuffer(state, 0, readBuf, 0, bytes);
      device.queue.submit([copyEnc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Float32Array(readBuf.getMappedRange().slice(0));
      readBuf.unmap();

      const out = new Float32Array(rgb.length);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const dst = (y * width + x) * 3;
          for (let c = 0; c < 3; c++) {
            const v = mapped[(c * n + y * w + x) * 2];
            out[dst + c] = v < 0 ? 0 : (v > 1 ? 1 : v);
          }
        }
      }
      return out;
    } finally {
      for (const buf of buffers) {
        try { buf.destroy(); } catch (_) {}
      }
    }
  }

  // ---- ONNX Runtime Web & Model Cache ----

  async function sha256Hex(buffer) {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  }

  async function probeWebGpu() {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      return { available: false, reason: 'navigator.gpu unavailable' };
    }
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return { available: false, reason: 'no adapter' };
      return { available: true };
    } catch (err) {
      return { available: false, reason: err && err.message ? err.message : 'adapter error' };
    }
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

  async function loadModelBytes(modelUrl, onProgress, checkCancel) {
    const absUrl = new URL(modelUrl, rootScope.location.href).href;
    let cache = null;
    try {
      if (typeof caches !== 'undefined') cache = await caches.open(MODEL_CACHE_NAME);
    } catch (_) {
      cache = null;
    }

    if (cache) {
      try {
        const cachedResp = await cache.match(absUrl);
        if (cachedResp) {
          const cachedBytes = await cachedResp.arrayBuffer();
          const digest = await sha256Hex(cachedBytes);
          if (digest === MODEL_SHA256) {
            return { bytes: cachedBytes, fromCache: true };
          }
          await cache.delete(absUrl);
        }
      } catch (_) {
        // Ignore broken cache entries and re-fetch cleanly.
      }
    }

    if (checkCancel) checkCancel();
    const resp = await fetch(absUrl, { credentials: 'same-origin' });
    if (!resp.ok) {
      if (resp.status === 404) {
        throw new Error('サーバーにノイズ除去モデル（esrgan.onnx）が配置されていません。管理者へお知らせください。');
      }
      throw new Error(`ノイズ除去モデルの取得に失敗しました (HTTP ${resp.status})`);
    }

    const total = Number(resp.headers.get('content-length') || 0);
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
    if (digest !== MODEL_SHA256) {
      throw new Error('ノイズ除去モデルのSHA-256検証に失敗しました。再試行してください。');
    }

    if (cache) {
      try {
        await cache.put(
          absUrl,
          new Response(bytes.slice(0), {
            headers: {
              'Content-Type': 'application/octet-stream',
              'X-Content-SHA256': MODEL_SHA256
            }
          })
        );
      } catch (_) {
        // Cache Storage quota exceeded is non-fatal.
      }
    }
    return { bytes, fromCache: false };
  }

  async function ensureSession(modelUrl, backend, postStage, checkCancel) {
    if (session && sessionBackend === backend) return { net: session, fromCache: true };
    if (session) {
      try { await session.release(); } catch (_) {}
      session = null;
      sessionBackend = null;
    }
    const ort = ensureOrtLoaded();
    postStage('model_download', 'モデルを確認・取得中...', 0.05);
    const { bytes, fromCache } = await loadModelBytes(
      modelUrl,
      (loaded, total) => {
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totalMb = total > 0 ? (total / (1024 * 1024)).toFixed(1) : '17.1';
        const frac = total > 0 ? Math.min(1, loaded / total) : 0.5;
        postStage('model_download', `モデルを取得中 (${mb} / ${totalMb} MB)...`, 0.04 + frac * 0.14);
      },
      checkCancel
    );
    if (checkCancel) checkCancel();
    postStage('model_init', backend === 'webgpu' ? 'WebGPUモデルを初期化中...' : 'CPU (WASM) モデルを初期化中...', 0.2);
    const providers = backend === 'webgpu' ? ['webgpu'] : ['wasm'];
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: providers,
      graphOptimizationLevel: 'all'
    });
    sessionBackend = backend;
    return { net: session, fromCache };
  }

  function validateDimensions(w, h) {
    if (Math.min(w, h) < MIN_SIDE || Math.max(w, h) > MAX_SIDE || w * h > MAX_PIXELS) {
      throw new Error('画像サイズが処理範囲外です（16×16以上、最大1677万画素、単辺16384px以内）');
    }
  }

  function checkCancelled(jobId) {
    if (cancelledIds.has(jobId)) {
      const err = new Error('処理がキャンセルされました');
      err.cancelled = true;
      throw err;
    }
  }

  async function runDenoiseJob(msg) {
    const jobId = msg.id;
    activeJobId = jobId;
    const start = performance.now();
    const down = Math.max(0.4, Math.min(1.0, Number(msg.down) || 0.6));
    const lam = Math.max(0, Math.min(0.01, Number.isFinite(Number(msg.lam)) ? Number(msg.lam) : 0.001));
    const backend = msg.backend === 'wasm' ? 'wasm' : 'webgpu';
    const modelUrl = msg.modelUrl || '/models/anime-denoise/esrgan.onnx';

    const postStage = (phase, label, progress) => {
      rootScope.postMessage({ id: jobId, type: 'progress', phase, label, progress });
    };
    const guard = () => checkCancelled(jobId);

    const bitmap = await createImageBitmap(msg.blob);
    const w = bitmap.width;
    const h = bitmap.height;
    try {
      validateDimensions(w, h);
    } catch (err) {
      bitmap.close();
      throw err;
    }

    const original = new OffscreenCanvas(w, h);
    const og = original.getContext('2d');
    og.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pixels = og.getImageData(0, 0, w, h);

    const blobBytes = await msg.blob.arrayBuffer();
    const cacheKey = `${await sha256Hex(blobBytes)}:${down.toFixed(3)}:${backend}`;
    const srCached = Boolean(srCache && srCache.key === cacheKey);
    const timings = {};
    let phaseStart = performance.now();
    let rgb;

    if (srCached) {
      rgb = srCache.rgb.slice();
      timings.model = 0;
      timings.sr = 0;
    } else {
      const { net } = await ensureSession(modelUrl, backend, postStage, guard);
      timings.model = (performance.now() - phaseStart) / 1000;
      phaseStart = performance.now();
      srCache = null;

      const sw = Math.max(1, Math.round(w * down));
      const sh = Math.max(1, Math.round(h * down));
      const small = new OffscreenCanvas(sw, sh);
      const sg = small.getContext('2d');
      sg.imageSmoothingEnabled = true;
      sg.imageSmoothingQuality = 'high';
      sg.drawImage(original, 0, 0, sw, sh);
      const inputData = sg.getImageData(0, 0, sw, sh).data;
      small.width = 1;
      small.height = 1;

      rgb = new Float32Array(w * h * 3);
      const tile = 128;
      const halo = 96;
      const totalTiles = Math.ceil(sw / tile) * Math.ceil(sh / tile);
      let doneTiles = 0;
      const ort = rootScope.ort;

      for (let y = 0; y < sh; y += tile) {
        for (let x = 0; x < sw; x += tile) {
          guard();
          doneTiles += 1;
          postStage(
            'sr',
            `${backend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)'} 超解像中 (${doneTiles}/${totalTiles})...`,
            0.22 + ((doneTiles - 1) / totalTiles) * 0.56
          );
          const x0 = Math.max(0, x - halo);
          const y0 = Math.max(0, y - halo);
          const x1 = Math.min(sw, x + tile + halo);
          const y1 = Math.min(sh, y + tile + halo);
          const tw = x1 - x0;
          const th = y1 - y0;
          const n = tw * th;
          const tensorData = new Float32Array(n * 3);
          for (let j = 0; j < th; j++) {
            const srcRow = (j + y0) * sw + x0;
            const dstRow = j * tw;
            for (let i = 0; i < tw; i++) {
              const pIdx = (srcRow + i) * 4;
              const tIdx = dstRow + i;
              tensorData[tIdx] = inputData[pIdx] / 255;
              tensorData[n + tIdx] = inputData[pIdx + 1] / 255;
              tensorData[2 * n + tIdx] = inputData[pIdx + 2] / 255;
            }
          }

          const tensor = new ort.Tensor('float32', tensorData, [1, 3, th, tw]);
          let outputs = null;
          try {
            outputs = await net.run({ input: tensor });
            const out = outputs.output.data;
            const ow = tw * 4;
            const oh = th * 4;
            const plane = ow * oh;
            const left = Math.round((x * w) / sw);
            const right = Math.round((Math.min(sw, x + tile) * w) / sw);
            const top = Math.round((y * h) / sh);
            const bottom = Math.round((Math.min(sh, y + tile) * h) / sh);
            const scaleX = (sw * 4) / w;
            const scaleY = (sh * 4) / h;
            const offX = x0 * 4;
            const offY = y0 * 4;

            for (let j = top; j < bottom; j++) {
              const syRaw = (j + 0.5) * scaleY - 0.5 - offY;
              const sy = syRaw < 0 ? 0 : (syRaw > oh - 1 ? oh - 1 : syRaw);
              const iy = Math.floor(sy);
              const iy1 = iy + 1 < oh ? iy + 1 : oh - 1;
              const fy = sy - iy;
              const fy0 = 1 - fy;
              const row0 = iy * ow;
              const row1 = iy1 * ow;
              const dstRow = j * w;

              for (let i = left; i < right; i++) {
                const sxRaw = (i + 0.5) * scaleX - 0.5 - offX;
                const sx = sxRaw < 0 ? 0 : (sxRaw > ow - 1 ? ow - 1 : sxRaw);
                const ix = Math.floor(sx);
                const ix1 = ix + 1 < ow ? ix + 1 : ow - 1;
                const fx = sx - ix;
                const fx0 = 1 - fx;
                const dst = (dstRow + i) * 3;
                for (let c = 0; c < 3; c++) {
                  const base = c * plane;
                  const v00 = Math.max(0, Math.min(1, out[base + row0 + ix]));
                  const v10 = Math.max(0, Math.min(1, out[base + row0 + ix1]));
                  const v01 = Math.max(0, Math.min(1, out[base + row1 + ix]));
                  const v11 = Math.max(0, Math.min(1, out[base + row1 + ix1]));
                  rgb[dst + c] = (v00 * fx0 + v10 * fx) * fy0 + (v01 * fx0 + v11 * fx) * fy;
                }
              }
            }
          } finally {
            tensor.dispose();
            if (outputs) {
              Object.values(outputs).forEach((t) => {
                try { t.dispose(); } catch (_) {}
              });
            }
          }
        }
      }

      if (rgb.byteLength <= SR_CACHE_MAX_BYTES) {
        srCache = { key: cacheKey, rgb: rgb.slice() };
      }
      timings.sr = (performance.now() - phaseStart) / 1000;
    }

    phaseStart = performance.now();
    let l0Backend = 'none';
    if (lam > 0) {
      guard();
      if (backend === 'webgpu') {
        try {
          l0Backend = 'webgpu';
          rgb = await smoothLargeWithSolver(rgb, w, h, lam, gpuL0Smooth, 768, 128, guard, (frac, cur, tot) => {
            const suffix = tot > 1 ? ` (${cur}/${tot})` : '';
            postStage('l0', `L0スムージング中 (WebGPU)${suffix}...`, 0.8 + frac * 0.14);
          });
        } catch (_) {
          l0Backend = 'cpu';
          rgb = await smoothLargeWithSolver(rgb, w, h, lam, cpuL0Smooth, 512, 64, guard, (frac, cur, tot) => {
            const suffix = tot > 1 ? ` (${cur}/${tot})` : '';
            postStage('l0', `L0スムージング中 (CPU)${suffix}...`, 0.8 + frac * 0.14);
          });
        }
      } else {
        l0Backend = 'cpu';
        rgb = await smoothLargeWithSolver(rgb, w, h, lam, cpuL0Smooth, 512, 64, guard, (frac, cur, tot) => {
          const suffix = tot > 1 ? ` (${cur}/${tot})` : '';
          postStage('l0', `L0スムージング中 (CPU)${suffix}...`, 0.8 + frac * 0.14);
        });
      }
    }
    timings.l0 = (performance.now() - phaseStart) / 1000;

    guard();
    postStage('encode', 'PNG画像を生成中...', 0.96);
    phaseStart = performance.now();
    const px = pixels.data;
    let hasAlpha = false;
    for (let i = 0; i < w * h; i++) {
      const p4 = i * 4;
      const p3 = i * 3;
      px[p4] = Math.round(Math.max(0, Math.min(1, rgb[p3])) * 255);
      px[p4 + 1] = Math.round(Math.max(0, Math.min(1, rgb[p3 + 1])) * 255);
      px[p4 + 2] = Math.round(Math.max(0, Math.min(1, rgb[p3 + 2])) * 255);
      if (px[p4 + 3] < 255) hasAlpha = true;
    }
    og.putImageData(pixels, 0, 0);
    const outBlob = await original.convertToBlob({ type: 'image/png' });
    timings.encode = (performance.now() - phaseStart) / 1000;

    rootScope.postMessage({
      id: jobId,
      type: 'done',
      blob: outBlob,
      width: w,
      height: h,
      elapsed: (performance.now() - start) / 1000,
      timings,
      cached: srCached,
      backend,
      l0Backend,
      hasAlpha
    });
  }

  // Expose pure-JS L0 smoothing helpers when loaded in a non-Worker test runtime (e.g. Node.js).
  if (typeof importScripts !== 'function') {
    rootScope.__animeDenoiseWorkerExports = {
      MODEL_CACHE_NAME,
      MODEL_SHA256,
      radix2Fft,
      cpuL0Smooth,
      smoothLargeCpu: (rgb, w, h, lam, checkCancel, onProgress) =>
        smoothLargeWithSolver(rgb, w, h, lam, cpuL0Smooth, 512, 64, checkCancel, onProgress),
      validateDimensions
    };
    return;
  }

  rootScope.onmessage = async function (event) {
    const msg = event && event.data ? event.data : {};
    if (msg.type === 'probe') {
      const info = await probeWebGpu();
      rootScope.postMessage({ id: msg.id, type: 'probe_result', ...info });
      return;
    }
    if (msg.type === 'cancel') {
      if (msg.id) cancelledIds.add(msg.id);
      return;
    }
    if (msg.type === 'clear_cache') {
      srCache = null;
      try {
        if (typeof caches !== 'undefined') await caches.delete(MODEL_CACHE_NAME);
      } catch (_) {}
      rootScope.postMessage({ id: msg.id, type: 'cache_cleared' });
      return;
    }
    if (msg.type === 'denoise') {
      try {
        await runDenoiseJob(msg);
      } catch (err) {
        const cancelled = Boolean(err && err.cancelled) || cancelledIds.has(msg.id);
        rootScope.postMessage({
          id: msg.id,
          type: cancelled ? 'cancelled' : 'error',
          error: (err && err.message) ? err.message : 'ノイズ除去に失敗しました'
        });
      } finally {
        cancelledIds.delete(msg.id);
        if (activeJobId === msg.id) activeJobId = null;
      }
    }
  };
})(typeof self !== 'undefined' ? self : globalThis);
