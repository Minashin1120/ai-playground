/*!
 * Client-side Waifu2x Model Controller (Browser Local WebGPU / WASM)
 *
 * Models & SeamBlending algorithm:
 * - waifu2x / nunif (https://github.com/nagadomi/nunif) — MIT License, Copyright (C) 2019-2023 nagadomi
 * - ONNX Runtime Web — MIT License, Copyright (c) Microsoft Corporation
 */
(function (root) {
  'use strict';

  const MODEL_CACHE_NAME = 'waifu2x-model-v1';

  const LICENSE_TEXT = [
    'waifu2x / nunif — MIT License',
    'Copyright (C) 2019-2023 nagadomi (https://github.com/nagadomi/nunif)',
    '',
    'Permission is hereby granted, free of charge, to any person obtaining a copy',
    'of this software and associated documentation files (the "Software"), to deal',
    'in the Software without restriction, including without limitation the rights',
    'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell',
    'copies of the Software, and to permit persons to whom the Software is',
    'furnished to do so, subject to the following conditions:',
    'The above copyright notice and this permission notice shall be included in all',
    'copies or substantial portions of the Software.',
    '',
    'ONNX Runtime Web — MIT License',
    'Copyright (c) Microsoft Corporation (https://github.com/microsoft/onnxruntime)'
  ].join('\n');

  let worker = null;
  let helperWorkers = [];
  let webGpuAvailableCache = null;
  let jobCounter = 0;
  let activeJob = null;

  async function detectWebGpuAvailable() {
    if (webGpuAvailableCache !== null) return webGpuAvailableCache;
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      webGpuAvailableCache = false;
      return false;
    }
    try {
      let adapter = null;
      try {
        adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      } catch (_) {
        adapter = await navigator.gpu.requestAdapter();
      }
      webGpuAvailableCache = Boolean(adapter);
    } catch (_) {
      webGpuAvailableCache = false;
    }
    return webGpuAvailableCache;
  }

  function desiredWasmHelperCount() {
    if (typeof window !== 'undefined' && window.crossOriginIsolated && typeof SharedArrayBuffer === 'function') {
      return 0; // Native ORT WASM pthreads already use all cores inside one worker.
    }
    if (typeof MessageChannel !== 'function') return 0;
    const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4;
    if (cores <= 1) return 0;
    const mem = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 4;
    const maxWorkers = mem >= 8 ? 4 : (mem >= 4 ? 3 : 2);
    return Math.max(0, Math.min(cores, maxWorkers) - 1);
  }

  function makeOpId() {
    try {
      if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
        return crypto.randomUUID();
      }
    } catch (_) {}
    let hex = '';
    for (let i = 0; i < 32; i++) hex += Math.floor(Math.random() * 16).toString(16);
    return hex;
  }

  function safeErrorEnum(name) {
    const allowed = {
      TypeError: 'TypeError',
      ReferenceError: 'ReferenceError',
      SyntaxError: 'SyntaxError',
      AbortError: 'AbortError',
      NetworkError: 'NetworkError',
      Error: 'Error'
    };
    return allowed[name] || 'Error';
  }

  function logEvent(action, detail) {
    try {
      if (window.ActivityLog && typeof window.ActivityLog.log === 'function') {
        window.ActivityLog.log('waifu2x.' + action, detail || {});
      }
    } catch (_) {}
  }

  function getWorkerUrl() {
    const cfg = (typeof window !== 'undefined' && window.CHAT_CONFIG && window.CHAT_CONFIG.urls) ? window.CHAT_CONFIG.urls : {};
    return cfg.waifu2xWorker || '/static/js/waifu2x_worker.min.js';
  }

  function normalizeOptions(raw) {
    const opts = raw || {};
    const arch = opts.arch === 'cunet' ? 'cunet' : 'swin_unet';
    let style = String(opts.style || 'art');
    if (arch === 'cunet') {
      style = 'art';
    } else if (style !== 'art' && style !== 'art_scan' && style !== 'photo') {
      style = 'art';
    }
    let scale = Number(opts.scale);
    if (scale !== 1 && scale !== 2 && scale !== 4) scale = 2;
    if (arch === 'cunet' && scale === 4) scale = 2;
    let noise = opts.noise === 'none' || opts.noise === '' || opts.noise == null ? -1 : Number(opts.noise);
    if (![-1, 0, 1, 2, 3].includes(noise)) noise = 1;
    if (scale === 1 && noise < 0) noise = 1;
    return { arch, style, scale, noise };
  }

  function formatOptionsSummary(raw) {
    const o = normalizeOptions(raw);
    const archLabel = o.arch === 'cunet' ? 'CUNet' : 'SwinUNet';
    const styleLabel = o.style === 'photo' ? '写真' : (o.style === 'art_scan' ? 'スキャン' : 'イラスト');
    const noiseLabel = o.noise < 0 ? 'ノイズ除去なし' : `ノイズ${o.noise}`;
    return `${archLabel} / ${styleLabel} / ${o.scale}x / ${noiseLabel}`;
  }

  function buildOutputFilename(name, opts) {
    const o = normalizeOptions(opts);
    const base = String(name || 'image').replace(/^.*[\\/]/, '').replace(/\.[^.]+$/, '') || 'image';
    const clean = base.replace(/_waifu2x(_\dx)?$/i, '');
    return `${clean}_waifu2x_${o.scale}x.png`;
  }

  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker(getWorkerUrl());
    worker.onmessage = (event) => {
      const data = event && event.data ? event.data : {};
      if (!activeJob || !data.id || data.id !== activeJob.id) return;
      if (data.type === 'progress') {
        if (typeof activeJob.onProgress === 'function') {
          activeJob.onProgress(data.label || '処理中...', Number(data.progress) || 0, data.phase || '');
        }
        return;
      }
      if (data.type === 'fallback') {
        logEvent('fallback', {
          op: activeJob.op,
          backend: data.backend || 'webgpu_fp32',
          tile_size: Number(data.tileSize) || 0,
          batch: Number(data.batch) || 1,
          stage: data.stage || 'infer',
          error: safeErrorEnum(data.errorName)
        });
        return;
      }
      const job = activeJob;
      activeJob = null;
      if (data.type === 'done') {
        const m = data.metrics || {};
        logEvent('done', {
          op: job.op,
          arch: m.arch || job.opts.arch,
          scale: m.scale || job.opts.scale,
          backend: m.backend || (data.backend === 'wasm' ? 'wasm' : 'webgpu_fp32'),
          w: m.w || data.inputWidth || 0,
          h: m.h || data.inputHeight || 0,
          width: data.width || 0,
          height: data.height || 0,
          input_bytes: job.inputBytes || 0,
          output_bytes: m.output_bytes || (data.blob ? data.blob.size : 0),
          alpha: Boolean(m.alpha),
          tile_size: m.tile_size || 0,
          applied_tile: m.applied_tile || 0,
          tiles: m.tiles || 0,
          batch: m.batch || 1,
          fp16_arith: Boolean(m.fp16_arith),
          cache_hit: Boolean(m.cache_hit),
          decode_ms: m.decode_ms || 0,
          model_ms: m.model_ms || 0,
          fp16_convert_ms: m.fp16_convert_ms || 0,
          init_ms: m.init_ms || 0,
          infer_ms: m.infer_ms || 0,
          first_tile_ms: m.first_tile_ms || 0,
          run_ms: m.run_ms || 0,
          pack_ms: m.pack_ms || 0,
          readback_ms: m.readback_ms || 0,
          blend_ms: m.blend_ms || 0,
          encode_ms: m.encode_ms || 0,
          tile_avg_ms: m.tile_avg_ms || 0,
          ms: m.ms || Math.round((data.elapsed || 0) * 1000)
        });
        job.resolve(data);
        return;
      }
      if (data.type === 'cancelled') {
        logEvent('cancelled', { op: job.op, ms: Math.round(performance.now() - job.startedAt) });
        const err = new Error('処理がキャンセルされました');
        err.cancelled = true;
        job.reject(err);
        return;
      }
      logEvent('error', {
        op: job.op,
        stage: 'infer',
        error: safeErrorEnum(data.errorName),
        ms: Math.round(performance.now() - job.startedAt)
      });
      job.reject(new Error(data.error || 'Waifu2x 処理に失敗しました。'));
    };
    worker.onerror = (err) => {
      const msg = (err && err.message) ? err.message : 'Waifu2x ワーカーで予期しないエラーが発生しました';
      if (activeJob) {
        const job = activeJob;
        activeJob = null;
        logEvent('error', {
          op: job.op,
          stage: 'infer',
          error: 'Error',
          ms: Math.round(performance.now() - job.startedAt)
        });
        job.reject(new Error(msg));
      }
      terminateWorker();
    };
    return worker;
  }

  function attachWasmHelpersIfNeeded(w, forceWasm) {
    if (helperWorkers.length > 0) return;
    if (!forceWasm && webGpuAvailableCache !== false) return;
    const count = desiredWasmHelperCount();
    if (count <= 0) return;
    const url = getWorkerUrl();
    const portsForPrimary = [];
    for (let i = 0; i < count; i++) {
      try {
        const ch = new MessageChannel();
        const hw = new Worker(url);
        hw.postMessage({ type: 'helper_bind', port: ch.port1 }, [ch.port1]);
        helperWorkers.push(hw);
        portsForPrimary.push(ch.port2);
      } catch (_) {}
    }
    if (portsForPrimary.length > 0) {
      try {
        w.postMessage({ type: 'register_helpers', ports: portsForPrimary }, portsForPrimary);
      } catch (_) {}
    }
  }

  function terminateWorker() {
    if (helperWorkers.length > 0) {
      for (let i = 0; i < helperWorkers.length; i++) {
        try { helperWorkers[i].terminate(); } catch (_) {}
      }
      helperWorkers = [];
    }
    if (worker) {
      try { worker.terminate(); } catch (_) {}
      worker = null;
    }
  }

  function cancel() {
    if (!activeJob) return;
    const job = activeJob;
    activeJob = null;
    if (worker) {
      try { worker.postMessage({ type: 'cancel', id: job.id }); } catch (_) {}
    }
    terminateWorker();
    logEvent('cancelled', { op: job.op, ms: Math.round(performance.now() - job.startedAt) });
    const err = new Error('処理がキャンセルされました');
    err.cancelled = true;
    job.reject(err);
  }

  function runUpscale(blob, rawOptions, callbacks) {
    if (!blob) return Promise.reject(new Error('画像データがありません'));
    if (activeJob) cancel();
    const opts = normalizeOptions(rawOptions);
    const cb = callbacks || {};
    const jobId = ++jobCounter;
    const op = makeOpId();
    const startedAt = performance.now();
    const inputBytes = Number(blob.size) || 0;
    logEvent('start', {
      op,
      arch: opts.arch,
      style: opts.style,
      scale: opts.scale,
      noise: opts.noise,
      input_bytes: inputBytes
    });

    return new Promise((resolve, reject) => {
      activeJob = { id: jobId, op, opts, inputBytes, startedAt, resolve, reject, onProgress: cb.onProgress || null };
      Promise.resolve(cb.backend === 'wasm' ? false : detectWebGpuAvailable()).then((hasGpu) => {
        if (!activeJob || activeJob.id !== jobId) return;
        try {
          const w = ensureWorker();
          if (!hasGpu || cb.backend === 'wasm') {
            attachWasmHelpersIfNeeded(w, cb.backend === 'wasm');
          }
          w.postMessage({
            type: 'upscale',
            id: jobId,
            blob,
            options: opts,
            backend: cb.backend || null
          });
        } catch (err) {
          if (activeJob && activeJob.id === jobId) {
            activeJob = null;
            logEvent('error', {
              op,
              stage: 'load',
              error: safeErrorEnum(err && err.name),
              ms: Math.round(performance.now() - startedAt)
            });
            reject(err);
          }
        }
      }).catch((err) => {
        if (activeJob && activeJob.id === jobId) {
          activeJob = null;
          logEvent('error', {
            op,
            stage: 'load',
            error: safeErrorEnum(err && err.name),
            ms: Math.round(performance.now() - startedAt)
          });
          reject(err);
        }
      });
    });
  }

  async function clearModelCache() {
    let deleted = false;
    try {
      if (typeof caches !== 'undefined') {
        deleted = await caches.delete(MODEL_CACHE_NAME);
      }
    } catch (_) {}
    terminateWorker();
    return deleted;
  }

  async function getCacheCount() {
    try {
      if (typeof caches === 'undefined') return 0;
      const cache = await caches.open(MODEL_CACHE_NAME);
      const keys = await cache.keys();
      return keys.length;
    } catch (_) {
      return 0;
    }
  }

  // ---- Shared floating background progress pill (Waifu2x + Anime Denoise) ----
  function updateBgProgressPill(id, state) {
    if (typeof document === 'undefined') return;
    let host = document.getElementById('local-image-bg-pill-host');
    if (!host) {
      host = document.createElement('div');
      host.id = 'local-image-bg-pill-host';
      host.className = 'fixed top-14 left-1/2 -translate-x-1/2 z-[62] flex flex-col items-center gap-1.5 pointer-events-none';
      document.body.appendChild(host);
    }
    const pillId = 'local-image-bg-pill-' + id;
    let pill = document.getElementById(pillId);
    if (!state || !state.visible) {
      if (pill) pill.remove();
      return;
    }
    if (!pill) {
      pill = document.createElement('button');
      pill.id = pillId;
      pill.type = 'button';
      pill.setAttribute('data-progress-no-spinner', 'true');
      pill.className = 'pointer-events-auto flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/95 border border-sky-400/50 text-sky-100 text-xs shadow-lg backdrop-blur hover:bg-slate-800 transition max-w-[90vw]';
      host.appendChild(pill);
    }
    const pct = Math.max(0, Math.min(100, Math.round((Number(state.progress) || 0) * 100)));
    pill.innerHTML = `<i class="fas fa-wand-magic-sparkles text-sky-400 shrink-0" aria-hidden="true"></i><span class="truncate">${String(state.label || '処理中...').replace(/[<>&]/g, '')}</span><span class="font-mono text-[11px] text-sky-300 shrink-0">${pct}%</span>`;
    pill.onclick = typeof state.onClick === 'function' ? state.onClick : null;
  }

  const api = {
    MODEL_CACHE_NAME,
    LICENSE_TEXT,
    normalizeOptions,
    formatOptionsSummary,
    buildOutputFilename,
    runUpscale,
    cancel,
    isRunning() { return Boolean(activeJob); },
    clearModelCache,
    getCacheCount,
    updateBgProgressPill,
    getLicenseText() { return LICENSE_TEXT; }
  };

  if (typeof root !== 'undefined') root.Waifu2x = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
