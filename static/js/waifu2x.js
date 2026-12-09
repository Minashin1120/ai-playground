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
      const job = activeJob;
      activeJob = null;
      if (data.type === 'done') {
        logEvent('done', {
          ms: Math.round((data.elapsed || 0) * 1000),
          width: data.width || 0,
          height: data.height || 0
        });
        job.resolve(data);
        return;
      }
      if (data.type === 'cancelled') {
        logEvent('cancelled');
        const err = new Error('処理がキャンセルされました');
        err.cancelled = true;
        job.reject(err);
        return;
      }
      logEvent('error');
      job.reject(new Error(data.error || 'Waifu2x 処理に失敗しました。'));
    };
    worker.onerror = (err) => {
      const msg = (err && err.message) ? err.message : 'Waifu2x ワーカーで予期しないエラーが発生しました';
      if (activeJob) {
        const job = activeJob;
        activeJob = null;
        logEvent('error');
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
    logEvent('cancelled');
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
    logEvent('start', { scale: opts.scale });

    return new Promise((resolve, reject) => {
      activeJob = { id: jobId, resolve, reject, onProgress: cb.onProgress || null };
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
            logEvent('error');
            reject(err);
          }
        }
      }).catch((err) => {
        if (activeJob && activeJob.id === jobId) {
          activeJob = null;
          logEvent('error');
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
