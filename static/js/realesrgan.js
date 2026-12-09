/*!
 * Client-side Real-ESRGAN Model Controller (Browser Local WebGPU / WASM)
 *
 * Models & Architecture:
 * - Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN) — BSD-3-Clause License, Copyright (c) 2021, Xintao Wang
 * - ONNX Runtime Web — MIT License, Copyright (c) Microsoft Corporation
 */
(function (root) {
  'use strict';

  const MODEL_CACHE_NAME = 'realesrgan-model-v1';

  const MODEL_META = {
    'realesr-general-x4v3': { label: 'General v3', netScale: 4, supportsDenoise: true },
    'RealESRGAN_x4plus': { label: 'x4plus', netScale: 4, supportsDenoise: false },
    'RealESRGAN_x2plus': { label: 'x2plus', netScale: 2, supportsDenoise: false },
    'RealESRGAN_x4plus_anime_6B': { label: 'x4plus Anime 6B', netScale: 4, supportsDenoise: false },
    'realesr-animevideov3': { label: 'AnimeVideo v3', netScale: 4, supportsDenoise: false }
  };

  const LICENSE_TEXT = [
    'Real-ESRGAN — BSD 3-Clause License',
    'Copyright (c) 2021, Xintao Wang (https://github.com/xinntao/Real-ESRGAN)',
    '',
    'Redistribution and use in source and binary forms, with or without',
    'modification, are permitted provided that the following conditions are met:',
    '1. Redistributions of source code must retain the above copyright notice,',
    '   this list of conditions and the following disclaimer.',
    '2. Redistributions in binary form must reproduce the above copyright notice,',
    '   this list of conditions and the following disclaimer in the documentation',
    '   and/or other materials provided with the distribution.',
    '3. Neither the name of the copyright holder nor the names of its contributors',
    '   may be used to endorse or promote products derived from this software',
    '   without specific prior written permission.',
    '',
    'ONNX Runtime Web — MIT License',
    'Copyright (c) Microsoft Corporation (https://github.com/microsoft/onnxruntime)'
  ].join('\n');

  let worker = null;
  let jobCounter = 0;
  let activeJob = null;

  function logEvent(action, detail) {
    try {
      if (window.ActivityLog && typeof window.ActivityLog.log === 'function') {
        window.ActivityLog.log('realesrgan.' + action, detail || {});
      }
    } catch (_) {}
  }

  function getWorkerUrl() {
    const cfg = (typeof window !== 'undefined' && window.CHAT_CONFIG && window.CHAT_CONFIG.urls) ? window.CHAT_CONFIG.urls : {};
    return cfg.realesrganWorker || '/static/js/realesrgan_worker.min.js';
  }

  function normalizeOptions(raw) {
    const opts = raw || {};
    const rawModel = String(opts.model || 'realesr-general-x4v3').trim();
    const model = Object.prototype.hasOwnProperty.call(MODEL_META, rawModel)
      ? rawModel
      : 'realesr-general-x4v3';
    const meta = MODEL_META[model];
    const rawOutscale = opts.outscale == null || opts.outscale === '' ? 'auto' : String(opts.outscale).trim().toLowerCase();
    let outscale = 'auto';
    let effectiveScale = meta.netScale;
    if (rawOutscale === '1' || rawOutscale === '2' || rawOutscale === '3' || rawOutscale === '4') {
      outscale = rawOutscale;
      effectiveScale = Number(rawOutscale);
    }
    let denoise = Number(opts.denoise);
    if (!Number.isFinite(denoise)) denoise = 1.0;
    if (denoise < 0) denoise = 0;
    else if (denoise > 1) denoise = 1;
    denoise = Math.round(denoise * 100) / 100;
    return { model, outscale, effectiveScale, denoise };
  }

  function formatOptionsSummary(raw) {
    const o = normalizeOptions(raw);
    const meta = MODEL_META[o.model] || MODEL_META['realesr-general-x4v3'];
    const parts = [meta.label, `${o.effectiveScale}x`];
    if (meta.supportsDenoise) {
      parts.push(`dn=${o.denoise.toFixed(2).replace(/0$/, '')}`);
    }
    return parts.join(' / ');
  }

  function buildOutputFilename(name, opts) {
    const o = normalizeOptions(opts);
    const base = String(name || 'image').replace(/^.*[\\/]/, '').replace(/\.[^.]+$/, '') || 'image';
    const clean = base.replace(/_realesrgan(_\dx)?$/i, '');
    return `${clean}_realesrgan_${o.effectiveScale}x.png`;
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
      job.reject(new Error(data.error || 'Real-ESRGAN 処理に失敗しました。'));
    };
    worker.onerror = (err) => {
      const msg = (err && err.message) ? err.message : 'Real-ESRGAN ワーカーで予期しないエラーが発生しました';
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

  function terminateWorker() {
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
    logEvent('start', { scale: opts.effectiveScale });

    return new Promise((resolve, reject) => {
      activeJob = { id: jobId, resolve, reject, onProgress: cb.onProgress || null };
      try {
        const w = ensureWorker();
        w.postMessage({
          type: 'upscale',
          id: jobId,
          blob,
          options: opts,
          backend: cb.backend || null
        });
      } catch (err) {
        activeJob = null;
        logEvent('error');
        reject(err);
      }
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

  // ---- Shared floating background progress pill (Waifu2x + Real-ESRGAN + Anime Denoise) ----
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
      pill.className = 'pointer-events-auto flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/95 border border-emerald-400/50 text-emerald-100 text-xs shadow-lg backdrop-blur hover:bg-slate-800 transition max-w-[90vw]';
      host.appendChild(pill);
    }
    const pct = Math.max(0, Math.min(100, Math.round((Number(state.progress) || 0) * 100)));
    pill.innerHTML = `<i class="fas fa-magnifying-glass-plus text-emerald-400 shrink-0" aria-hidden="true"></i><span class="truncate">${String(state.label || '処理中...').replace(/[<>&]/g, '')}</span><span class="font-mono text-[11px] text-emerald-300 shrink-0">${pct}%</span>`;
    pill.onclick = typeof state.onClick === 'function' ? state.onClick : null;
  }

  const api = {
    MODEL_CACHE_NAME,
    MODEL_META,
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

  if (typeof root !== 'undefined') root.RealEsrgan = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
