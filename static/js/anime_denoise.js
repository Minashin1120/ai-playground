/*!
 * Client-side Anime Image Denoise Modal Controller
 *
 * Credits:
 * - gpt-anime-denoise (https://github.com/CXP-2024/gpt-anime-denoise) — MIT License, Copyright (c) 2026 CXP-2024
 * - GPT-anime-denoise-web (https://github.com/hhxki/GPT-anime-denoise-web) — MIT License, Copyright (c) 2026 CXP-2024
 * - Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License, Copyright (c) 2021, Xintao Wang
 * - ONNX Runtime Web — MIT License, Copyright (c) Microsoft Corporation
 */
(function () {
  'use strict';

  const MODEL_CACHE_NAME = 'anime-denoise-model-v1';
  const DEFAULT_DOWN = 0.6;
  const DEFAULT_LAM = 0.001;

  const LICENSE_TEXT = [
    'gpt-anime-denoise / GPT-anime-denoise-web — MIT License',
    'Copyright (c) 2026 CXP-2024',
    'https://github.com/CXP-2024/gpt-anime-denoise',
    'https://github.com/hhxki/GPT-anime-denoise-web',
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
    'Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License',
    'Copyright (c) 2021, Xintao Wang',
    'https://github.com/xinntao/Real-ESRGAN',
    '',
    'ONNX Runtime Web — MIT License',
    'Copyright (c) Microsoft Corporation',
    'https://github.com/microsoft/onnxruntime'
  ].join('\n');

  let worker = null;
  let jobCounter = 0;
  let webGpuProbeCache = null;
  const localOverrides = new WeakMap(); // imgEl -> { originalSrc, originalViewerSrc, denoisedUrl, active }

  const state = {
    open: false,
    minimized: false,
    mode: 'message', // 'message' | 'attachment' | 'local'
    filename: 'image.png',
    sourceServerRef: null,
    sourceBlob: null,
    originalUrl: null,
    resultBlob: null,
    resultUrl: null,
    showingOriginal: false,
    running: false,
    currentJobId: null,
    lastProgressLabel: '',
    lastProgressFrac: 0,
    backend: 'webgpu',
    down: DEFAULT_DOWN,
    lam: DEFAULT_LAM,
    targetImgEl: null,
    targetRow: null,
    onApplyAttachment: null,
    onAttachNewFile: null,
    onReuseFile: null,
    lastElapsed: null,
    lastWidth: 0,
    lastHeight: 0,
    lastBackend: null
  };

  function el(id) {
    return document.getElementById(id);
  }

  function logEvent(action, detail) {
    try {
      if (window.ActivityLog && typeof window.ActivityLog.log === 'function') {
        window.ActivityLog.log('anime_denoise.' + action, detail || {});
      }
    } catch (_) {}
  }

  function pixelBucket(w, h) {
    const mp = (w * h) / 1e6;
    if (mp < 1) return '<1MP';
    if (mp < 2.5) return '1-2.5MP';
    if (mp < 6) return '2.5-6MP';
    return '>=6MP';
  }

  function getWorkerUrl() {
    const cfg = window.CHAT_CONFIG && window.CHAT_CONFIG.urls ? window.CHAT_CONFIG.urls : {};
    return cfg.animeDenoiseWorker || '/static/js/anime_denoise_worker.min.js';
  }

  function getModelUrl() {
    const cfg = window.CHAT_CONFIG && window.CHAT_CONFIG.urls ? window.CHAT_CONFIG.urls : {};
    return cfg.animeDenoiseModel || '/models/anime-denoise/esrgan.onnx';
  }

  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker(getWorkerUrl());
    worker.onmessage = handleWorkerMessage;
    worker.onerror = function (err) {
      const msg = (err && err.message) ? err.message : 'ワーカーで予期しないエラーが発生しました';
      if (state.running) {
        state.running = false;
        state.currentJobId = null;
        showError(msg);
        logEvent('error');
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

  function probeWebGpu() {
    if (webGpuProbeCache) return Promise.resolve(webGpuProbeCache);
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      webGpuProbeCache = { available: false, reason: 'no_webgpu' };
      return Promise.resolve(webGpuProbeCache);
    }
    return navigator.gpu.requestAdapter().then(
      (adapter) => {
        webGpuProbeCache = adapter
          ? { available: true }
          : { available: false, reason: 'no_adapter' };
        return webGpuProbeCache;
      },
      () => {
        webGpuProbeCache = { available: false, reason: 'adapter_error' };
        return webGpuProbeCache;
      }
    );
  }

  function buildOutputFilename(name) {
    const base = String(name || 'image').replace(/^.*[\\/]/, '').replace(/\.[^.]+$/, '') || 'image';
    const clean = base.replace(/_denoised$/i, '');
    return `${clean}_denoised.png`;
  }

  function revokeTempUrls() {
    if (state.originalUrl) {
      try { URL.revokeObjectURL(state.originalUrl); } catch (_) {}
      state.originalUrl = null;
    }
    if (state.resultUrl) {
      try { URL.revokeObjectURL(state.resultUrl); } catch (_) {}
      state.resultUrl = null;
    }
  }

  function updateBgPill() {
    let host = document.getElementById('local-image-bg-pill-host');
    if (!host) {
      host = document.createElement('div');
      host.id = 'local-image-bg-pill-host';
      host.className = 'fixed top-14 left-1/2 -translate-x-1/2 z-[62] flex flex-col items-center gap-1.5 pointer-events-none';
      document.body.appendChild(host);
    }
    const pillId = 'local-image-bg-pill-anime-denoise';
    let pill = document.getElementById(pillId);
    const shouldShow = state.minimized && (state.running || Boolean(state.resultBlob));
    if (!shouldShow) {
      if (pill) pill.remove();
      return;
    }
    if (!pill) {
      pill = document.createElement('button');
      pill.id = pillId;
      pill.type = 'button';
      pill.setAttribute('data-progress-no-spinner', 'true');
      host.appendChild(pill);
    }
    const done = !state.running && Boolean(state.resultBlob);
    pill.className = done
      ? 'pointer-events-auto flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-950/95 border border-emerald-400/60 text-emerald-100 text-xs shadow-lg backdrop-blur hover:bg-emerald-900 transition max-w-[90vw]'
      : 'pointer-events-auto flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/95 border border-sky-400/50 text-sky-100 text-xs shadow-lg backdrop-blur hover:bg-slate-800 transition max-w-[90vw]';
    const pct = Math.max(0, Math.min(100, Math.round((Number(state.lastProgressFrac) || 0) * 100)));
    const labelText = done
      ? 'ノイズ除去完了（タップで確認）'
      : `ノイズ除去: ${state.lastProgressLabel || '処理中...'}`;
    pill.innerHTML = `<i class="fas fa-wand-magic-sparkles ${done ? 'text-emerald-400' : 'text-sky-400'} shrink-0" aria-hidden="true"></i><span class="truncate">${String(labelText).replace(/[<>&]/g, '')}</span>${done ? '' : `<span class="font-mono text-[11px] text-sky-300 shrink-0">${pct}%</span>`}`;
    pill.onclick = () => {
      state.minimized = false;
      updateBgPill();
      openModalShell();
      updatePreviewImage();
      updateMetaText();
      updateFooterButtons();
    };
  }

  function setProgress(label, frac) {
    state.lastProgressLabel = label || '処理中...';
    state.lastProgressFrac = Number(frac) || 0;
    const box = el('anime-denoise-progress');
    const text = el('anime-denoise-status-text');
    const bar = el('anime-denoise-progress-bar');
    if (box) box.classList.remove('hidden');
    if (text) text.textContent = label || '処理中...';
    if (bar) {
      const pct = Math.max(0, Math.min(100, Math.round((Number(frac) || 0) * 100)));
      bar.style.width = pct + '%';
    }
    updateBgPill();
  }

  function hideProgress() {
    const box = el('anime-denoise-progress');
    if (box) box.classList.add('hidden');
  }

  function showError(message) {
    hideProgress();
    const box = el('anime-denoise-error');
    const text = el('anime-denoise-error-text');
    if (text) text.textContent = message || 'ノイズ除去に失敗しました。';
    if (box) box.classList.remove('hidden');
    updateFooterButtons();
  }

  function clearError() {
    const box = el('anime-denoise-error');
    if (box) box.classList.add('hidden');
  }

  function showWebGpuWarning(visible) {
    const box = el('anime-denoise-webgpu-warning');
    if (box) box.classList.toggle('hidden', !visible);
  }

  function updatePreviewImage() {
    const img = el('anime-denoise-preview-img');
    const badge = el('anime-denoise-compare-badge');
    const afterBtn = el('anime-denoise-tab-after');
    const beforeBtn = el('anime-denoise-tab-before');
    const compareBar = el('anime-denoise-compare-bar');
    const hasResult = Boolean(state.resultUrl);

    if (compareBar) compareBar.classList.toggle('hidden', !hasResult);
    const showOrig = !hasResult || state.showingOriginal;
    if (img) {
      img.src = showOrig ? (state.originalUrl || '') : (state.resultUrl || '');
    }
    if (badge) {
      badge.textContent = hasResult ? (showOrig ? '元画像' : '除去後') : '元画像';
      badge.classList.remove('hidden');
    }
    if (afterBtn) afterBtn.classList.toggle('active', hasResult && !showOrig);
    if (beforeBtn) beforeBtn.classList.toggle('active', !hasResult || showOrig);
  }

  function updateMetaText() {
    const meta = el('anime-denoise-meta');
    if (!meta) return;
    if (!state.resultBlob) {
      meta.textContent = '';
      meta.classList.add('hidden');
      return;
    }
    const backendLabel = state.lastBackend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)';
    const downPct = Math.round(state.down * 100);
    const elapsedText = state.lastElapsed != null ? `${state.lastElapsed.toFixed(1)}秒` : '';
    const parts = [
      state.lastWidth && state.lastHeight ? `${state.lastWidth}×${state.lastHeight}` : '',
      elapsedText,
      backendLabel,
      `${downPct}% + L0 ${state.lam}`
    ].filter(Boolean);
    meta.textContent = parts.join(' • ');
    meta.classList.remove('hidden');
  }

  function updateFooterButtons() {
    const hasResult = Boolean(state.resultBlob) && !state.running;
    const cancelRunBtn = el('anime-denoise-cancel-run');
    const saveBtn = el('anime-denoise-save-btn');
    const syncChatBtn = el('anime-denoise-sync-chat-btn');
    const swapBtn = el('anime-denoise-swap-btn');
    const reuseBtn = el('anime-denoise-reuse-btn');
    const applyBtn = el('anime-denoise-apply-btn');
    const attachBtn = el('anime-denoise-attach-btn');
    const rerunBtn = el('anime-denoise-rerun-btn');

    if (cancelRunBtn) cancelRunBtn.classList.toggle('hidden', !state.running);
    if (rerunBtn) rerunBtn.disabled = state.running || !state.sourceBlob;

    if (saveBtn) {
      saveBtn.classList.toggle('hidden', !hasResult);
      saveBtn.textContent = state.mode === 'local' ? '保存のみ' : 'PNGを保存';
    }
    if (syncChatBtn) {
      syncChatBtn.classList.toggle('hidden', !hasResult);
    }
    if (swapBtn) {
      const canSwap = hasResult && state.mode === 'message' && Boolean(state.targetImgEl && state.targetImgEl.isConnected);
      swapBtn.classList.toggle('hidden', !canSwap);
      if (canSwap) {
        const rec = localOverrides.get(state.targetImgEl);
        swapBtn.textContent = rec && rec.active ? '元の表示に戻す' : '画面上で適用';
      }
    }
    if (reuseBtn) {
      const canReuse = hasResult && state.mode === 'message' && typeof state.onReuseFile === 'function';
      reuseBtn.classList.toggle('hidden', !canReuse);
    }
    if (applyBtn) {
      const canApply = hasResult && state.mode === 'attachment' && typeof state.onApplyAttachment === 'function';
      applyBtn.classList.toggle('hidden', !canApply);
    }
    if (attachBtn) {
      const canAttach = hasResult && state.mode === 'local' && typeof state.onAttachNewFile === 'function';
      attachBtn.classList.toggle('hidden', !canAttach);
    }
  }

  function handleWorkerMessage(event) {
    const data = event && event.data ? event.data : {};
    if (!data.id || data.id !== state.currentJobId) return;

    if (data.type === 'progress') {
      setProgress(data.label, data.progress);
      return;
    }
    if (data.type === 'done') {
      state.running = false;
      state.currentJobId = null;
      if (state.resultUrl) {
        try { URL.revokeObjectURL(state.resultUrl); } catch (_) {}
      }
      state.resultBlob = data.blob;
      state.resultUrl = URL.createObjectURL(data.blob);
      state.showingOriginal = false;
      state.lastElapsed = data.elapsed;
      state.lastWidth = data.width;
      state.lastHeight = data.height;
      state.lastBackend = data.backend;
      hideProgress();
      clearError();
      updatePreviewImage();
      updateMetaText();
      updateFooterButtons();
      updateBgPill();
      if (state.minimized && typeof window.showToast === 'function') {
        window.showToast('バックグラウンドのノイズ除去が完了しました（上部バーから確認できます）', 'success');
      }
      logEvent('done', {
        ms: Math.round((data.elapsed || 0) * 1000),
        width: data.width || 0,
        height: data.height || 0
      });
      return;
    }
    if (data.type === 'cancelled') {
      state.running = false;
      state.currentJobId = null;
      hideProgress();
      updateFooterButtons();
      logEvent('cancelled');
      return;
    }
    if (data.type === 'error') {
      state.running = false;
      state.currentJobId = null;
      showError(data.error || 'ノイズ除去に失敗しました。');
      if (state.minimized) {
        state.minimized = false;
        updateBgPill();
        if (typeof window.showToast === 'function') {
          window.showToast(data.error || 'ノイズ除去に失敗しました。', 'error', true);
        }
      }
      logEvent('error');
    }
  }

  function startProcessing(backend) {
    if (!state.sourceBlob) return;
    clearError();
    showWebGpuWarning(false);
    state.backend = backend || 'webgpu';
    state.running = true;
    const jobId = ++jobCounter;
    state.currentJobId = jobId;
    setProgress(state.backend === 'webgpu' ? 'WebGPUで準備中...' : 'CPU (WASM) で準備中...', 0.02);
    updateFooterButtons();
    logEvent('start', { scale: state.down });

    try {
      const w = ensureWorker();
      w.postMessage({
        type: 'denoise',
        id: jobId,
        blob: state.sourceBlob,
        down: state.down,
        lam: state.lam,
        backend: state.backend,
        modelUrl: getModelUrl()
      });
    } catch (err) {
      state.running = false;
      state.currentJobId = null;
      showError((err && err.message) ? err.message : 'ワーカーを起動できませんでした。');
      logEvent('error');
    }
  }

  function cancelCurrentJob() {
    if (!state.running) return;
    const oldId = state.currentJobId;
    state.running = false;
    state.currentJobId = null;
    if (worker && oldId) {
      try { worker.postMessage({ type: 'cancel', id: oldId }); } catch (_) {}
    }
    // Terminate to stop heavy WASM/WebGPU work immediately.
    terminateWorker();
    hideProgress();
    updateFooterButtons();
    logEvent('cancelled');
  }

  function syncParameterInputs() {
    const downRange = el('anime-denoise-down');
    const downVal = el('anime-denoise-down-val');
    const lamRange = el('anime-denoise-l0');
    const lamVal = el('anime-denoise-l0-val');
    if (downRange) downRange.value = String(Math.round(state.down * 100));
    if (downVal) downVal.textContent = `${Math.round(state.down * 100)}%`;
    if (lamRange) lamRange.value = String(state.lam);
    if (lamVal) lamVal.textContent = state.lam === 0 ? 'OFF (0)' : String(state.lam);
  }

  function openModalShell() {
    const modal = el('anime-denoise-modal');
    if (!modal) return false;
    const licensePre = el('anime-denoise-license-text');
    if (licensePre && !licensePre.textContent) {
      licensePre.textContent = LICENSE_TEXT;
    }
    if (typeof window.showModal === 'function') {
      window.showModal(modal);
    } else {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }
    state.open = true;
    return true;
  }

  function minimizeModalToBackground() {
    const modal = el('anime-denoise-modal');
    if (modal) {
      if (typeof window.hideModal === 'function') {
        window.hideModal(modal);
      } else {
        modal.classList.add('hidden');
        modal.classList.remove('flex');
      }
    }
    state.open = false;
    state.minimized = true;
    updateBgPill();
    if (typeof window.showToast === 'function') {
      window.showToast('バックグラウンドでノイズ除去を続行します', 'info');
    }
  }

  function closeModal(forceDiscard) {
    if (state.running && !forceDiscard) {
      minimizeModalToBackground();
      return;
    }
    cancelCurrentJob();
    state.minimized = false;
    updateBgPill();
    const modal = el('anime-denoise-modal');
    if (modal) {
      if (typeof window.hideModal === 'function') {
        window.hideModal(modal);
      } else {
        modal.classList.add('hidden');
        modal.classList.remove('flex');
      }
    }
    state.open = false;
    state.sourceServerRef = null;
    state.sourceBlob = null;
    state.resultBlob = null;
    state.targetImgEl = null;
    state.targetRow = null;
    state.onApplyAttachment = null;
    state.onAttachNewFile = null;
    state.onReuseFile = null;
    revokeTempUrls();
  }

  async function saveResultToChatHistory() {
    if (!state.resultBlob) return;
    const sync = window.LocalImageSync;
    if (!sync || typeof sync.saveOrQueueLocalTurn !== 'function') {
      if (typeof window.showToast === 'function') {
        window.showToast('同期モジュールが利用できません', 'error', true);
      }
      return;
    }
    const syncBtn = el('anime-denoise-sync-chat-btn');
    if (syncBtn) syncBtn.disabled = true;
    try {
      const outName = buildOutputFilename(state.filename);
      const downPct = Math.round(state.down * 100);
      const backendLabel = state.lastBackend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)';
      const elapsedText = state.lastElapsed != null ? `${state.lastElapsed.toFixed(1)}秒` : '';
      const meta = [
        state.lastWidth && state.lastHeight ? `${state.lastWidth}×${state.lastHeight}` : '',
        elapsedText,
        backendLabel,
        `${downPct}% + L0 ${state.lam}`
      ].filter(Boolean).join(' • ');
      const threadId = (typeof window.currentThreadId !== 'undefined' && window.currentThreadId) ? window.currentThreadId : null;
      const result = await sync.saveOrQueueLocalTurn({
        model: 'anime-denoise',
        thread_id: threadId,
        message: `ノイズ除去 (${downPct}% + L0 ${state.lam})`,
        assistant_content: `**ノイズ除去 完了（端末内処理）**\n- ${outName}: ${meta}`,
        userImages: state.sourceServerRef
          ? [{ serverRef: state.sourceServerRef, filename: state.filename }]
          : (state.sourceBlob ? [{ blob: state.sourceBlob, filename: state.filename }] : []),
        outputImages: [{ blob: state.resultBlob, filename: outName }],
        prompt_options: {
          anime_denoise_down: String(state.down),
          anime_denoise_l0: String(state.lam)
        }
      });
      if (result && result.saved) {
        if (typeof window.showToast === 'function') {
          window.showToast('ノイズ除去結果をチャットへ保存・同期しました', 'success');
        }
        if (typeof window.loadThreads === 'function') window.loadThreads();
        if (result.saved.thread_id && typeof window.loadMessages === 'function') {
          if (!threadId || String(threadId) === String(result.saved.thread_id)) {
            window.loadMessages(result.saved.thread_id);
          }
        }
        closeModal(true);
      } else if (result && result.queued) {
        if (typeof window.showToast === 'function') {
          window.showToast('オフラインのため端末に保存しました。オンライン復帰時に自動同期します', 'info', true);
        }
        closeModal(true);
      } else {
        throw (result && result.error) || new Error('チャットへの保存に失敗しました');
      }
    } catch (err) {
      if (typeof window.showToast === 'function') {
        window.showToast((err && err.message) || 'チャットへの保存に失敗しました', 'error', true);
      }
    } finally {
      if (syncBtn) syncBtn.disabled = false;
    }
  }

  async function openWithBlob(blob, options) {
    bindEventsOnce();
    if (!openModalShell()) return;
    cancelCurrentJob();
    revokeTempUrls();
    clearError();
    showWebGpuWarning(false);

    state.minimized = false;
    updateBgPill();
    state.mode = options.mode || 'message';
    state.filename = options.filename || 'image.png';
    state.sourceServerRef = options.serverRef || null;
    state.sourceBlob = blob;
    state.originalUrl = URL.createObjectURL(blob);
    state.resultBlob = null;
    state.resultUrl = null;
    state.showingOriginal = false;
    state.down = DEFAULT_DOWN;
    state.lam = DEFAULT_LAM;
    state.targetImgEl = options.imgEl || null;
    state.targetRow = options.row || null;
    state.onApplyAttachment = options.onApplyAttachment || null;
    state.onAttachNewFile = options.onAttachNewFile || null;
    state.onReuseFile = options.onReuseFile || null;
    state.lastElapsed = null;
    state.lastWidth = 0;
    state.lastHeight = 0;
    state.lastBackend = null;

    syncParameterInputs();
    updatePreviewImage();
    updateMetaText();
    updateFooterButtons();

    const probe = await probeWebGpu();
    if (!state.open) return;
    if (probe.available) {
      startProcessing('webgpu');
    } else {
      hideProgress();
      showWebGpuWarning(true);
      updateFooterButtons();
    }
  }

  async function fetchImageBlob(url) {
    const resp = await fetch(url, { credentials: 'same-origin' });
    if (!resp.ok) throw new Error(`画像の読み込みに失敗しました (HTTP ${resp.status})`);
    const blob = await resp.blob();
    if (!blob || !blob.size) throw new Error('画像データが空です');
    return blob;
  }

  function downloadResultPng() {
    if (!state.resultBlob) return;
    const outName = buildOutputFilename(state.filename);
    const url = URL.createObjectURL(state.resultBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = outName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => {
      try { URL.revokeObjectURL(url); } catch (_) {}
    }, 3000);
    if (typeof window.showToast === 'function') {
      window.showToast('ノイズ除去後のPNGを保存しました', 'success');
    }
  }

  function toggleInViewSwap() {
    const imgEl = state.targetImgEl;
    if (!imgEl || !imgEl.isConnected || !state.resultBlob) return;
    let rec = localOverrides.get(imgEl);
    if (rec && rec.active) {
      imgEl.src = rec.originalSrc;
      if (rec.originalViewerSrc) imgEl.dataset.viewerSrc = rec.originalViewerSrc;
      rec.active = false;
      updateSwapButtonBadge(imgEl, false);
      if (typeof window.showToast === 'function') {
        window.showToast('元の画像表示に戻しました', 'info');
      }
      updateFooterButtons();
      return;
    }
    if (rec && rec.denoisedUrl) {
      try { URL.revokeObjectURL(rec.denoisedUrl); } catch (_) {}
    }
    const persistentUrl = URL.createObjectURL(state.resultBlob);
    rec = {
      originalSrc: rec ? rec.originalSrc : imgEl.src,
      originalViewerSrc: rec ? rec.originalViewerSrc : (imgEl.dataset.viewerSrc || imgEl.src),
      denoisedUrl: persistentUrl,
      active: true
    };
    localOverrides.set(imgEl, rec);
    imgEl.src = persistentUrl;
    imgEl.dataset.viewerSrc = persistentUrl;
    updateSwapButtonBadge(imgEl, true);
    if (typeof window.showToast === 'function') {
      window.showToast('チャット上の表示を除去後の画像に切り替えました（端末内のみ）', 'success');
    }
    updateFooterButtons();
  }

  function updateSwapButtonBadge(imgEl, active) {
    try {
      const frame = imgEl.closest('.chat-image-frame');
      const wrap = frame && frame.parentElement;
      const btn = wrap && wrap.querySelector('.chat-image-denoise-btn');
      if (btn) {
        btn.classList.toggle('is-denoised', Boolean(active));
        const label = btn.querySelector('.chat-image-denoise-label');
        if (label) label.textContent = active ? 'ノイズ除去済み' : 'ノイズ除去';
      }
    } catch (_) {}
  }

  let eventsBound = false;
  function bindEventsOnce() {
    if (eventsBound) return;
    const modal = el('anime-denoise-modal');
    if (!modal) return;
    eventsBound = true;

    const closeBtn = el('anime-denoise-close');
    const closeFooterBtn = el('anime-denoise-close-btn');
    const bgBtn = el('anime-denoise-bg-btn');
    const cancelRunBtn = el('anime-denoise-cancel-run');
    const wasmProceedBtn = el('anime-denoise-wasm-proceed');
    const tabAfter = el('anime-denoise-tab-after');
    const tabBefore = el('anime-denoise-tab-before');
    const previewImg = el('anime-denoise-preview-img');
    const downRange = el('anime-denoise-down');
    const lamRange = el('anime-denoise-l0');
    const rerunBtn = el('anime-denoise-rerun-btn');
    const saveBtn = el('anime-denoise-save-btn');
    const syncChatBtn = el('anime-denoise-sync-chat-btn');
    const swapBtn = el('anime-denoise-swap-btn');
    const reuseBtn = el('anime-denoise-reuse-btn');
    const applyBtn = el('anime-denoise-apply-btn');
    const attachBtn = el('anime-denoise-attach-btn');

    if (closeBtn) closeBtn.addEventListener('click', () => closeModal(false));
    if (closeFooterBtn) closeFooterBtn.addEventListener('click', () => closeModal(false));
    if (bgBtn) bgBtn.addEventListener('click', minimizeModalToBackground);
    if (cancelRunBtn) cancelRunBtn.addEventListener('click', cancelCurrentJob);
    if (syncChatBtn) syncChatBtn.addEventListener('click', saveResultToChatHistory);
    if (wasmProceedBtn) wasmProceedBtn.addEventListener('click', () => startProcessing('wasm'));

    if (tabAfter) tabAfter.addEventListener('click', () => { state.showingOriginal = false; updatePreviewImage(); });
    if (tabBefore) tabBefore.addEventListener('click', () => { state.showingOriginal = true; updatePreviewImage(); });

    if (previewImg) {
      const holdStart = (e) => {
        if (!state.resultUrl || state.showingOriginal) return;
        e.preventDefault();
        state.showingOriginal = true;
        updatePreviewImage();
        previewImg.dataset.holdComparing = '1';
      };
      const holdEnd = () => {
        if (previewImg.dataset.holdComparing !== '1') return;
        delete previewImg.dataset.holdComparing;
        state.showingOriginal = false;
        updatePreviewImage();
      };
      previewImg.addEventListener('pointerdown', holdStart);
      window.addEventListener('pointerup', holdEnd);
      window.addEventListener('pointercancel', holdEnd);
    }

    if (downRange) {
      downRange.addEventListener('input', () => {
        state.down = Math.max(0.5, Math.min(0.8, Number(downRange.value) / 100));
        syncParameterInputs();
      });
    }
    if (lamRange) {
      lamRange.addEventListener('input', () => {
        state.lam = Math.max(0, Math.min(0.003, Number(lamRange.value)));
        syncParameterInputs();
      });
    }
    if (rerunBtn) {
      rerunBtn.addEventListener('click', () => startProcessing(state.backend));
    }

    if (saveBtn) saveBtn.addEventListener('click', downloadResultPng);
    if (swapBtn) swapBtn.addEventListener('click', toggleInViewSwap);
    if (reuseBtn) {
      reuseBtn.addEventListener('click', async () => {
        if (!state.resultBlob || typeof state.onReuseFile !== 'function') return;
        const file = new File([state.resultBlob], buildOutputFilename(state.filename), { type: 'image/png' });
        const cb = state.onReuseFile;
        closeModal(true);
        await cb(file);
      });
    }
    if (applyBtn) {
      applyBtn.addEventListener('click', async () => {
        if (!state.resultBlob || typeof state.onApplyAttachment !== 'function') return;
        const blob = state.resultBlob;
        const name = buildOutputFilename(state.filename);
        const cb = state.onApplyAttachment;
        closeModal(true);
        await cb(blob, name);
      });
    }
    if (attachBtn) {
      attachBtn.addEventListener('click', async () => {
        if (!state.resultBlob || typeof state.onAttachNewFile !== 'function') return;
        const file = new File([state.resultBlob], buildOutputFilename(state.filename), { type: 'image/png' });
        const cb = state.onAttachNewFile;
        closeModal(true);
        await cb(file);
      });
    }

    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal(false);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && state.open) closeModal(false);
    });
  }

  window.AnimeDenoise = {
    async openForMessageImage(options) {
      const opts = options || {};
      const imgEl = opts.imgEl || null;
      const rec = imgEl ? localOverrides.get(imgEl) : null;
      const fetchUrl = (rec && rec.originalViewerSrc) ? rec.originalViewerSrc : (opts.url || (imgEl && (imgEl.dataset.viewerSrc || imgEl.src)) || '');
      if (!fetchUrl) return;
      try {
        bindEventsOnce();
        openModalShell();
        setProgress('画像を読み込み中...', 0.01);
        const blob = await fetchImageBlob(fetchUrl);
        let serverRef = null;
        try {
          const parsedPath = new URL(fetchUrl, window.location.origin).pathname;
          if (parsedPath.startsWith('/files/')) serverRef = decodeURIComponent(parsedPath.slice(7));
        } catch (_) {}
        await openWithBlob(blob, {
          mode: 'message',
          filename: opts.filename || 'image.png',
          serverRef,
          imgEl,
          onReuseFile: opts.onReuseFile
        });
      } catch (err) {
        showError((err && err.message) ? err.message : '画像を読み込めませんでした。');
      }
    },

    async openForAttachmentRow(options) {
      const opts = options || {};
      try {
        bindEventsOnce();
        openModalShell();
        setProgress('画像を読み込み中...', 0.01);
        const blob = opts.blob || (opts.url ? await fetchImageBlob(opts.url) : null);
        if (!blob) throw new Error('添付画像を取得できませんでした。');
        await openWithBlob(blob, {
          mode: 'attachment',
          filename: opts.filename || 'attachment.png',
          row: opts.row || null,
          onApplyAttachment: opts.onApplyAttachment
        });
      } catch (err) {
        showError((err && err.message) ? err.message : '添付画像を読み込めませんでした。');
      }
    },

    async openForLocalFile(file, options) {
      if (!file) return;
      const opts = options || {};
      await openWithBlob(file, {
        mode: 'local',
        filename: file.name || 'image.png',
        onAttachNewFile: opts.onAttachNewFile
      });
    },

    close: closeModal,

    async clearModelCache() {
      try {
        if (typeof caches !== 'undefined') await caches.delete(MODEL_CACHE_NAME);
      } catch (_) {}
      terminateWorker();
    },

    getLicenseText() {
      return LICENSE_TEXT;
    }
  };
})();
