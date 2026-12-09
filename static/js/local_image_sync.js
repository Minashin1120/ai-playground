/*!
 * Shared Client-side Local Image Turn Persistence & Offline-to-Online Auto-Sync Queue
 * Used by local Waifu2x model execution and local Anime Denoise.
 * Zero server-side image inference: only uploads static images and saves chat history records.
 */
(function (root) {
  'use strict';

  const DB_NAME = 'local-image-pending-sync-v1';
  const STORE_NAME = 'pending_turns';
  const DB_VERSION = 1;
  let flushing = false;
  let autoBound = false;

  function getCsrfToken() {
    try {
      if (typeof window.csrfToken === 'string' && window.csrfToken) return window.csrfToken;
      const meta = document.querySelector('meta[name="csrf-token"]');
      if (meta && meta.getAttribute('content')) return meta.getAttribute('content');
    } catch (_) {}
    return '';
  }

  function getSaveUrl() {
    const cfg = (typeof window !== 'undefined' && window.CHAT_CONFIG && window.CHAT_CONFIG.urls) ? window.CHAT_CONFIG.urls : {};
    return cfg.localModelSave || '/api/local_model/save';
  }

  function openDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') {
        reject(new Error('IndexedDB unavailable'));
        return;
      }
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'client_request_id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('IndexedDB open failed'));
    });
  }

  async function putPending(record) {
    const db = await openDb();
    try {
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error || new Error('IndexedDB put failed'));
      });
    } finally {
      db.close();
    }
  }

  async function deletePending(id) {
    const db = await openDb();
    try {
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error || new Error('IndexedDB delete failed'));
      });
    } finally {
      db.close();
    }
  }

  async function listPending() {
    const db = await openDb();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const req = tx.objectStore(STORE_NAME).getAll();
        req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
        req.onerror = () => reject(req.error || new Error('IndexedDB getAll failed'));
      });
    } finally {
      db.close();
    }
  }

  async function uploadStaticBlob(blob, filename) {
    const fd = new FormData();
    const safeName = String(filename || 'image.png').replace(/^.*[\\/]/, '') || 'image.png';
    fd.append('file', blob, safeName);
    const headers = {};
    const csrf = getCsrfToken();
    if (csrf) headers['X-CSRFToken'] = csrf;
    const resp = await fetch('/upload', {
      method: 'POST',
      credentials: 'same-origin',
      headers,
      body: fd
    });
    if (!resp.ok) {
      const err = new Error(`Upload failed (HTTP ${resp.status})`);
      err.status = resp.status;
      throw err;
    }
    const payload = await resp.json();
    if (!payload || !payload.filename) {
      throw new Error('Upload response missing filename');
    }
    return String(payload.filename);
  }

  function isRetryableError(err) {
    if (!err) return true;
    if (typeof navigator !== 'undefined' && navigator.onLine === false) return true;
    const status = Number(err.status || 0);
    if (!status) return true; // Network / fetch error
    return status >= 500 || status === 408 || status === 425 || status === 429;
  }

  async function executeSave(record) {
    const userRefs = [];
    for (const item of (record.userImages || [])) {
      if (item && item.serverRef) {
        userRefs.push(item.serverRef);
      } else if (item && item.blob) {
        const ref = await uploadStaticBlob(item.blob, item.filename || 'input.png');
        item.serverRef = ref;
        userRefs.push(ref);
      }
    }

    const outRefs = [];
    for (const item of (record.outputImages || [])) {
      if (item && item.serverRef) {
        outRefs.push(item.serverRef);
      } else if (item && item.blob) {
        const ref = await uploadStaticBlob(item.blob, item.filename || 'output.png');
        item.serverRef = ref;
        outRefs.push(ref);
      }
    }

    let assistantContent = String(record.assistant_content || '');
    if (record.appendImageMarkdown !== false && outRefs.length) {
      const mdLines = outRefs.map((ref, idx) => {
        const label = (record.outputImages && record.outputImages[idx] && record.outputImages[idx].filename) || `result_${idx + 1}.png`;
        return `![${label}](/files/${ref})`;
      });
      assistantContent = assistantContent.trim()
        ? `${mdLines.join('\n\n')}\n\n${assistantContent.trim()}`
        : mdLines.join('\n\n');
    }

    const headers = { 'Content-Type': 'application/json' };
    const csrf = getCsrfToken();
    if (csrf) headers['X-CSRFToken'] = csrf;
    const resp = await fetch(getSaveUrl(), {
      method: 'POST',
      credentials: 'same-origin',
      headers,
      body: JSON.stringify({
        client_request_id: record.client_request_id,
        model: record.model,
        thread_id: record.thread_id || null,
        parent_id: record.parent_id || null,
        project_id: record.project_id || null,
        temporary_chat: Boolean(record.temporary_chat),
        message: record.message || '',
        assistant_content: assistantContent,
        image_urls: userRefs,
        assistant_image_urls: outRefs,
        prompt_options: record.prompt_options || {}
      })
    });
    if (!resp.ok) {
      const err = new Error(`Local turn save failed (HTTP ${resp.status})`);
      err.status = resp.status;
      throw err;
    }
    return await resp.json();
  }

  function makeRequestId(prefix) {
    const p = String(prefix || 'limg').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 10) || 'limg';
    const rand = Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
    return `${p}_${rand}`.slice(0, 48);
  }

  async function saveOrQueueLocalTurn(turn) {
    ensureAutoFlushBound();
    const reqPrefix = turn && turn.model === 'anime-denoise'
      ? 'denoise'
      : (turn && turn.model === 'realesrgan' ? 'realesrgan' : 'waifu2x');
    const record = Object.assign({
      client_request_id: makeRequestId(reqPrefix),
      created_at: Date.now()
    }, turn || {});

    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      try {
        await putPending(record);
        return { queued: true, client_request_id: record.client_request_id };
      } catch (qErr) {
        return { queued: false, error: qErr };
      }
    }

    try {
      const saved = await executeSave(record);
      return { queued: false, saved };
    } catch (err) {
      if (isRetryableError(err)) {
        try {
          await putPending(record);
          return { queued: true, client_request_id: record.client_request_id, error: err };
        } catch (_) {}
      }
      return { queued: false, error: err };
    }
  }

  async function flushPendingQueue(options) {
    if (flushing) return { synced: 0, remaining: 0 };
    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      return { synced: 0, remaining: -1 };
    }
    flushing = true;
    let synced = 0;
    let remaining = 0;
    const syncedThreads = new Set();
    try {
      const items = await listPending();
      items.sort((a, b) => (a.created_at || 0) - (b.created_at || 0));
      for (const item of items) {
        try {
          const res = await executeSave(item);
          await deletePending(item.client_request_id);
          synced += 1;
          if (res && res.thread_id) syncedThreads.add(String(res.thread_id));
        } catch (err) {
          if (isRetryableError(err)) {
            remaining += 1;
          } else {
            // Permanent 4xx rejection: drop broken item to avoid infinite retries.
            try { await deletePending(item.client_request_id); } catch (_) {}
          }
        }
      }
      if (synced > 0) {
        try {
          if (typeof window.showToast === 'function') {
            window.showToast(`オフライン中のローカル処理結果 ${synced}件を同期しました`, 'success');
          }
          if (typeof window.loadThreads === 'function') {
            window.loadThreads();
          }
          if (typeof window.currentThreadId !== 'undefined' && window.currentThreadId && syncedThreads.has(String(window.currentThreadId)) && typeof window.loadThread === 'function') {
            window.loadThread(window.currentThreadId);
          }
        } catch (_) {}
      }
    } catch (_) {
      // IndexedDB unavailable (e.g. strict private browsing).
    } finally {
      flushing = false;
    }
    return { synced, remaining };
  }

  function ensureAutoFlushBound() {
    if (autoBound || typeof window === 'undefined') return;
    autoBound = true;
    window.addEventListener('online', () => {
      flushPendingQueue().catch(() => {});
    });
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible' && navigator.onLine !== false) {
        flushPendingQueue().catch(() => {});
      }
    });
    setTimeout(() => {
      if (navigator.onLine !== false) flushPendingQueue().catch(() => {});
    }, 2500);
  }

  ensureAutoFlushBound();

  const api = {
    DB_NAME,
    saveOrQueueLocalTurn,
    flushPendingQueue,
    listPending,
    makeRequestId
  };

  if (typeof root !== 'undefined') root.LocalImageSync = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
