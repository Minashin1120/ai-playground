            window.openBotAdminModal = openBotAdminModal;
            // Bot検出ログ（記録の確認・削除）はアカウント管理と別の画面。本体は part17 の BotAdminLog。
            const openBotLogModal = async () => {
                if (!isAdminUser || !get('bot-log-modal') || !window.BotAdminLog) return;
                const settingsEl = get('settings-modal');
                if (settingsEl && (settingsEl.classList.contains('modal-open') || settingsEl.classList.contains('modal-prep'))) {
                    hideModal('settings-modal');
                }
                showModal('bot-log-modal');
                if (location.pathname !== '/admin-bot-logs') {
                    history.pushState({ modal: 'admin-bot-logs' }, '', '/admin-bot-logs');
                }
                window.BotAdminLog.bind();
                await window.BotAdminLog.openList();
            };
            window.openBotLogModal = openBotLogModal;
            window.closeBotLogModal = (skipHistory = false) => {
                if (get('bot-log-modal')) hideModal('bot-log-modal');
                if (!skipHistory && location.pathname === '/admin-bot-logs') {
                    history.back();
                }
            };
            if (get('bot-log-open')) {
                get('bot-log-open').onclick = () => { openBotLogModal(); };
            }
            if (get('bot-log-close')) {
                get('bot-log-close').onclick = () => window.closeBotLogModal();
            }
            window.closeBotAdminModal = (skipHistory = false) => {
                const modal = get('bot-admin-modal') || botAdminModal;
                if (modal) hideModal('bot-admin-modal');
                if (!skipHistory && location.pathname === '/admin-bots') {
                    history.back();
                }
            };
            if (get('bot-admin-open')) {
                get('bot-admin-open').onclick = () => { openBotAdminModal(); };
            }
            if (get('bot-admin-close')) {
                get('bot-admin-close').onclick = () => closeBotAdminModal();
            }
            if (get('bot-admin-search-btn')) {
                get('bot-admin-search-btn').onclick = async () => {
                    await loadBotUsers(get('bot-admin-search') ? get('bot-admin-search').value.trim() : '');
                };
            }
            if (get('bot-admin-refresh-btn')) {
                get('bot-admin-refresh-btn').onclick = async () => { await loadBotUsers(''); };
            }
            if (get('bot-admin-search')) {
                get('bot-admin-search').addEventListener('keydown', async (e) => {
                    if (e.key === 'Enter') await loadBotUsers(get('bot-admin-search').value.trim());
                });
            }
            if (get('bot-admin-list')) {
                get('bot-admin-list').onclick = async (e) => {
                    const btn = e.target.closest('button');
                    if (!btn) return;
                    const username = btn.getAttribute('data-user');
                    if (!username) return;

                    let res;
                    if (btn.classList.contains('bot-toggle-detect')) {
                        const enabled = btn.getAttribute('data-enabled') !== '1';
                        res = await apiFetch('/api/bot/update', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username, action:'toggle_detection', enabled})});
                    } else if (btn.classList.contains('bot-toggle-ban')) {
                        const banned = btn.getAttribute('data-banned') === '1';
                        if (banned) {
                            res = await apiFetch('/api/bot/update', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username, action:'unban'})});
                        } else {
                            if (!confirm(`ユーザー ${username} をBANしますか？`)) return;
                            res = await apiFetch('/api/bot/update', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username, action:'ban', reason:'Admin ban'})});
                        }
                    } else if (btn.classList.contains('bot-toggle-unban-linked')) {
                        if (!confirm(`ユーザー ${username} の連鎖BANを解除しますか？`)) return;
                        res = await apiFetch('/api/bot/update', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username, action:'unban_linked'})});
                    } else if (btn.classList.contains('bot-delete-account')) {
                        if (!confirm(`ユーザー ${username} のアカウントを完全削除しますか？\n関連データも即時削除され、この操作は取り消せません。`)) return;
                        res = await apiFetch('/api/bot/update', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({username, action:'delete_account'})});
                    }

                    if (res) {
                        if (res.status === 404) {
                            showToast(`ユーザー ${username} は既に見つかりません（削除された可能性があります）`, 'error', true);
                        } else if (!res.ok) {
                            let d = {};
                            try { d = await res.json(); } catch (e) {}
                            showToast(d.error === 'admin_account' ? '管理者アカウントは削除できません' : (d.error || 'エラーが発生しました'), 'error', true);
                        } else if (btn.classList.contains('bot-delete-account')) {
                            showToast(`ユーザー ${username} を削除しました`, 'success');
                            if (username === currentUsername) {
                                location.href = '/';
                                return;
                            }
                        }
                        await loadBotUsers(get('bot-admin-search') ? get('bot-admin-search').value.trim() : '');
                    }
                };
            }
            const MODAL_CONFIG = {
                '/settings': { id: 'settings-modal', open: () => window.openSettingsModal() },
                '/upload': { id: 'upload-modal', open: () => openUploadModal() },
                '/library': { id: 'lib-modal', open: () => { setLibAttachMode(false); showModal('lib-modal'); loadLibraryFiles(); } },
                '/history': { id: 'history-modal', open: () => window.showHistoryModal() },
                '/branch': { id: 'branch-modal', open: () => window.showBranchModal() },
                '/batch': { id: 'batch-modal', open: () => window.showBatchModal() },
                '/paste': { id: 'rich-paste-modal', open: () => openRichPasteModal() },
                '/camera': { id: 'camera-capture-modal', open: () => openCameraCaptureModal() },
                '/edit-image': { id: 'marker-modal', open: () => { /* Marker modal usually needs context */ } },
                '/chat-settings': { id: 'thread-modal', open: () => window.openThreadModal() },
                '/model': { id: 'model-modal', open: () => openModelModal() },
                '/token-details': { id: 'token-detail-modal', open: () => {
                    if (history.state && history.state.promptEstimate) restorePromptTokenDetail();
                    else if (history.state && history.state.messageId !== undefined) openTokenDetail(history.state.messageId);
                    else showTokenDetailModal();
                } },
                '/encryption-status': { id: 'encryption-status-modal', open: () => showEncryptionStatusModal() },
                '/python-execution': { id: 'python-exec-modal', open: () => showPythonExecDetailModal() },
                '/skill': { id: 'skill-modal', open: () => { editingSkillUuid = null; get('skill-modal-title').textContent = 'Create New Skill'; showModal('skill-modal'); } },
                '/project': { id: 'project-modal', open: () => { if (typeof window.openProjectModal === 'function') window.openProjectModal(null); } },
                '/compression': { id: 'compression-modal', open: () => window.openCompressionModal() },
                '/math-steps': { id: 'math-steps-config-modal', open: () => window.openMathStepsModal() },
                '/prompt-cache': { id: 'prompt-cache-modal', open: () => window.openPromptCacheModal() },
                '/admin-bots': { id: 'bot-admin-modal', open: () => openBotAdminModal() },
                '/admin-bot-logs': { id: 'bot-log-modal', open: () => openBotLogModal() }
            };
            // Legacy URL alias for bookmarks and old links.
            MODAL_CONFIG['/gem'] = MODAL_CONFIG['/skill'];

            const closeModalById = (id, skipHistory = false) => {
                switch (id) {
                    case 'settings-modal': closeSettingsModal(skipHistory); break;
                    case 'upload-modal': closeUploadModal(skipHistory); break;
                    case 'image-split-modal': closeImageSplit(); break;
                    case 'image-split-compression-modal': hideModal(id); break;
                    case 'camera-capture-modal': closeCameraCaptureModal(skipHistory ? {skipHistory: true} : {}); break;
                    case 'history-modal': if (window.closeHistoryModal) window.closeHistoryModal(skipHistory); break;
                    case 'lib-modal': if (window.closeLibModal) window.closeLibModal(skipHistory); break;
                    case 'branch-modal': if (window.closeBranchModal) window.closeBranchModal(skipHistory); break;
                    case 'batch-modal': if (window.closeBatchModal) window.closeBatchModal(skipHistory); break;
                    case 'rich-paste-modal': if (window.closeRichPasteModal) window.closeRichPasteModal(skipHistory); break;
                    case 'marker-modal': if (window.closeMarkerModal) window.closeMarkerModal(skipHistory); break;
                    case 'thread-modal': if (window.closeThreadModal) window.closeThreadModal(skipHistory); break;
                    case 'model-modal': if (window.closeModelModal) window.closeModelModal(skipHistory); break;
                    case 'token-detail-modal': closeTokenDetail(skipHistory); break;
                    case 'encryption-status-modal': closeEncryptionModal(skipHistory); break;
                    case 'python-exec-modal': closePythonExecDetail(skipHistory); break;
                    case 'skill-modal': if (window.closeSkillModal) window.closeSkillModal(skipHistory); break;
                    case 'project-modal': if (window.closeProjectModal) window.closeProjectModal(skipHistory); else hideModal(id); break;
                    case 'move-thread-project-modal': if (window.closeMoveThreadProjectModal) window.closeMoveThreadProjectModal(); else hideModal(id); break;
                    case 'compression-modal': if (window.closeCompressionModal) window.closeCompressionModal(skipHistory); break;
                    case 'math-steps-config-modal': if (window.closeMathStepsModal) window.closeMathStepsModal(skipHistory); else hideModal(id); break;
                    case 'prompt-cache-modal': if (window.closePromptCacheModal) window.closePromptCacheModal(skipHistory); else hideModal(id); break;
                    case 'bot-admin-modal': if (window.closeBotAdminModal) window.closeBotAdminModal(skipHistory); break;
                    case 'bot-log-modal': if (window.closeBotLogModal) window.closeBotLogModal(skipHistory); break;
                    case 'mcp-decision-modal':
                        if (typeof submitMcpDecision === 'function') submitMcpDecision('deny'); else hideModal(id);
                        break;
                    case 'api-key-required-modal': {
                        const cancelBtn = get('api-key-modal-cancel-btn');
                        if (cancelBtn && typeof cancelBtn.onclick === 'function') cancelBtn.click(); else hideModal(id);
                        break;
                    }
                    case 'lyria-studio-modal': if (window.closeLyriaStudio) window.closeLyriaStudio(); break;
                    case 'voice-studio-modal': if (window.AudioSettingsPopover) window.AudioSettingsPopover.close(); break;
                    case 'version-update-modal':
                        const latest = localStorage.getItem("app_version") || "";
                        if (latest) localStorage.setItem("version_notified", latest);
                        hideModal(id);
                        break;
                    default: hideModal(id); break;
                }
            };

            window.addEventListener('popstate', (e) => {
                // A settings child has its own history entry, even though the URL stays /settings.
                const pickerTarget = e.state?.settingsModelPicker;
                if (location.pathname === '/settings' && settingsModelPickerTargets.includes(pickerTarget)) {
                    const restorePicker = () => openSettingsModelPicker(pickerTarget, true);
                    if (get('settings-modal')?.classList.contains('modal-open')) restorePicker();
                    else window.openSettingsModal().then(() => {
                        if (location.pathname === '/settings' && history.state?.settingsModelPicker === pickerTarget) restorePicker();
                    });
                    return;
                }
                if (settingsModelPickerTarget) window.closeModelModal(true);
                let modalClosed = false;
                Object.values(MODAL_CONFIG).forEach(cfg => {
                    const el = get(cfg.id);
                    if (el && el.classList.contains('modal-open')) {
                        if (location.pathname !== Object.keys(MODAL_CONFIG).find(k => MODAL_CONFIG[k].id === cfg.id)) {
                            closeModalById(cfg.id, true);
                            modalClosed = true;
                        }
                    }
                });

                // Restore a chat thread or project view when back/forward lands on /c/<id> or /p/<uuid>
                const threadMatch = location.pathname.match(/^\/c\/(.+)$/);
                const projectMatch = location.pathname.match(/^\/p\/(.+)$/);
                if (threadMatch) {
                    const tid = decodeURIComponent(threadMatch[1]);
                    if (String(currentThreadId) !== String(tid)) {
                        loadMessages(tid, { skipHistory: true });
                    }
                } else if (projectMatch) {
                    const pid = decodeURIComponent(projectMatch[1]);
                    if (typeof window.openProjectView === 'function') {
                        window.openProjectView(pid, { skipHistory: true });
                    }
                } else if (location.pathname === '/') {
                    if (typeof window.closeProjectView === 'function') {
                        window.closeProjectView({ skipHistory: true });
                    }
                    // Returned to the home/new-chat view
                    if (currentThreadId) {
                        startNewChat({ skipHistory: true });
                    }
                }

                // If we navigated TO a modal path, open it
                const config = MODAL_CONFIG[location.pathname];
                if (config) {
                    const el = get(config.id);
                    if (el && !el.classList.contains('modal-open')) {
                        config.open();
                    }
                }
            });

            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape' && settingsModelPickerTarget) {
                    e.preventDefault();
                    window.closeModelModal();
                }
            });

            const initialPath = location.pathname;
            if (MODAL_CONFIG[initialPath]) {
                history.replaceState({}, '', '/');
                setTimeout(() => MODAL_CONFIG[initialPath].open(), 500); // Small delay to ensure everything is initialized
            }
            if (get('easy-login-generate')) {
                get('easy-login-generate').onclick = async () => {
                    const minsEl = get('easy-login-mins');
                    const mins = minsEl ? parseInt(minsEl.value || '5', 10) : 5;
                    if (!confirm(`簡易ログインを${mins}分間有効にしますか？`)) return;
                    const res = await apiFetch("/api/easy_login", {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({minutes: mins})});
                    const data = await res.json();
                    if (data && data.temp_password) {
                        get('easy-login-code').textContent = data.temp_password;
                        get('easy-login-exp').textContent = data.expires_at || '';
                        get('easy-login-result').classList.remove('hidden');
                    } else {
                        showToast("簡易ログインの発行に失敗しました", "error", true);
                    }
                };
            }
            if (get('easy-login-cancel')) {
                get('easy-login-cancel').onclick = async () => {
                    if (!confirm("現在の一時パスワード発行をキャンセルしますか？")) return;
                    const res = await apiFetch("/api/easy_login", {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({cancel: true})});
                    const data = await res.json();
                    if (data && data.cancelled) {
                        const box = get('easy-login-result');
                        if (box) box.classList.add('hidden');
                        showToast("簡易ログインをキャンセルしました", "success");
                    } else {
                        showToast("キャンセルに失敗しました", "error", true);
                    }
                };
            }
            // Images (or any files for administrators, unlimited size with chunked upload) attached to a feedback or a reply (server/feedback_images.py).
            const FB_IMAGE_MAX_COUNT = 4;
            const FB_IMAGE_MAX_BYTES = 5 * 1024 * 1024;
            const FB_CHUNK_SIZE_BYTES = 10 * 1024 * 1024;
            function createFbImagePicker(addButton, input, box, allowAnyFile = false) {
                let entries = [];
                const render = () => {
                    if (!box) return;
                    box.innerHTML = '';
                    entries.forEach((entry, index) => {
                        const cell = document.createElement('div');
                        const isImage = /^image\/(png|jpeg|webp|gif)$/.test(entry.file.type || '');
                        if (isImage) {
                            cell.className = 'relative w-16 h-16 rounded border border-gray-600 overflow-hidden';
                            const img = document.createElement('img');
                            img.src = entry.url;
                            img.alt = entry.file.name;
                            img.className = 'w-full h-full object-cover';
                            cell.appendChild(img);
                        } else {
                            cell.className = 'relative w-24 h-16 rounded border border-gray-600 bg-gray-900 flex flex-col items-center justify-center px-1.5 text-center overflow-hidden';
                            const icon = document.createElement('i');
                            icon.className = 'fas fa-file text-gray-300 text-base mb-1';
                            const label = document.createElement('span');
                            label.className = 'text-[9px] text-gray-300 leading-tight truncate w-full';
                            label.textContent = entry.file.name || 'file';
                            label.title = entry.file.name || 'file';
                            cell.appendChild(icon);
                            cell.appendChild(label);
                        }
                        const remove = document.createElement('button');
                        remove.type = 'button';
                        remove.className = 'absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5';
                        remove.textContent = '×';
                        remove.onclick = () => {
                            if (entry.url) URL.revokeObjectURL(entry.url);
                            entries.splice(index, 1);
                            render();
                        };
                        cell.appendChild(remove);
                        box.appendChild(cell);
                    });
                };
                const addFiles = (files) => {
                    for (const file of Array.from(files || [])) {
                        if (!allowAnyFile && !/^image\/(png|jpeg|webp|gif)$/.test(file.type)) { showToast("PNG・JPEG・WebP・GIF の画像を選択してください", "error", true); continue; }
                        if (!allowAnyFile && file.size > FB_IMAGE_MAX_BYTES) { showToast("画像は1枚5MBまでです", "error", true); continue; }
                        if (entries.length >= FB_IMAGE_MAX_COUNT) { showToast(allowAnyFile ? "添付できるファイルは4件までです" : "添付できる画像は4枚までです", "error", true); break; }
                        entries.push({file, url: /^image\/(png|jpeg|webp|gif)$/.test(file.type || '') ? URL.createObjectURL(file) : ''});
                    }
                    render();
                };
                if (addButton && input) {
                    addButton.onclick = () => input.click();
                    input.onchange = (event) => {
                        addFiles(event.target.files);
                        event.target.value = '';
                    };
                }
                return {
                    addFiles,
                    files: () => entries.map(entry => entry.file),
                    clear: () => {
                        entries.forEach(entry => { if (entry.url) URL.revokeObjectURL(entry.url); });
                        entries = [];
                        render();
                    },
                };
            }
            // Mirrors `#prompt-input` paste handling so images pasted into feedback/reply boxes become attachments.
            function bindFeedbackImagePaste(textarea, picker) {
                if (!textarea || !picker) return;
                textarea.addEventListener('paste', (e) => {
                    const clipboard = e.clipboardData || window.clipboardData;
                    const items = clipboard && clipboard.items;
                    if (!items) return;
                    const files = [];
                    for (let i = 0; i < items.length; i++) {
                        if (items[i].kind === 'file') {
                            const file = items[i].getAsFile();
                            if (file) files.push(file);
                        }
                    }
                    if (files.length > 0) {
                        e.preventDefault();
                        picker.addFiles(files);
                    }
                });
            }
            // Sends a single large admin attachment via CDN-safe chunks (server/feedback_images.py).
            async function uploadFbFileChunked(feedbackId, file, replyId, onProgress) {
                const initBody = {filename: file.name || 'file', size: file.size};
                if (replyId != null) initBody.reply_id = replyId;
                const initRes = await apiFetch(`/api/feedback/${encodeURIComponent(feedbackId)}/images/chunk/init`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(initBody),
                });
                if (!initRes.ok) return false;
                const initData = await initRes.json().catch(() => null);
                if (!initData || !initData.upload_id) return false;
                const chunkSize = Number(initData.chunk_size) || FB_CHUNK_SIZE_BYTES;
                const totalChunks = Number(initData.total_chunks) || 0;
                for (let idx = 0; idx < totalChunks; idx++) {
                    const start = idx * chunkSize;
                    const end = Math.min(file.size, start + chunkSize);
                    const form = new FormData();
                    form.append('upload_id', initData.upload_id);
                    form.append('index', String(idx));
                    if (replyId != null) form.append('reply_id', String(replyId));
                    form.append('chunk', file.slice(start, end), file.name || 'chunk');
                    const chunkRes = await apiFetch(`/api/feedback/${encodeURIComponent(feedbackId)}/images/chunk`, {
                        method: 'POST',
                        body: form,
                    });
                    if (!chunkRes.ok) return false;
                    if (typeof onProgress === 'function') onProgress((idx + 1) / Math.max(totalChunks, 1));
                }
                const completeBody = {upload_id: initData.upload_id};
                if (replyId != null) completeBody.reply_id = replyId;
                const completeRes = await apiFetch(`/api/feedback/${encodeURIComponent(feedbackId)}/images/chunk/complete`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(completeBody),
                });
                return completeRes.ok;
            }
            // Sends [files] to [url] after the feedback or reply was accepted; false when they were not saved.
            async function uploadFbImages(url, files, opts = {}) {
                try {
                    const allowChunk = !!(opts.allowChunk && opts.feedbackId);
                    const smallFiles = allowChunk ? files.filter(f => f.size <= FB_CHUNK_SIZE_BYTES) : files;
                    const largeFiles = allowChunk ? files.filter(f => f.size > FB_CHUNK_SIZE_BYTES) : [];
                    if (smallFiles.length) {
                        const form = new FormData();
                        smallFiles.forEach(file => form.append('images', file, file.name));
                        if (!(await apiFetch(url, {method:'POST', body: form})).ok) return false;
                    }
                    for (let i = 0; i < largeFiles.length; i++) {
                        const ok = await uploadFbFileChunked(opts.feedbackId, largeFiles[i], opts.replyId ?? null, (frac) => {
                            if (opts.progress) {
                                const overall = 68 + Math.round(((i + frac) / largeFiles.length) * 22);
                                opts.progress.set(overall, `ファイルを分割送信しています（${i + 1}/${largeFiles.length}・${Math.round(frac * 100)}%）`);
                            }
                        });
                        if (!ok) return false;
                    }
                    return true;
                } catch (e) { return false; }
            }
            const fbImagePicker = createFbImagePicker(get('fb-images-add'), get('fb-images-input'), get('fb-images-list'), !!isAdminUser);
            bindFeedbackImagePaste(get('fb-message'), fbImagePicker);
            // Opens the settings feedback tab at [id] (the sender's row, or the administrator row) after the toast tap.
            function openFeedbackById(id) {
                const target = String(id || '');
                if (!target) return;
                const selector = `[data-feedback-id="${target.replace(/["\\]/g, '\\$&')}"]`;
                const findRow = () => document.querySelector(selector);
                const reveal = () => {
                    const row = findRow();
                    if (!row) return false;
                    if (row.hidden) {
                        if (get('fb-search')) get('fb-search').value = '';
                        if (get('fb-admin-search')) get('fb-admin-search').value = '';
                        if (get('fb-admin-status-filter')) get('fb-admin-status-filter').value = 'all';
                        filterUserFeedback();
                        filterAdminFeedback();
                    }
                    if (typeof jumpToSetting === 'function') {
                        jumpToSetting('feedback', row);
                    } else {
                        row.scrollIntoView({behavior: 'smooth', block: 'center'});
                        row.classList.add('settings-jump-highlight');
                        setTimeout(() => row.classList.remove('settings-jump-highlight'), 2000);
                    }
                    return true;
                };
                if (reveal()) return;
                const modal = get('settings-modal');
                const isOpen = modal && (modal.classList.contains('modal-open') || modal.classList.contains('modal-prep'));
                if (!isOpen && typeof window.openSettingsModal === 'function') window.openSettingsModal();
                let tries = 0;
                const timer = setInterval(() => {
                    tries++;
                    if (reveal() || tries >= 40) clearInterval(timer);
                }, 150);
            }
            get('fb-submit').onclick = async () => {
                const title = get('fb-title').value.trim();
                const message = get('fb-message').value.trim();
                if(!message) { showToast("フィードバック内容を入力してください", "error", true); return; }
                const logFeedback = (state) => {
                    try { if (window.ActivityLog) window.ActivityLog.log('change', {tab: 'feedback', state}); } catch (_) {}
                };
                // Attach recorded logs only when selected for this feedback.
                const payload = {title, message, client: 'web', version: (window.CHAT_CONFIG && window.CHAT_CONFIG.appVersion) || ''};
                const attachLogs = get('fb-attach-logs');
                const clientLogs = attachLogs && attachLogs.checked && window.ActivityLog ? window.ActivityLog.feedbackPayload() : null;
                if (clientLogs) payload.client_logs = clientLogs;
                // The server copies everything it has on the open chat, decrypted, next to the logs (server/feedback_chat_copy.py).
                const attachChat = get('fb-attach-chat');
                const chatCopy = !!(attachChat && attachChat.checked);
                if (chatCopy && !currentThreadId) { showToast("コピーを送信するチャットが開かれていません", "error", true); return; }
                if (chatCopy) payload.chat_copy = window.ActivityLog ? window.ActivityLog.chatCopyPayload(currentThreadId) : {client: 'web', thread_id: String(currentThreadId)};
                const progress = typeof window.showTopProgress === 'function' ? window.showTopProgress('送信内容を準備しています') : null;
                progress?.set(8, '送信内容を準備しています');
                logFeedback('start');
                try {
                    progress?.set(22, 'フィードバックを送信しています');
                    progress?.ramp(58, 'フィードバックを送信しています');
                    const res = await apiFetch("/api/feedback", {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
                    // The feedback's number comes back with the answer; the images follow it.
                    const sent = res.ok ? await res.clone().json().catch(() => ({})) : {};
                    progress?.set(res.ok ? 62 : 92, res.ok ? 'フィードバックを受け付けました' : '送信結果を確認しています');
                    const files = fbImagePicker.files();
                    const images = {count: files.length, saved: true};
                    if (res.ok && images.count) {
                        progress?.set(68, `ファイルを送信しています（${images.count}件）`);
                        if (!isAdminUser) progress?.ramp(90, `画像を送信しています（${images.count}枚）`);
                        images.saved = await uploadFbImages(`/api/feedback/${sent.public_id}/images`, files, {
                            allowChunk: !!isAdminUser,
                            feedbackId: sent.public_id,
                            progress,
                        });
                    }
                    progress?.set(92, '送信結果を確認しています');
                    const sentWithId = res.ok && sent.public_id ? sent : null;
                    const reported = window.ActivityLog
                        ? await window.ActivityLog.reportFeedback(res, clientLogs, chatCopy, images, sentWithId ? () => openFeedbackById(sentWithId.public_id) : null)
                        : res.ok;
                    if (!reported) { logFeedback('error'); progress?.fail('送信に失敗しました'); return; }
                    logFeedback('done');
                    progress?.done('送信しました');
                    get('fb-title').value = '';
                    get('fb-message').value = '';
                    fbImagePicker.clear();
                    if (attachChat) attachChat.checked = false;
                    if (attachLogs) attachLogs.checked = true;
                    loadFeedback();
                } catch (e) {
                    logFeedback('error');
                    progress?.fail('送信に失敗しました');
                    showToast("フィードバックの送信に失敗しました", "error", true);
                }
            };

            // The sender (or an administrator) deletes a feedback; the server removes its directory too.
            async function deleteFeedback(id) {
                if (!confirm("このフィードバックを削除しますか？\n一緒に送信した操作ログとチャットのコピーも削除されます。")) return;
                const res = await apiFetch(`/api/feedback/${id}`, {method:'DELETE'});
                if (!res.ok) { showToast("フィードバックを削除できませんでした", "error", true); return; }
                showToast("フィードバックを削除しました", "success");
                loadFeedback();
            }

            // Reply history of a feedback and the reply box under it (the sender on their own feedback, administrators on any).
            // Each 返信 adds to the history. The activity log goes with a reply only when its box is ticked
            // (it needs ログの収集を強化 to be on); images follow the reply like those of a feedback.
            const FB_REPLY_LOGS_LABEL = '保存期間内の操作ログを一緒に送信する';
            let fbReplyPickers = [];
            function feedbackRepliesHtml(item, isAdmin) {
                const replies = item.replies || [];
                if (!replies.length) return '';
                return `<div class="fb-replies mt-2 space-y-2 border-l-2 border-gray-700 pl-2">${replies.map(r => {
                    const who = r.role === 'admin' ? (isAdmin && r.author ? `管理者 (${r.author})` : '管理者') : (isAdmin ? '送信者' : 'あなた');
                    const files = isAdmin ? [r.log_file && `操作ログ: ${r.log_file}`, r.chat_file && `チャットのコピー: ${r.chat_file}`, r.image_dir && `添付画像（${r.image_count}枚）: ${r.image_dir}`] : [r.image_count && `添付画像: ${r.image_count}枚`];
                    return `<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(who)} / ${escapeHtml(r.created_at || '')}</div><div class="text-sm whitespace-pre-wrap ${r.role === 'admin' ? 'text-green-300' : 'text-gray-200'}">${escapeHtml(r.message)}</div>${files.filter(Boolean).map(t => `<div class="${isAdmin ? 'text-amber-300' : 'text-gray-400'}">${escapeHtml(t)}</div>`).join('')}</div>`;
                }).join('')}</div>`;
            }
            function feedbackReplyFormHtml(allowAnyFile = false) {
                const acceptAttr = allowAnyFile ? '' : ' accept="image/png,image/jpeg,image/webp,image/gif"';
                const btnIcon = allowAnyFile ? 'fa-paperclip' : 'fa-image';
                const btnLabel = allowAnyFile ? 'ファイルを添付' : '画像を添付';
                const noteText = allowAnyFile ? '任意のファイル、4件まで、サイズ制限なし（大容量は分割アップロード）' : 'PNG・JPEG・WebP・GIF、4枚まで、1枚5MBまで';
                return `<div class="fb-reply-form mt-2 space-y-2">
                    <textarea class="fb-reply-message w-full bg-gray-900 border border-gray-700 rounded px-2 py-1 text-xs text-white" rows="2" placeholder="返信内容"></textarea>
                    <div>
                        <input type="file" class="fb-reply-images-input hidden"${acceptAttr} multiple>
                        <button type="button" class="fb-reply-images-add bg-gray-700 hover:bg-gray-600 text-white rounded px-3 py-1 text-xs"><i class="fas ${btnIcon} mr-1"></i>${btnLabel}</button>
                        <span class="text-[10px] text-gray-500 ml-2">${noteText}</span>
                        <div class="fb-reply-images-list flex flex-wrap gap-2 mt-2"></div>
                    </div>
                    <label class="flex items-start gap-2 cursor-pointer">
                        <input type="checkbox" class="fb-reply-logs accent-amber-500 mt-0.5 shrink-0">
                        <span>
                            <span class="block text-xs font-bold text-white">${FB_REPLY_LOGS_LABEL}</span>
                            <span class="fb-reply-logs-note block text-[10px] text-gray-500 mt-1"></span>
                        </span>
                    </label>
                    <label class="flex items-start gap-2 cursor-pointer">
                        <input type="checkbox" class="fb-reply-chat accent-amber-500 mt-0.5 shrink-0">
                        <span class="text-xs text-white">現在開いているチャットのコピーを送信する<span class="block text-[10px] text-gray-500">開いているチャットのメッセージ、回答、思考過程、添付ファイル、チャットの設定と、そのチャットに関するエラーログなどの記録を復号して、不具合の調査用に送信します。送信したコピーは、チャットを削除しても残ります。</span></span>
                    </label>
                    <button type="button" class="fb-reply-send bg-blue-600 hover:bg-blue-500 text-white px-3 py-1 rounded text-xs">返信</button>
                </div>`;
            }
            function bindFeedbackReply(item, el, allowAnyFile = false) {
                const form = el.querySelector('.fb-reply-form');
                if (!form) return;
                const logs = form.querySelector('.fb-reply-logs');
                const note = form.querySelector('.fb-reply-logs-note');
                const on = !!(window.ActivityLog && window.ActivityLog.canAttach());
                logs.disabled = !on;
                note.textContent = on
                    ? 'チェックしたときだけ、「ログの収集を強化」で記録した保存期間内のログを返信と一緒に送信します。'
                    : '「ログの収集を強化」がオフのため、ログは送信できません。';
                const picker = createFbImagePicker(form.querySelector('.fb-reply-images-add'), form.querySelector('.fb-reply-images-input'), form.querySelector('.fb-reply-images-list'), allowAnyFile);
                bindFeedbackImagePaste(form.querySelector('.fb-reply-message'), picker);
                fbReplyPickers.push(picker);
                const send = form.querySelector('.fb-reply-send');
                send.onclick = async () => {
                    const message = form.querySelector('.fb-reply-message').value.trim();
                    if (!message) { showToast("返信内容を入力してください", "error", true); return; }
                    const payload = {message, client: 'web', version: (window.CHAT_CONFIG && window.CHAT_CONFIG.appVersion) || ''};
                    const clientLogs = logs.checked && window.ActivityLog ? window.ActivityLog.feedbackPayload() : null;
                    if (clientLogs) payload.client_logs = clientLogs;
                    const chatCopy = form.querySelector('.fb-reply-chat').checked;
                    if (chatCopy && !currentThreadId) { showToast("コピーを送信するチャットが開かれていません", "error", true); return; }
                    if (chatCopy) payload.chat_copy = window.ActivityLog ? window.ActivityLog.chatCopyPayload(currentThreadId) : {client: 'web', thread_id: String(currentThreadId)};
                    const files = picker.files();
                    send.disabled = true;
                    try {
                        const res = await apiFetch(`/api/feedback/${item.public_id}/replies`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
                        const data = await res.json().catch(() => ({}));
                        if (!res.ok) { showToast(data.error || "返信を送信できませんでした", "error", true); return; }
                        const imagesSaved = !files.length || await uploadFbImages(`/api/feedback/${item.public_id}/replies/${data.reply_id}/images`, files, {
                            allowChunk: !!allowAnyFile,
                            feedbackId: item.public_id,
                            replyId: data.reply_id,
                        });
                        const failed = [];
                        if (clientLogs && data.logs_saved === false) failed.push('ログ');
                        if (!imagesSaved) failed.push('画像');
                        if (chatCopy && data.chat_copy_saved !== true) failed.push('チャットのコピー');
                        if (failed.length) {
                            showToast(`返信を送信しました（${failed.join('と')}は保存できませんでした）`, "error", true);
                        } else {
                            const sent = ['返信'];
                            if (chatCopy) sent.push('チャットのコピー');
                            if (clientLogs) sent.push(`保存期間内のログ（${typeof data.logs_count === 'number' ? data.logs_count : clientLogs.entries.length}件）`);
                            if (files.length) sent.push(`画像（${files.length}枚）`);
                            showToast(sent.join(sent.length > 2 ? '、' : 'と') + 'を送信しました', "success");
                        }
                        loadFeedback();
                    } finally {
                        send.disabled = false;
                    }
                };
            }

            let fbLoadedItems = [];
            let fbLoadedIsAdmin = false;
            const FB_SUMMARY_PROMPT_WITH_IMAGES = '添付したフィードバック一覧と関連画像の内容を確認し、全体の概要、主な要望・不具合の傾向、優先度や対応状況が分かるように要約してください。';
            const FB_SUMMARY_PROMPT_TEXT_ONLY = '添付したフィードバック一覧の内容を確認し、全体の概要、主な要望・不具合の傾向、優先度や対応状況が分かるように要約してください。';

            function feedbackSearchHaystack(item, isAdmin) {
                const parts = [
                    item.public_id || '',
                    item.title || '',
                    item.message || '',
                    item.status || '',
                    item.status === 'resolved_unreleased' ? 'resolved（non-released）' : '',
                    item.created_at || '',
                ];
                if (isAdmin) {
                    if (item.agent_name) parts.push(`agent:${item.agent_name}`);
                    if (item.handled_by) parts.push(item.handled_by);
                    if (item.user_id !== undefined && item.user_id !== null) parts.push(`user:${item.user_id}`);
                }
                (item.replies || []).forEach(r => {
                    parts.push(r.message || '');
                    if (isAdmin && r.author) parts.push(r.author);
                });
                return parts.join('\n').toLowerCase();
            }

            function feedbackMatchesQuery(item, query, isAdmin) {
                const tokens = String(query || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
                if (!tokens.length) return true;
                const haystack = feedbackSearchHaystack(item, isAdmin);
                return tokens.every(tok => haystack.includes(tok));
            }

            function feedbackMatchesStatus(item, status) {
                const st = item.status || 'new';
                return status === 'all' || (status === 'unresolved'
                    ? ['new', 'in_review', 'replied'].includes(st)
                    : st === status);
            }

            function filterUserFeedback() {
                const list = get('fb-list');
                const empty = get('fb-empty');
                const btn = get('fb-summarize-btn');
                if (!list) return;
                const query = get('fb-search') ? get('fb-search').value : '';
                const loaded = (typeof fbLoadedItems !== 'undefined' && Array.isArray(fbLoadedItems)) ? fbLoadedItems : [];
                const byId = new Map(loaded.map(i => [String(i.public_id || i.id || ''), i]));
                let visible = 0;
                list.querySelectorAll('[data-feedback-id]').forEach(row => {
                    const item = byId.get(row.dataset.feedbackId || '');
                    const matches = !item || feedbackMatchesQuery(item, query, false);
                    row.hidden = !matches;
                    if (matches) visible++;
                });
                const isAdmin = typeof fbLoadedIsAdmin !== 'undefined' && fbLoadedIsAdmin;
                if (empty) empty.classList.toggle('hidden', isAdmin || visible !== 0);
                if (btn) btn.disabled = visible === 0;
            }

            function filterAdminFeedback() {
                const adminList = get('fb-admin-list');
                const empty = get('fb-admin-empty');
                const btn = get('fb-admin-summarize-btn');
                if (!adminList) return;
                const status = get('fb-admin-status-filter') ? get('fb-admin-status-filter').value : 'all';
                const query = get('fb-admin-search') ? get('fb-admin-search').value : '';
                const loaded = (typeof fbLoadedItems !== 'undefined' && Array.isArray(fbLoadedItems)) ? fbLoadedItems : [];
                const byId = new Map(loaded.map(i => [String(i.public_id || i.id || ''), i]));
                let visible = 0;
                adminList.querySelectorAll('[data-feedback-status]').forEach(row => {
                    const item = byId.get(row.dataset.feedbackId || '');
                    const statusOk = item
                        ? feedbackMatchesStatus(item, status)
                        : (status === 'all' || (status === 'unresolved'
                            ? ['new', 'in_review', 'replied'].includes(row.dataset.feedbackStatus)
                            : row.dataset.feedbackStatus === status));
                    const queryOk = !item || feedbackMatchesQuery(item, query, true);
                    const matches = statusOk && queryOk;
                    row.hidden = !matches;
                    if (matches) visible++;
                });
                if (empty) empty.classList.toggle('hidden', visible !== 0);
                if (btn) btn.disabled = visible === 0;
            }

            function buildFeedbackSummaryMarkdown(items, isAdmin) {
                const lines = [`# フィードバック一覧（${items.length}件）`, ''];
                items.forEach((item, idx) => {
                    const fid = String(item.public_id || item.id || '');
                    const statusText = item.status === 'resolved_unreleased' ? 'resolved（non-released）' : (item.status || 'new');
                    lines.push(`## ${idx + 1}. ${item.title || 'No Title'}`);
                    lines.push(`- ID: ${fid}`);
                    lines.push(`- ステータス: ${statusText}`);
                    if (item.created_at) lines.push(`- 作成日時: ${item.created_at}`);
                    const fbImgs = Array.isArray(item.images) ? item.images : [];
                    if (fbImgs.length) {
                        lines.push(`- 添付画像: ${fbImgs.map(name => `feedback_${fid}_${name}`).join(', ')}`);
                    }
                    lines.push('', '### 本文', String(item.message || ''), '');
                    const replies = Array.isArray(item.replies) ? item.replies : [];
                    if (replies.length) {
                        lines.push('### 返信', '');
                        replies.forEach((r, rIdx) => {
                            const who = r.role === 'admin'
                                ? (isAdmin && r.author ? `管理者 (${r.author})` : '管理者')
                                : (isAdmin ? '送信者' : 'あなた');
                            lines.push(`#### 返信 ${rIdx + 1}（${who}${r.created_at ? ` / ${r.created_at}` : ''}）`);
                            const rImgs = Array.isArray(r.images) ? r.images : [];
                            if (rImgs.length) {
                                lines.push(`- 添付画像: ${rImgs.map(name => `feedback_${fid}_reply_${r.id}_${name}`).join(', ')}`);
                            }
                            lines.push('', String(r.message || ''), '');
                        });
                    }
                });
                return lines.join('\n');
            }

            function feedbackImageMimeFromName(name) {
                const ext = String(name || '').split('.').pop().toLowerCase();
                if (ext === 'png') return 'image/png';
                if (ext === 'jpg' || ext === 'jpeg') return 'image/jpeg';
                if (ext === 'webp') return 'image/webp';
                if (ext === 'gif') return 'image/gif';
                return 'application/octet-stream';
            }

            async function prepareFeedbackSummaryInChat(isAdmin, buttonEl) {
                const status = isAdmin && get('fb-admin-status-filter') ? get('fb-admin-status-filter').value : 'all';
                const query = isAdmin
                    ? (get('fb-admin-search') ? get('fb-admin-search').value : '')
                    : (get('fb-search') ? get('fb-search').value : '');
                const loaded = (typeof fbLoadedItems !== 'undefined' && Array.isArray(fbLoadedItems)) ? fbLoadedItems : [];
                const items = loaded.filter(item =>
                    (!isAdmin || feedbackMatchesStatus(item, status)) && feedbackMatchesQuery(item, query, isAdmin)
                );
                if (!items.length) {
                    showToast('要約対象のフィードバックがありません', 'error', true);
                    return;
                }
                const origHtml = buttonEl ? buttonEl.innerHTML : '';
                if (buttonEl) {
                    buttonEl.disabled = true;
                    buttonEl.innerHTML = '<i class="fas fa-spinner fa-spin mr-1"></i>準備中...';
                }
                try {
                    const now = new Date();
                    const pad = n => String(n).padStart(2, '0');
                    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
                    const mdText = buildFeedbackSummaryMarkdown(items, isAdmin);
                    const docFile = new File([mdText], `feedback_summary_${stamp}.md`, { type: 'text/markdown;charset=utf-8', lastModified: Date.now() });

                    const imageSpecs = [];
                    items.forEach(item => {
                        const fid = String(item.public_id || item.id || '');
                        if (!fid) return;
                        (Array.isArray(item.images) ? item.images : []).forEach(name => {
                            imageSpecs.push({
                                url: `/api/feedback/${encodeURIComponent(fid)}/images/${encodeURIComponent(name)}`,
                                filename: `feedback_${fid}_${name}`,
                            });
                        });
                        (Array.isArray(item.replies) ? item.replies : []).forEach(r => {
                            if (!r || !r.id) return;
                            (Array.isArray(r.images) ? r.images : []).forEach(name => {
                                imageSpecs.push({
                                    url: `/api/feedback/${encodeURIComponent(fid)}/replies/${encodeURIComponent(r.id)}/images/${encodeURIComponent(name)}`,
                                    filename: `feedback_${fid}_reply_${r.id}_${name}`,
                                });
                            });
                        });
                    });

                    const imageFiles = [];
                    let failedImages = 0;
                    for (const spec of imageSpecs) {
                        try {
                            const res = await apiFetch(spec.url);
                            if (!res.ok) { failedImages++; continue; }
                            const mimeHeader = res.headers ? res.headers.get('content-type') : null;
                            const mime = (mimeHeader && mimeHeader.startsWith('image/')) ? mimeHeader : feedbackImageMimeFromName(spec.filename);
                            const buffer = await res.arrayBuffer();
                            imageFiles.push(new File([buffer], spec.filename, { type: mime, lastModified: Date.now() }));
                        } catch (e) {
                            failedImages++;
                        }
                    }

                    const promptText = imageFiles.length ? FB_SUMMARY_PROMPT_WITH_IMAGES : FB_SUMMARY_PROMPT_TEXT_ONLY;
                    const promptInput = get('prompt-input');
                    if (promptInput) {
                        const existing = promptInput.value || '';
                        promptInput.value = existing.trim() ? `${existing.trimEnd()}\n\n${promptText}` : promptText;
                        promptInput.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                    if (typeof closeSettingsModal === 'function') closeSettingsModal();
                    const filesToAttach = [docFile, ...imageFiles];
                    await handleFiles(filesToAttach, { openModal: false });
                    if (promptInput) {
                        try { promptInput.focus(); } catch (_) {}
                    }
                    const summaryLabel = imageFiles.length
                        ? `フィードバック（${items.length}件・画像${imageFiles.length}枚）`
                        : `フィードバック（${items.length}件）`;
                    if (failedImages > 0) {
                        showToast(`${summaryLabel}をチャットに添付しました（画像${failedImages}枚の取得に失敗）。内容を確認して送信してください。`, 'info');
                    } else {
                        showToast(`${summaryLabel}をチャットに添付しました。内容を確認して送信してください。`, 'success');
                    }
                } catch (e) {
                    console.error('[FeedbackSummary] failed:', e);
                    showToast('フィードバックの要約準備に失敗しました', 'error', true);
                } finally {
                    if (buttonEl) {
                        buttonEl.innerHTML = origHtml;
                        buttonEl.disabled = false;
                    }
                    filterUserFeedback();
                    filterAdminFeedback();
                }
            }

            if (get('fb-search')) get('fb-search').oninput = filterUserFeedback;
            if (get('fb-summarize-btn')) get('fb-summarize-btn').onclick = () => prepareFeedbackSummaryInChat(false, get('fb-summarize-btn'));
            if (get('fb-admin-status-filter')) get('fb-admin-status-filter').onchange = filterAdminFeedback;
            if (get('fb-admin-search')) get('fb-admin-search').oninput = filterAdminFeedback;
            if (get('fb-admin-summarize-btn')) get('fb-admin-summarize-btn').onclick = () => prepareFeedbackSummaryInChat(true, get('fb-admin-summarize-btn'));

            let fbLoadSeq = 0;
            let fbHasLoaded = false;

            function buildFeedbackSkeletonHtml(isAdmin, count = 3) {
                const presets = [
                    { meta: 52, title: 68, body1: 96, body2: 74 },
                    { meta: 46, title: 60, body1: 92, body2: 64 },
                    { meta: 58, title: 74, body1: 98, body2: 80 },
                ];
                return Array.from({ length: count }, (_, idx) => {
                    const p = presets[idx % presets.length];
                    const footer = isAdmin
                        ? `<div class="fb-skeleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:3rem"></div></div>`
                        : `<div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:28%"></div>`;
                    return `<div class="fb-skeleton-item" aria-hidden="true"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${p.meta}%"></div><div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${p.title}%"></div><div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${p.body1}%"></div><div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${p.body2}%"></div>${footer}</div>`;
                }).join('');
            }

            function renderFeedbackLoadingSkeleton() {
                const list = get('fb-list');
                const empty = get('fb-empty');
                const btn = get('fb-summarize-btn');
                const adminPanel = get('fb-admin-panel');
                const adminList = get('fb-admin-list');
                const adminEmpty = get('fb-admin-empty');
                const adminBtn = get('fb-admin-summarize-btn');
                const assumeAdmin = fbLoadedIsAdmin || !!(adminPanel && !adminPanel.classList.contains('hidden'));
                if (assumeAdmin) {
                    if (adminEmpty) adminEmpty.classList.add('hidden');
                    if (adminBtn) adminBtn.disabled = true;
                    if (adminList) {
                        adminList.setAttribute('aria-busy', 'true');
                        adminList.innerHTML = buildFeedbackSkeletonHtml(true);
                    }
                    if (empty) empty.classList.add('hidden');
                } else {
                    if (empty) empty.classList.add('hidden');
                    if (btn) btn.disabled = true;
                    if (list) {
                        list.setAttribute('aria-busy', 'true');
                        list.innerHTML = buildFeedbackSkeletonHtml(false);
                    }
                }
            }

            function renderFeedbackLoadError(container) {
                if (!container) return;
                container.innerHTML = '';
                const box = document.createElement('div');
                box.className = 'p-2 rounded border border-gray-700 bg-gray-800/50 flex items-center justify-between gap-2 text-xs text-gray-300';
                const msg = document.createElement('span');
                msg.textContent = 'フィードバック一覧の読み込みに失敗しました。';
                const retry = document.createElement('button');
                retry.type = 'button';
                retry.className = 'bg-gray-700 hover:bg-gray-600 text-white px-2 py-1 rounded text-xs shrink-0';
                retry.textContent = '再読み込み';
                retry.onclick = () => loadFeedback();
                box.appendChild(msg);
                box.appendChild(retry);
                container.appendChild(box);
            }

            function feedbackIdButtonHtml(publicId) {
                if (!publicId) return '';
                const escaped = escapeHtml(publicId);
                return `<button type="button" class="fb-id-copy font-mono underline decoration-dotted underline-offset-2 hover:text-gray-200 cursor-pointer bg-transparent border-0 p-0 text-inherit" data-feedback-copy-id="${escaped}" title="タップしてIDをコピー" aria-label="IDをコピー: ${escaped}">${escaped}</button>`;
            }

            function bindFeedbackIdCopy(el, publicId) {
                if (!el || !publicId) return;
                const idBtn = el.querySelector('.fb-id-copy');
                if (!idBtn) return;
                const copyText = `ID: ${publicId}`;
                idBtn.onclick = () => {
                    copyToClipboard(
                        copyText,
                        () => showToast(`コピーしました: ${copyText}`, 'success'),
                        () => showToast('IDのコピーに失敗しました', 'error', true),
                    );
                };
            }

            async function loadFeedback() {
                const seq = ++fbLoadSeq;
                const list = get('fb-list');
                const adminPanel = get('fb-admin-panel');
                const adminList = get('fb-admin-list');
                const shouldShowSkeleton = !fbHasLoaded || (
                    (!list || !list.querySelector('[data-feedback-id]')) &&
                    (!adminList || !adminList.querySelector('[data-feedback-id]'))
                );
                if (shouldShowSkeleton) {
                    renderFeedbackLoadingSkeleton();
                } else {
                    if (list) list.setAttribute('aria-busy', 'true');
                    if (adminList) adminList.setAttribute('aria-busy', 'true');
                }

                let data;
                try {
                    const res = await apiFetch("/api/feedback?all=1");
                    if (!res.ok) throw new Error(`HTTP ${res.status}`);
                    data = await res.json();
                } catch (err) {
                    if (seq !== fbLoadSeq) return;
                    console.error('[feedback] load failed', err && err.message ? err.message : err);
                    if (list) list.setAttribute('aria-busy', 'false');
                    if (adminList) adminList.setAttribute('aria-busy', 'false');
                    if (shouldShowSkeleton) {
                        const assumeAdmin = fbLoadedIsAdmin || !!(adminPanel && !adminPanel.classList.contains('hidden'));
                        renderFeedbackLoadError(assumeAdmin ? adminList : list);
                    }
                    return;
                }
                if (seq !== fbLoadSeq) return;

                fbReplyPickers.forEach(picker => picker.clear());
                fbReplyPickers = [];
                fbLoadedItems = Array.isArray(data.items) ? data.items : [];
                fbLoadedIsAdmin = !!data.is_admin;
                fbHasLoaded = true;
                const mineControls = get('fb-mine-controls');
                if (mineControls) mineControls.classList.toggle('hidden', fbLoadedIsAdmin);
                if (list) {
                    list.setAttribute('aria-busy', 'false');
                    list.innerHTML = '';
                    (data.items || []).filter(i => !data.is_admin || i.user_id === undefined || i.user_id === null || true).forEach(item => {
                        if (data.is_admin) return;
                        const el = document.createElement('div');
                        el.className = 'p-2 rounded border border-gray-700 bg-gray-800/50';
                        if (item.public_id) el.dataset.feedbackId = String(item.public_id);
                        else if (item.id !== undefined && item.id !== null) el.dataset.feedbackId = String(item.id);
                        el.innerHTML = `<div class="text-[11px] text-gray-400">ID: ${feedbackIdButtonHtml(item.public_id)} / ${item.created_at}</div><div class="font-bold text-sm">${escapeHtml(item.title||'No Title')}</div><div class="text-sm whitespace-pre-wrap">${escapeHtml(item.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(item.status === "resolved_unreleased" ? "resolved（non-released）" : item.status)}</div>${item.image_count ? `<div class="text-[11px] text-gray-400 mt-1">添付画像: ${item.image_count}枚</div>` : ''}${feedbackRepliesHtml(item, false)}${feedbackReplyFormHtml(!!fbLoadedIsAdmin)}<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-white px-2 py-1 rounded text-[10px]">削除</button></div>`;
                        bindFeedbackIdCopy(el, item.public_id);
                        const delBtn = el.querySelector('.fb-delete');
                        if (delBtn) delBtn.onclick = () => deleteFeedback(item.public_id);
                        bindFeedbackReply(item, el, !!fbLoadedIsAdmin);
                        list.appendChild(el);
                    });
                }
                filterUserFeedback();

                if (adminPanel && adminList) {
                    adminList.setAttribute('aria-busy', 'false');
                    if (data.is_admin) {
                        adminPanel.classList.remove('hidden');
                        adminList.innerHTML = '';
                        (data.items || []).forEach(item => {
                            const el = document.createElement('div');
                            el.className = 'p-2 rounded border border-gray-700 bg-gray-800/50 space-y-2';
                            el.dataset.feedbackStatus = item.status || 'new';
                            if (item.public_id) el.dataset.feedbackId = String(item.public_id);
                            else if (item.id !== undefined && item.id !== null) el.dataset.feedbackId = String(item.id);
                            el.innerHTML = `
                                <div class="text-[11px] text-gray-400">ID: ${feedbackIdButtonHtml(item.public_id)} / ${item.agent_name ? `agent:${escapeHtml(item.agent_name)}` : `user:${item.user_id}`} / ${item.created_at}${item.handled_by ? ` / 対応: ${escapeHtml(item.handled_by)}` : ''}</div>
                                <div class="font-bold text-sm">${escapeHtml(item.title||'No Title')}</div>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(item.message)}</div>
                                ${[item.log_file && `操作ログ: ${item.log_file}`, item.chat_file && `チャットのコピー: ${item.chat_file}`, item.image_dir && `添付画像（${item.image_count}枚）: ${item.image_dir}`].filter(Boolean).map(t => `<div class="text-[11px] text-amber-300">${escapeHtml(t)}</div>`).join('')}
                                <div class="flex items-center gap-2">
                                    <select class="fb-status bg-gray-900 border border-gray-700 rounded px-2 py-1 text-xs text-white">
                                        <option value="new">new</option>
                                        <option value="in_review">in_review</option>
                                        <option value="replied">replied</option>
                                        <option value="rejected">rejected</option>
                                        <option value="resolved">resolved</option>
                                        <option value="resolved_unreleased">resolved（non-released）</option>
                                    </select>
                                    <button class="fb-save bg-blue-600 hover:bg-blue-500 text-white px-3 py-1 rounded text-xs">状態を保存</button>
                                    <button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-white px-3 py-1 rounded text-xs">削除</button>
                                </div>
                                ${feedbackRepliesHtml(item, true)}
                                ${feedbackReplyFormHtml(true)}
                            `;
                            const statusEl = el.querySelector('.fb-status');
                            if (statusEl) statusEl.value = item.status || 'new';
                            const saveBtn = el.querySelector('.fb-save');
                            if (saveBtn) saveBtn.onclick = async () => {
                                const status = statusEl ? statusEl.value : 'new';
                                await apiFetch(`/api/feedback/${item.public_id}/update`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({status})});
                                loadFeedback();
                            };
                            const delBtn = el.querySelector('.fb-delete');
                            if (delBtn) delBtn.onclick = () => deleteFeedback(item.public_id);
                            bindFeedbackIdCopy(el, item.public_id);
                            bindFeedbackReply(item, el, true);
                            adminList.appendChild(el);
                        });
                        filterAdminFeedback();
                    } else {
                        adminPanel.classList.add('hidden');
                    }
                }
            }

