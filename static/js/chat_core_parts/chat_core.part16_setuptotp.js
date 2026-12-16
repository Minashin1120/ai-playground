            window.setupTOTP = async () => {
                const r = await apiFetch("/api/2fa/totp/setup", {method:'POST'});
                const d = await r.json();
                get('totp-qr').src = d.qr_image;
                get('totp-secret-disp').innerText = d.secret;
                get('totp-setup-area').classList.remove('hidden');
            };

            window.enableTOTP = async () => {
                const c = get('totp-verify-code').value;
                if(!c) return;
                const r = await apiFetch("/api/2fa/totp/enable", {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({code:c})});
                if(r.ok) {
                    showToast("TOTPが有効になりました", "success");
                    get('totp-setup-area').classList.add('hidden');
                    get('totp-verify-code').value = '';
                    openSettingsModal(); // Refresh UI
                }
                else showToast("認証コードが正しくありません", "error", true);
            };

            window.registerWebAuthn = async () => {
                const btn = get('register-webauthn-btn');
                const nameInput = get('webauthn-name');
                const passkeyName = nameInput ? String(nameInput.value || '').trim() : '';
                try {
                    if (btn) btn.disabled = true;
                    const optsRes = await apiFetch('/api/2fa/webauthn/register/options', {method:'POST'});
                    const options = await optsRes.json();
                    if (!optsRes.ok) {
                        showToast(options.error || 'パスキー登録の準備に失敗しました', 'error', true);
                        return;
                    }
                    const webauthnJSON = await ensureWebAuthnJson();
                    const credential = await webauthnJSON.create({ publicKey: options });
                    const verifyRes = await apiFetch('/api/2fa/webauthn/register/verify', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(Object.assign({}, credential, { name: passkeyName }))
                    });
                    const d = await verifyRes.json().catch(() => ({}));
                    if (verifyRes.ok) {
                        if (nameInput) nameInput.value = '';
                        showToast('パスキーを登録しました', 'success');
                        openSettingsModal();
                    } else {
                        showToast(d.error || 'パスキー登録に失敗しました', 'error', true);
                    }
                } catch(e) {
                    showToast(`WebAuthn Error: ${e}`, 'error', true);
                } finally {
                    if (btn) btn.disabled = false;
                }
            };
            window.removeWebAuthnCredential = async (credId) => {
                if (!credId) return;
                if (!confirm('このパスキーを削除しますか？')) return;
                const res = await apiFetch('/api/2fa/webauthn/remove', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ id: credId })
                });
                const d = await res.json().catch(() => ({}));
                if (res.ok) {
                    showToast('パスキーを削除しました', 'success');
                    openSettingsModal();
                    return;
                }
                showToast(d.error || 'パスキー削除に失敗しました', 'error', true);
            };

            if (get('delete-account-btn')) {
                get('delete-account-btn').onclick = async () => {
                    if(!confirm("本当にアカウントを削除しますか？\nこの操作は取り消せません。")) return;
                    let res;
                    try {
                        res = await apiFetch(CHAT_CONFIG.urls.deleteAccount, {method:'POST'});
                    } catch (e) {
                        showToast('通信エラーが発生しました。時間をおいて再度お試しください。', 'error', true);
                        return;
                    }
                    if (res.ok) {
                        location.href = "/";
                        return;
                    }
                    let d = {};
                    try { d = await res.json(); } catch (e) {}
                    if (d && d.error === 'turnstile_required') {
                        showToast('アカウントを削除できませんでした。しばらく待ってから再度お試しください。', 'error', true);
                        return;
                    }
                    showToast(d.error || 'アカウントを削除できませんでした。時間をおいて再度お試しください。', 'error', true);
                };
            }
            get('prompt-input').onkeydown = (e) => {
                if (e.isComposing) return;

                const input = get('prompt-input');

                // Slash command keyboard navigation
                if (slashSuggestionsVisible) {
                    const box = get('slash-command-suggestions');
                    if (e.key === 'ArrowDown') {
                        e.preventDefault();
                        slashSelectedIndex = Math.min(slashSelectedIndex + 1, visibleSlashCommands(lastSlashFilter || '').length - 1);
                        showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(input.value), input.value));
                        return;
                    }
                    if (e.key === 'ArrowUp') {
                        e.preventDefault();
                        slashSelectedIndex = Math.max(slashSelectedIndex - 1, 0);
                        showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(input.value), input.value));
                        return;
                    }
                    if (e.key === 'Enter') {
                        e.preventDefault();
                        // Pick the currently highlighted (or first)
                        const filtered = visibleSlashCommands(slashCommandSuggestionFilter(extractSlashCommandToken(input.value), input.value));
                        if (filtered[slashSelectedIndex]) {
                            selectSlashCommand(filtered[slashSelectedIndex].id);
                        } else if (filtered.length > 0) {
                            selectSlashCommand(filtered[0].id);
                        }
                        return;
                    }
                    if (e.key === 'Escape') {
                        e.preventDefault();
                        hideSlashCommandSuggestions();
                        return;
                    }
                }

                // Skill suggestion keyboard navigation
                if (skillSuggestionsVisible) {
                    const val = input.value.trim();
                    if (e.key === 'ArrowDown') {
                        e.preventDefault();
                        skillSelectedIndex = skillSelectedIndex + 1;
                        showSkillSuggestions(val.substring(1));
                        return;
                    }
                    if (e.key === 'ArrowUp') {
                        e.preventDefault();
                        skillSelectedIndex = Math.max(skillSelectedIndex - 1, 0);
                        showSkillSuggestions(val.substring(1));
                        return;
                    }
                    if (e.key === 'Enter') {
                        e.preventDefault();
                        const filter = val.substring(1).toLowerCase();
                        const filtered = loadedSkills.filter(g =>
                            g.name.toLowerCase().includes(filter) || (g.description && g.description.toLowerCase().includes(filter))
                        );
                        if (filtered[skillSelectedIndex]) {
                            selectSkillSuggestion(filtered[skillSelectedIndex]);
                        } else if (filtered.length > 0) {
                            selectSkillSuggestion(filtered[0]);
                        }
                        return;
                    }
                    if (e.key === 'Escape') {
                        e.preventDefault();
                        hideSkillSuggestions();
                        return;
                    }
                }

                // Cancel pending slash command mode with Escape
                if (e.key === 'Escape' && pendingSlashCommand) {
                    e.preventDefault();
                    hidePendingSlashCommandIndicator();
                    // Optionally clear the input if user wants a fresh start
                    // input.value = '';
                    return;
                }

                // Collapse fullscreen prompt editor with Escape
                if (e.key === 'Escape' && isPromptExpanded) {
                    e.preventDefault();
                    setPromptExpanded(false, { focus: true });
                    return;
                }

                if (e.key === 'ArrowUp' && (input.selectionStart === 0 || e.ctrlKey)) {
                    if (promptHistory.length > 0) {
                        if (historyIndex === -1) {
                            tempPrompt = input.value;
                        }
                        if (historyIndex < promptHistory.length - 1) {
                            e.preventDefault();
                            historyIndex++;
                            input.value = promptHistory[historyIndex];
                            input.dispatchEvent(new Event('input'));
                        }
                    }
                } else if (e.key === 'ArrowDown' && (input.selectionEnd === input.value.length || e.ctrlKey)) {
                    if (historyIndex > -1) {
                        e.preventDefault();
                        historyIndex--;
                        if (historyIndex === -1) {
                            input.value = tempPrompt;
                        } else {
                            input.value = promptHistory[historyIndex];
                        }
                        input.dispatchEvent(new Event('input'));
                    }
                }

                if (enterToSend) {
                    if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault();
                        sendMessage();
                    }
                } else if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                    e.preventDefault();
                    sendMessage();
                }
            };
            let isPromptExpanded = false;
            let promptExpandCloseTimer = null;
            let promptExpandOpenRaf = 0;
            function prefersReducedPromptMotion() {
                try {
                    return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
                } catch (_) {
                    return false;
                }
            }
            function syncPromptExpandButton(expanded) {
                const expandBtn = get('prompt-expand-btn');
                if (!expandBtn) return;
                const label = expanded ? '入力欄を元に戻す' : '入力欄を拡大';
                expandBtn.setAttribute('aria-expanded', expanded ? 'true' : 'false');
                expandBtn.setAttribute('title', label);
                expandBtn.setAttribute('aria-label', label);
                const icon = expandBtn.querySelector('i');
                if (icon) {
                    icon.classList.toggle('fa-expand-alt', !expanded);
                    icon.classList.toggle('fa-compress-alt', expanded);
                }
            }
            function setPromptExpanded(expanded, { focus = false, immediate = false } = {}) {
                const next = Boolean(expanded);
                const body = document.body;
                const backdrop = get('prompt-expand-backdrop');
                const input = get('prompt-input');
                if (promptExpandCloseTimer !== null) {
                    clearTimeout(promptExpandCloseTimer);
                    promptExpandCloseTimer = null;
                }
                if (promptExpandOpenRaf) {
                    cancelAnimationFrame(promptExpandOpenRaf);
                    promptExpandOpenRaf = 0;
                }
                const reduce = Boolean(immediate || prefersReducedPromptMotion());

                if (next) {
                    isPromptExpanded = true;
                    syncPromptExpandButton(true);
                    if (backdrop) {
                        backdrop.classList.remove('hidden');
                        backdrop.setAttribute('aria-hidden', 'false');
                    }
                    if (body) {
                        body.classList.remove('prompt-expanded-closing');
                        const alreadyExpanded = body.classList.contains('prompt-expanded');
                        if (!alreadyExpanded) {
                            body.classList.remove('prompt-expanded-open');
                            body.classList.add('prompt-expanded');
                        }
                        if (reduce || alreadyExpanded) {
                            body.classList.add('prompt-expanded-open');
                        } else {
                            void body.offsetWidth;
                            promptExpandOpenRaf = requestAnimationFrame(() => {
                                promptExpandOpenRaf = 0;
                                if (isPromptExpanded && document.body) {
                                    document.body.classList.add('prompt-expanded-open');
                                }
                            });
                        }
                    }
                    if (input) {
                        input.style.height = '';
                        if (focus) {
                            try { input.focus(); } catch (_) {}
                        }
                    }
                    return;
                }

                const wasExpanded = isPromptExpanded || Boolean(body && body.classList.contains('prompt-expanded'));
                isPromptExpanded = false;
                syncPromptExpandButton(false);

                const finishClose = () => {
                    if (document.body) {
                        document.body.classList.remove('prompt-expanded', 'prompt-expanded-open', 'prompt-expanded-closing');
                    }
                    const currentBackdrop = get('prompt-expand-backdrop');
                    if (currentBackdrop) {
                        currentBackdrop.classList.add('hidden');
                        currentBackdrop.setAttribute('aria-hidden', 'true');
                    }
                    const currentInput = get('prompt-input');
                    if (currentInput) {
                        currentInput.style.height = 'auto';
                        currentInput.style.height = (currentInput.scrollHeight) + 'px';
                        if (focus) {
                            try { currentInput.focus(); } catch (_) {}
                        }
                    }
                };

                if (!wasExpanded || reduce) {
                    finishClose();
                    return;
                }

                if (body) {
                    body.classList.remove('prompt-expanded-open');
                    body.classList.add('prompt-expanded-closing');
                }
                promptExpandCloseTimer = setTimeout(() => {
                    promptExpandCloseTimer = null;
                    finishClose();
                }, 220);
            }
            window.setPromptExpanded = setPromptExpanded;
            const promptExpandBtn = get('prompt-expand-btn');
            if (promptExpandBtn) {
                promptExpandBtn.addEventListener('mousedown', (e) => {
                    e.preventDefault();
                });
                promptExpandBtn.addEventListener('click', () => {
                    setPromptExpanded(!isPromptExpanded, { focus: true });
                });
            }
            const promptExpandBackdrop = get('prompt-expand-backdrop');
            if (promptExpandBackdrop) {
                promptExpandBackdrop.addEventListener('click', () => {
                    if (isPromptExpanded) setPromptExpanded(false);
                });
            }

            if (get('prompt-input')) {
                get('prompt-input').addEventListener('input', function() {
                    if (!isPromptExpanded) {
                        this.style.height = 'auto';
                        this.style.height = (this.scrollHeight) + 'px';
                    }
                    schedulePromptTokenEstimate();
                    if (codingModeEnabled) {
                        syncCodingModeUi(true, { persist: false });
                    }

                    // Slash command / skill suggestion triggers
                    const val = this.value.trim();
                    if (pendingSlashCommand) {
                        if (skillSuggestionsVisible) hideSkillSuggestions();
                        if (slashSuggestionsVisible) hideSlashCommandSuggestions();
                        lastSlashFilter = null;
                    } else if (val.startsWith('@')) {
                        const filter = val.substring(1);
                        showSkillSuggestions(filter);
                        if (slashSuggestionsVisible) hideSlashCommandSuggestions();
                        lastSlashFilter = null;
                    } else if (val.startsWith('/')) {
                        const filter = slashCommandSuggestionFilter(extractSlashCommandToken(val), this.value);
                        // The command is only committed by pressing Enter or
                        // clicking a palette item, never while typing. Also,
                        // rebuild the list only when the command name being
                        // typed changes; typing the instruction text after the
                        // command must not re-render the palette each key.
                        if (!slashSuggestionsVisible || filter !== lastSlashFilter) {
                            lastSlashFilter = filter;
                            showSlashCommandSuggestions(filter);
                        }
                        if (skillSuggestionsVisible) hideSkillSuggestions();
                    } else {
                        if (skillSuggestionsVisible) hideSkillSuggestions();
                        if (slashSuggestionsVisible) hideSlashCommandSuggestions();
                        lastSlashFilter = null;
                    }
                });

                get('prompt-input').addEventListener('blur', () => {
                    // Delay to allow click on suggestion items
                    setTimeout(() => {
                        if (slashSuggestionsVisible) hideSlashCommandSuggestions();
                        if (skillSuggestionsVisible) hideSkillSuggestions();
                    }, 150);
                });
            }
            if (get('cancel-edit-btn')) get('cancel-edit-btn').onclick = cancelEdit;
            updatePromptPlaceholder();
            if (aiSettingsConversation.length > 0) {
                pendingSlashCommand = 'settings';
                showPendingSlashCommandIndicator('settings');
            }
            if (get('search-box')) {
                get('search-box').addEventListener('input', (event) => {
                    const el = get('search-box');
                    if (el && isUserInitiatedSearchInput(event)) {
                        markThreadSearchUserEdited(el);
                    } else if (el && !el.dataset.userEdited) {
                        discardAutofilledThreadSearch('cleared-autofill-search-box-input');
                        return;
                    }
                    if (isSettingsModalOpen()) {
                        snapshotSidebarHistory('ignore-search-input-settings-open');
                        return;
                    }
                    clearTimeout(searchTimeout);
                    searchTimeout = setTimeout(() => { loadThreads(false); }, 300);
                });
                hardenThreadSearchInputs();
            }
            if (get('mobile-new-chat-btn')) get('mobile-new-chat-btn').onclick = () => startNewChat();
            if (get('sts-mic-btn')) get('sts-mic-btn').onclick = () => { if (isStsModel()) get('mic-btn').click(); };
            if (get('sts-cancel-btn')) get('sts-cancel-btn').onclick = () => { if (isStsModel()) cancelRecording(); };
            if (get('voice-only-cancel-btn')) get('voice-only-cancel-btn').onclick = () => { if (isStsModel()) cancelRecording(); };
            if (get('sts-mute-btn')) get('sts-mute-btn').onclick = () => { if (isStsModel() && typeof rtVoiceSession !== 'undefined' && rtVoiceSession.isActive()) rtVoiceSession.toggleMicMute(); };
            if (get('sts-stop-btn')) get('sts-stop-btn').onclick = () => { if (isStsModel() && typeof rtVoiceSession !== 'undefined' && rtVoiceSession.isActive()) rtVoiceSession.stop(); };
            if (get('prompt-input')) {
                get('prompt-input').addEventListener('paste', async (e) => {
                    const items = (e.clipboardData || window.clipboardData).items;
                    const files = [];
                    for (let i = 0; i < items.length; i++) {
                        if (items[i].kind === 'file') {
                            const file = items[i].getAsFile();
                            if (file) files.push(file);
                        }
                    }
                    if (files.length > 0) {
                        e.preventDefault();
                        await handleFiles(files, { openModal: false });
                    }
                });
            }
            if (get('rich-paste-btn')) get('rich-paste-btn').onclick = () => openRichPasteModal();
            if (get('rich-paste-modal-close')) get('rich-paste-modal-close').onclick = () => closeRichPasteModal();
            if (get('rich-paste-close-btn')) get('rich-paste-close-btn').onclick = () => closeRichPasteModal();
            if (get('rich-paste-focus-btn')) get('rich-paste-focus-btn').onclick = () => focusRichPasteEditor();
            if (get('rich-paste-clear-btn')) get('rich-paste-clear-btn').onclick = () => clearRichPasteEditor(true);
            if (get('rich-paste-preview-btn')) get('rich-paste-preview-btn').onclick = () => openRichPastePreviewTab();
            if (get('rich-paste-send-btn')) get('rich-paste-send-btn').onclick = () => sendRichPasteToModel();
            if (get('rich-paste-send-server-btn')) get('rich-paste-send-server-btn').onclick = () => sendRichPasteToModel({ serverSide: true });
            if (get('rich-paste-import-btn')) get('rich-paste-import-btn').onclick = async () => {
                try {
                    const inserted = await readClipboardRichContent();
                    if (!inserted) {
                        showToast('クリップボードにリッチテキストが見つかりませんでした。Ctrl+V で貼り付けてください。', 'warning', true);
                    }
                } catch (e) {
                    const msg = (e && e.message) ? e.message : 'クリップボードの取り込みに失敗しました';
                    showToast(msg, 'error', true);
                }
            };
            if (get('rich-paste-prompt')) {
                const promptEl = get('rich-paste-prompt');
                promptEl.addEventListener('input', () => {
                    if (!richPastePromptPreferenceSyncing) {
                        queueRichPastePromptPreferenceSave();
                    }
                });
            }
            if (get('rich-paste-use-default')) {
                const checkbox = get('rich-paste-use-default');
                checkbox.addEventListener('change', () => {
                    if (!richPastePromptPreferenceSyncing) {
                        queueRichPastePromptPreferenceSave();
                    }
                });
            }
            if (get('rich-paste-capture')) {
                const capture = get('rich-paste-capture');
                capture.addEventListener('paste', async (e) => {
                    const clipboard = e.clipboardData || window.clipboardData;
                    if (!clipboard) return;
                    e.preventDefault();
                    try {
                        const inserted = await ingestRichPasteClipboardData(clipboard);
                        if (!inserted) {
                            showToast('クリップボードに貼り付け可能な内容がありませんでした', 'warning', true);
                        }
                        updateRichPasteStatus();
                    } catch (err) {
                        showToast('貼り付けの取り込みに失敗しました', 'error', true);
                    }
                });
                capture.addEventListener('input', () => {
                    capture.value = '';
                });
            }
            get('chat-container').addEventListener('click', (e) => {
                const img = e.target.closest('img.chat-image');
                const viewerSrc = img ? (img.dataset.viewerSrc || img.currentSrc || img.src) : '';
                if (img && viewerSrc) {
                    e.preventDefault();
                    openImageViewer(viewerSrc, '.chat-image', img);
                }
            });
            const viewerContentEl = document.querySelector('.viewer-content');
            if (viewerContentEl) {
                viewerContentEl.addEventListener('touchstart', onViewerTouchStart, { passive: false });
                viewerContentEl.addEventListener('touchmove', onViewerTouchMove, { passive: false });
                viewerContentEl.addEventListener('touchend', onViewerTouchEnd);
                viewerContentEl.addEventListener('touchcancel', onViewerTouchEnd);
            }
            get('image-viewer').addEventListener('click', (e) => {
                if (suppressViewerCloseClick) { suppressViewerCloseClick = false; return; }
                // Close if clicking the background area, but not the image or UI controls
                if (e.target.id === 'image-viewer' || e.target.classList.contains('viewer-content')) {
                    closeImageViewer();
                }
            });
            get('file-viewer').addEventListener('click', (e) => {
                if (e.target.id === 'file-viewer') closeFileViewer();
            });
            document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeImageViewer(); });

            // Microphone / STT or STS
            let mediaRecorder;
            let audioChunks = [];
            let stsCancelPending = false;
            let stsSilenceInterval = null;
            let stsAudioCtx = null;
            let stsAnalyser = null;
            let stsSource = null;
            let stsLastSoundTs = 0;
            let stsHasSound = false;
            let stsPlaybackAudio = null;
            let micVizAudioCtx = null;
            let micVizAnalyser = null;
            let micVizSource = null;
            let micVizAnimationFrame = null;
            let micVizData = null;
            let micVizBars = null;
            let micIndicatorHideTimer = null;
            function ensureMicWaveformBars() {
                const wave = get('mic-waveform');
                if (!wave) return [];
                if (Array.isArray(micVizBars) && micVizBars.length) return micVizBars;
                wave.innerHTML = '';
                const bars = [];
                for (let i = 0; i < 24; i++) {
                    const bar = document.createElement('span');
                    bar.className = 'block rounded-full';
                    bar.style.background = 'rgba(252, 165, 165, 0.92)';
                    bar.style.width = '2px';
                    bar.style.transition = 'height 75ms linear, opacity 75ms linear';
                    bar.style.height = '2px';
                    bar.style.opacity = '0.4';
                    bars.push(bar);
                    wave.appendChild(bar);
                }
                micVizBars = bars;
                return bars;
            }
            function setMicRecordingIndicator(text, mode = 'hidden') {
                const box = get('mic-recording-indicator');
                const label = get('mic-recording-text');
                if (!box) return;
                if (micIndicatorHideTimer) {
                    clearTimeout(micIndicatorHideTimer);
                    micIndicatorHideTimer = null;
                }
                if (mode === 'hidden') {
                    box.classList.add('hidden');
                    return;
                }
                if (label && text) label.innerText = text;
                box.classList.remove('hidden');
                if (mode === 'recording') box.style.color = 'rgb(252 165 165)';
                else if (mode === 'processing') box.style.color = 'rgb(253 224 71)';
                else box.style.color = 'rgb(209 213 219)';
            }
            function resetMicWaveformBars() {
                const bars = ensureMicWaveformBars();
                bars.forEach((bar) => {
                    bar.style.height = '2px';
                    bar.style.opacity = '0.35';
                });
            }
            function stopMicWaveform() {
                if (micVizAnimationFrame) {
                    cancelAnimationFrame(micVizAnimationFrame);
                    micVizAnimationFrame = null;
                }
                if (micVizSource) { try { micVizSource.disconnect(); } catch (e) {} micVizSource = null; }
                if (micVizAudioCtx) { try { micVizAudioCtx.close(); } catch (e) {} micVizAudioCtx = null; }
                micVizAnalyser = null;
                micVizData = null;
                resetMicWaveformBars();
            }
            function startMicWaveform(stream) {
                stopMicWaveform();
                const bars = ensureMicWaveformBars();
                if (!bars.length) return;
                const AC = window.AudioContext || window.webkitAudioContext;
                if (!AC) return;
                try {
                    micVizAudioCtx = new AC();
                    micVizAnalyser = micVizAudioCtx.createAnalyser();
                    micVizAnalyser.fftSize = 256;
                    micVizAnalyser.smoothingTimeConstant = 0;
                    micVizSource = micVizAudioCtx.createMediaStreamSource(stream);
                    micVizSource.connect(micVizAnalyser);
                    micVizData = new Uint8Array(micVizAnalyser.frequencyBinCount);
                } catch (e) {
                    stopMicWaveform();
                    return;
                }
                const render = () => {
                    if (!micVizAnalyser || !micVizData) return;
                    micVizAnalyser.getByteFrequencyData(micVizData);
                    const step = Math.max(1, Math.floor(micVizData.length / bars.length));
                    for (let i = 0; i < bars.length; i++) {
                        const raw = micVizData[Math.min(micVizData.length - 1, i * step)] || 0;
                        const level = raw / 255;
                        const px = Math.max(2, Math.round(2 + (level * 10)));
                        bars[i].style.height = `${px}px`;
                        bars[i].style.opacity = `${0.35 + level * 0.65}`;
                    }
                    micVizAnimationFrame = requestAnimationFrame(render);
                };
                render();
            }
