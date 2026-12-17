                    }
                }

                function handleStreamMessage(msg) {
                    if (msg && msg.snapshot) {
                        // Snapshot lets the recording reconstruct; live playback continues with deltas.
                        const st = msg.status;
                        if (st === 'error') {
                            setStatus('エラー', 'error');
                            stopElapsedTimer();
                            return;
                        }
                        if (st === 'closed' || st === 'stopped') {
                            setStatus('終了', 'closed');
                            stopElapsedTimer();
                            return;
                        }
                        setStatus(st === 'paused' ? '一時停止中' : '接続中...', st === 'paused' ? 'paused' : 'connecting');
                        return;
                    }
                    if (msg && msg.audio) {
                        setStatus('再生中...', 'streaming');
                        startElapsedTimer();
                        playChunk(msg.audio);
                        return;
                    }
                    if (msg && msg.error) {
                        setStatus('エラー: ' + msg.error, 'error');
                        stopElapsedTimer();
                        return;
                    }
                    if (msg && msg.final) {
                        setStatus('終了', 'closed');
                        stopElapsedTimer();
                        updateTransportButtons();
                        return;
                    }
                }

                function playChunk(b64) {
                    if (!b64) return;
                    if (!audioCtx) {
                        const AC = window.AudioContext || window.webkitAudioContext;
                        if (!AC) return;
                        audioCtx = new AC({ sampleRate: SAMPLE_RATE });
                        playbackStarted = false;
                        playbackNextTime = 0;
                    }
                    let bytes;
                    try {
                        const binary = atob(b64);
                        bytes = new Uint8Array(binary.length);
                        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                    } catch (e) { return; }
                    const pcm = new Int16Array(bytes.buffer);
                    const frames = Math.floor(pcm.length / CHANNELS);
                    if (frames < 1) return;
                    const buffer = audioCtx.createBuffer(CHANNELS, frames, SAMPLE_RATE);
                    for (let ch = 0; ch < CHANNELS; ch++) {
                        const chData = buffer.getChannelData(ch);
                        for (let i = 0; i < frames; i++) {
                            chData[i] = pcm[i * CHANNELS + ch] / 32768.0;
                        }
                    }
                    if (audioCtx.state === 'suspended') audioCtx.resume();
                    const source = audioCtx.createBufferSource();
                    source.buffer = buffer;
                    source.connect(audioCtx.destination);
                    if (!playbackStarted) {
                        playbackNextTime = audioCtx.currentTime + 0.08;
                        playbackStarted = true;
                    }
                    const startTime = Math.max(audioCtx.currentTime, playbackNextTime);
                    source.start(startTime);
                    playbackNextTime = startTime + buffer.duration;
                }

                async function apiCommand(type, payload) {
                    const res = await fetch('/api/gemini/music/command', noSpinner({
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(Object.assign({ session_id: sessionId, type }, payload || {}))
                    }));
                    const data = await res.json().catch(() => ({}));
                    if (!res.ok) throw new Error(data.error || 'コマンド送信に失敗しました');
                    return data;
                }

                async function startSession() {
                    if (busy) return;
                    const prompts = collectPrompts();
                    if (!prompts.length) {
                        showToast('プロンプトを入力してください', 'warning', true);
                        return;
                    }
                    busy = true;
                    updateTransportButtons();
                    setStatus('接続中...', 'connecting');
                    try {
                        const res = await fetch('/api/gemini/music/start', noSpinner({
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ weighted_prompts: prompts, config: collectConfig() })
                        }));
                        const data = await res.json().catch(() => ({}));
                        if (!res.ok) throw new Error(data.error || 'セッション開始に失敗しました');
                        sessionId = data.session_id;
                        lastConfig = collectConfig();
                        setStatus('接続中...', 'connecting');
                        openStream();
                    } catch (err) {
                        setStatus('エラー: ' + err.message, 'error');
                        showToast('Lyria RealTime: ' + err.message, 'error', true);
                    } finally {
                        busy = false;
                        updateTransportButtons();
                    }
                }

                async function control(action) {
                    if (!sessionId) return;
                    busy = true;
                    updateTransportButtons();
                    try {
                        await apiCommand('control', { action });
                        if (action === 'PLAY') setStatus('再生中...', 'streaming');
                        else if (action === 'PAUSE') setStatus('一時停止中', 'paused');
                        else if (action === 'STOP') setStatus('停止中', 'stopped');
                        else if (action === 'RESET_CONTEXT') setStatus('コンテキストをリセット...', 'connecting');
                    } catch (err) {
                        showToast('Lyria RealTime: ' + err.message, 'error', true);
                        setStatus('エラー: ' + err.message, 'error');
                    } finally {
                        busy = false;
                        updateTransportButtons();
                    }
                }

                async function applyPrompts() {
                    if (!sessionId) return;
                    const prompts = collectPrompts();
                    if (!prompts.length) {
                        showToast('プロンプトを入力してください', 'warning', true);
                        return;
                    }
                    busy = true;
                    try {
                        await apiCommand('prompts', { weighted_prompts: prompts });
                        setStatus('プロンプトを適用しました', state === 'paused' ? 'paused' : 'streaming');
                        showToast('プロンプトを適用しました', 'success');
                    } catch (err) {
                        showToast('Lyria RealTime: ' + err.message, 'error', true);
                    } finally {
                        busy = false;
                        updateTransportButtons();
                    }
                }

                async function applyConfig() {
                    if (!sessionId) return;
                    const cfg = collectConfig();
                    const prev = lastConfig || {};
                    // BPM and scale need a context reset to take effect; other
                    // parameters can morph smoothly without one.
                    const bpmChanged = (cfg.bpm !== undefined && cfg.bpm !== prev.bpm);
                    const scaleChanged = (cfg.scale !== undefined && cfg.scale !== prev.scale);
                    const resetContext = bpmChanged || scaleChanged;
                    busy = true;
                    try {
                        await apiCommand('config', { config: cfg, reset_context: resetContext });
                        lastConfig = cfg;
                        setStatus(resetContext ? '設定を適用しました（コンテキストをリセット）' : '設定を適用しました', state === 'paused' ? 'paused' : 'streaming');
                        showToast(resetContext ? '設定を適用しました（コンテキストをリセット）' : '設定を適用しました', 'success');
                    } catch (err) {
                        showToast('Lyria RealTime: ' + err.message, 'error', true);
                    } finally {
                        busy = false;
                        updateTransportButtons();
                    }
                }

                async function saveSession() {
                    if (!sessionId) return;
                    busy = true;
                    setStatus('保存中...', 'connecting');
                    updateTransportButtons();
                    try {
                        const res = await fetch('/api/gemini/music/save', noSpinner({
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ session_id: sessionId, thread_id: currentThreadId || null })
                        }));
                        const data = await res.json().catch(() => ({}));
                        if (!res.ok) throw new Error(data.error || '保存に失敗しました');
                        setStatus('保存しました', 'closed');
                        stopElapsedTimer();
                        showToast('チャットに保存しました', 'success');
                        if (data.thread_id) {
                            currentThreadId = String(data.thread_id);
                            history.pushState({}, '', '/c/' + data.thread_id);
                            get('welcome-screen').classList.add('hidden');
                        }
                        await loadMessages(data.thread_id || currentThreadId);
                        closeAndCleanup(true);
                    } catch (err) {
                        setStatus('エラー: ' + err.message, 'error');
                        showToast('Lyria RealTime: ' + err.message, 'error', true);
                    } finally {
                        busy = false;
                        updateTransportButtons();
                    }
                }

                async function cancelSession() {
                    closeStream();
                    if (sessionId) {
                        try {
                            await fetch('/api/gemini/music/cancel', noSpinner({
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({ session_id: sessionId })
                            }));
                        } catch (e) {}
                    }
                    sessionId = null;
                    stopElapsedTimer();
                    resetPlayback();
                    setStatus('準備完了', 'idle');
                }

                function resetControls() {
                    const container = $('lyria-prompt-rows');
                    if (container) container.innerHTML = '';
                    addPromptRow('', 1.0);
                    lastConfig = null;
                    streamStartTime = 0;
                    ['lyria-bpm', 'lyria-guidance', 'lyria-density', 'lyria-brightness', 'lyria-temperature'].forEach((id) => {
                        const el = $(id);
                        if (!el) return;
                        el.value = id === 'lyria-bpm' ? '120' : (id === 'lyria-guidance' ? '4' : (id === 'lyria-temperature' ? '1.1' : '0.5'));
                    });
                    const scale = $('lyria-scale');
                    if (scale) scale.value = '';
                    const mode = $('lyria-mode');
                    if (mode) mode.value = 'QUALITY';
                    ['lyria-mute-bass', 'lyria-mute-drums', 'lyria-only-bass-drums'].forEach((id) => {
                        const el = $(id);
                        if (el) el.checked = false;
                    });
                    bindRangeLabels();
                }

                function closeAndCleanup(keepThread) {
                    closeStream();
                    if (sessionId) {
                        fetch('/api/gemini/music/cancel', noSpinner({
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ session_id: sessionId })
                        })).catch(() => {});
                    }
                    sessionId = null;
                    streamOpen = false;
                    stopElapsedTimer();
                    resetPlayback();
                }

                async function sendPromptFromChat(promptText) {
                    if (!isLyriaRealtimeModel()) {
                        showToast('Lyria RealTime モデルを選択してください', 'warning', true);
                        return;
                    }
                    const clean = String(promptText || '').trim();
                    const container = $('lyria-prompt-rows');
                    if (clean && container) {
                        container.innerHTML = '';
                        addPromptRow(clean, 1.0);
                    }
                    if (sessionId) {
                        await applyPrompts();
                        return;
                    }
                    if (!clean && container && !container.children.length) {
                        addPromptRow('ambient electronic', 1.0);
                    }
                    await startSession();
                }

                function init() {
                    const playBtn = $('lyria-play-btn');
                    if (playBtn) {
                        playBtn.addEventListener('click', () => {
                            if (!sessionId) { startSession(); return; }
                            control('PLAY');
                        });
                    }
                    const pauseBtn = $('lyria-pause-btn');
                    if (pauseBtn) pauseBtn.addEventListener('click', () => control('PAUSE'));
                    const stopBtn = $('lyria-stop-btn');
                    if (stopBtn) stopBtn.addEventListener('click', () => control('STOP'));
                    const resetBtn = $('lyria-reset-btn');
                    if (resetBtn) resetBtn.addEventListener('click', () => control('RESET_CONTEXT'));
                    const addPromptBtn = $('lyria-add-prompt-btn');
                    if (addPromptBtn) addPromptBtn.addEventListener('click', () => addPromptRow('', 1.0));
                    const applyPromptsBtn = $('lyria-apply-prompts-btn');
                    if (applyPromptsBtn) applyPromptsBtn.addEventListener('click', applyPrompts);
                    const applyConfigBtn = $('lyria-apply-config-btn');
                    if (applyConfigBtn) applyConfigBtn.addEventListener('click', applyConfig);
                    const saveBtn = $('lyria-save-btn');
                    if (saveBtn) saveBtn.addEventListener('click', saveSession);
                    bindRangeLabels();
                    resetControls();
                    // Expose for sendMessage interception.
                    window.openLyriaStudio = sendPromptFromChat;
                    window.sendLyriaRealtimePrompt = sendPromptFromChat;
                }

                function requestClose() {
                    if (busy) return;
                    closeAndCleanup(false);
                }

                return { init, open: sendPromptFromChat, sendPromptFromChat, requestClose };
            })();
            LyriaRealtimeStudio.init();
            window.closeLyriaStudio = () => LyriaRealtimeStudio.requestClose();

            // ===========================================================================
            // LiveChatTranscript — render realtime voice turns directly in chat history
            // ===========================================================================
            const LiveChatTranscript = (() => {
                const CONTAINER_ID = 'live-chat-turn-container';
                const $ = (id) => document.getElementById(id);

                function ensureContainer() {
                    const chat = $('chat-container');
                    if (!chat) return null;
                    const welcome = $('welcome-screen');
                    if (welcome) welcome.classList.add('hidden');
                    let box = $(CONTAINER_ID);
                    if (!box) {
                        box = document.createElement('div');
                        box.id = CONTAINER_ID;
                        box.className = 'live-chat-turn max-w-3xl mx-auto w-full';
                        chat.appendChild(box);
                    }
                    return box;
                }

                function scrollChat() {
                    const chat = $('chat-container');
                    if (chat) chat.scrollTop = chat.scrollHeight;
                }

                function reset() {
                    clear();
                }

                function clear() {
                    const box = $(CONTAINER_ID);
                    if (box) box.remove();
                }

                function markLatestActive(box, activeRow) {
                    if (!box) return;
                    box.querySelectorAll('.live-chat-row.is-active').forEach((el) => {
                        if (el !== activeRow) el.classList.remove('is-active');
                    });
                    if (activeRow) activeRow.classList.add('is-active');
                }

                function buildRow(role, turnId) {
                    const row = document.createElement('div');
                    row.dataset.liveRole = role;
                    if (turnId) row.dataset.liveTurnId = String(turnId);
                    row.className = role === 'user'
                        ? 'live-chat-row flex justify-end'
                        : 'live-chat-row flex justify-start';
                    if (role === 'user') {
                        row.innerHTML = `<div class="max-w-[85%] rounded-2xl px-4 py-2.5 bg-blue-600/85 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot"></span><span>Live 発話</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></div></div>`;
                    } else {
                        row.innerHTML = `<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-gray-700/80 text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot"></span><span>Live 応答</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-text whitespace-pre-wrap break-words"></div></div>`;
                    }
                    return row;
                }

                function findTurnRow(box, turnId) {
                    const key = String(turnId);
                    return Array.from(box.children).find((el) => el.dataset && el.dataset.liveTurnId === key) || null;
                }

                function upsertTurn(turnId, role, text) {
                    if (!turnId || !text || !String(text).trim()) return;
                    const box = ensureContainer();
                    if (!box) return;
                    let row = findTurnRow(box, turnId);
                    if (!row) {
                        row = buildRow(role === 'user' ? 'user' : 'assistant', turnId);
                        box.appendChild(row);
                    }
                    const textEl = row.querySelector('.live-chat-text');
                    if (textEl) textEl.textContent = String(text);
                    markLatestActive(box, row);
                    scrollChat();
                }

                function upsertThought(turnId, thoughtText) {
                    if (!turnId || !thoughtText || !String(thoughtText).trim()) return;
                    const box = ensureContainer();
                    if (!box) return;
                    let row = findTurnRow(box, turnId);
                    if (!row) {
                        row = buildRow('assistant', turnId);
                        box.appendChild(row);
                    }
                    const thoughtEl = row.querySelector('.live-chat-thought');
                    if (thoughtEl) {
                        thoughtEl.textContent = String(thoughtText);
                        thoughtEl.classList.remove('hidden');
                    }
                    markLatestActive(box, row);
                    scrollChat();
                }

                function log(role, text) {
                    if (!text || !String(text).trim()) return;
                    const box = ensureContainer();
                    if (!box) return;
                    const selector = role === 'user' ? '[data-live-role="user"]' : '[data-live-role="assistant"]';
                    let row = box.querySelector(selector);
                    if (!row) {
                        row = buildRow(role === 'user' ? 'user' : 'assistant', null);
                        box.appendChild(row);
                    }
                    const textEl = row.querySelector('.live-chat-text');
                    if (textEl) textEl.textContent = String(text);
                    markLatestActive(box, row);
                    scrollChat();
                }

                function logThought(thoughtText) {
                    if (!thoughtText || !String(thoughtText).trim()) return;
                    const box = ensureContainer();
                    if (!box) return;
                    let row = box.querySelector('[data-live-role="assistant"]');
                    if (!row) {
                        log('assistant', '…');
                        row = box.querySelector('[data-live-role="assistant"]');
                    }
                    if (!row) return;
                    const thoughtEl = row.querySelector('.live-chat-thought');
                    if (thoughtEl) {
                        thoughtEl.textContent = String(thoughtText);
                        thoughtEl.classList.remove('hidden');
                    }
                    scrollChat();
                }

                window.LiveChatTranscript = { reset, clear, log, logThought, upsertTurn, upsertThought };
                return { reset, clear, log, logThought, upsertTurn, upsertThought };
            })();

            // ===========================================================================
            // AudioSettingsPopover — morphing circle-to-rounded-rect settings popup
            // ===========================================================================
            const AudioSettingsPopover = (() => {
                const $ = (id) => document.getElementById(id);
                let isOpen = false;
                let closeTimer = null;

                function open() {
                    const pop = $('audio-settings-popover');
                    const trigger = $('audio-settings-trigger');
                    if (!pop || isOpen) return;
                    if (typeof closeMinimalOptions === 'function') closeMinimalOptions();
                    if (typeof hideThinkingSlider === 'function') hideThinkingSlider();
                    if (closeTimer) { clearTimeout(closeTimer); closeTimer = null; }
                    pop.classList.remove('hidden');
                    isOpen = true;
                    if (trigger) trigger.setAttribute('aria-expanded', 'true');
                    requestAnimationFrame(() => {
                        requestAnimationFrame(() => {
                            if (isOpen) pop.classList.add('is-open');
                        });
                    });
                }

                function close() {
                    const pop = $('audio-settings-popover');
                    const trigger = $('audio-settings-trigger');
                    if (!pop || !isOpen) return;
                    isOpen = false;
                    pop.classList.remove('is-open');
                    if (trigger) trigger.setAttribute('aria-expanded', 'false');
                    if (closeTimer) clearTimeout(closeTimer);
                    closeTimer = setTimeout(() => {
                        if (!isOpen) pop.classList.add('hidden');
                        closeTimer = null;
                    }, 260);
                }

                function toggle() {
                    if (isOpen) close();
                    else open();
                }

                function updateSummary() {
                    const mode = typeof getAudioUiMode === 'function' ? getAudioUiMode() : 'none';
                    const badge = $('sts-mode-label');
                    const summaryText = $('audio-settings-summary-text');
                    if (!summaryText) return;
                    const parts = [];
                    if (mode === 'live-hybrid' || mode === 'voice-only') {
                        const model = $('model-select') ? $('model-select').value : '';
                        const isOpenAiLive = typeof OPENAI_LIVE_STS_MODELS !== 'undefined' && OPENAI_LIVE_STS_MODELS.has(model);
                        const liveModeSel = $('sts-live-mode');
                        const isLiveTranslate = isOpenAiLive && !!(liveModeSel && liveModeSel.value === 'translate');
                        if (badge) {
                            if (isGeminiLiveTranslateModel() || model === 'gpt-realtime-translate' || isLiveTranslate) badge.textContent = 'Translate';
                            else if (isGeminiLiveTranscribeModel() || isXaiLiveTranscribeModel() || isTranscriptionModel()) badge.textContent = 'STT';
                            else badge.textContent = 'Live';
                        }
                        const voiceWrap = $('sts-voice-wrap');
                        const voiceSel = $('sts-voice');
                        if (voiceWrap && !voiceWrap.classList.contains('hidden') && voiceSel && voiceSel.value) {
                            parts.push(voiceSel.options[voiceSel.selectedIndex]?.text || voiceSel.value);
                        }
                        const langWrap = $('sts-lang-wrap');
                        const langSel = $('sts-target-lang');
                        if (langWrap && !langWrap.classList.contains('hidden') && langSel) {
                            parts.push(`→ ${langSel.options[langSel.selectedIndex]?.text || langSel.value}`);
                        }
                        const speedWrap = $('sts-speed-wrap');
                        const speedEl = $('sts-speed');
                        if (speedWrap && !speedWrap.classList.contains('hidden') && speedEl) {
                            parts.push(`${Number(speedEl.value || 1).toFixed(2)}x`);
                        }
                        if (isOpenAiLive) {
                            parts.push(isLiveTranslate ? '同時通訳' : '同時発話');
                        }
                    } else if (mode === 'tts') {
                        if (badge) badge.textContent = 'TTS';
                        const voiceSel = $('tts-voice');
                        if (voiceSel && voiceSel.value) parts.push(voiceSel.options[voiceSel.selectedIndex]?.text || voiceSel.value);
                        const speedEl = $('tts-speed');
                        if (speedEl && !speedEl.disabled) parts.push(`${Number(speedEl.value || 1).toFixed(2)}x`);
                    } else if (mode === 'asr') {
                        if (badge) badge.textContent = 'ASR';
                        const fmt = $('sarashina-asr-format');
                        if (fmt && fmt.value) parts.push(fmt.value);
                    } else if (mode === 'lyria') {
                        if (badge) badge.textContent = 'Music';
                        const inst = $('music-instrumental');
                        parts.push(inst && inst.checked ? 'インストゥルメンタル' : 'ボーカルあり');
                    } else if (mode === 'lyria-realtime') {
                        if (badge) badge.textContent = 'Lyria Live';
                        const bpm = $('lyria-bpm');
                        if (bpm) parts.push(`${bpm.value} BPM`);
                    }
                    summaryText.textContent = parts.length ? parts.join(' · ') : '設定';
                }

                function syncModel(mode) {
                    if (mode === 'none') close();
                    updateSummary();
                }

                function init() {
                    const trigger = $('audio-settings-trigger');
                    const summary = $('audio-settings-summary');
                    const closeBtn = $('audio-settings-popover-close');
                    const pop = $('audio-settings-popover');
                    if (trigger) trigger.addEventListener('click', (e) => { e.stopPropagation(); toggle(); });
                    if (summary) summary.addEventListener('click', (e) => { e.stopPropagation(); toggle(); });
                    if (closeBtn) closeBtn.addEventListener('click', () => close());
                    if (pop) {
                        pop.addEventListener('change', (e) => {
                            if (e && e.target && e.target.id === 'sts-live-mode' && typeof updateStsOptions === 'function') {
                                updateStsOptions();
                            }
                            updateSummary();
                        });
                        pop.addEventListener('input', () => updateSummary());
                    }
                    document.addEventListener('click', (e) => {
                        if (!isOpen) return;
                        const wrap = $('audio-composer-wrap');
                        if (wrap && !wrap.contains(e.target)) close();
                    });
                    document.addEventListener('keydown', (e) => {
                        if (isOpen && e.key === 'Escape') close();
                    });
                    window.AudioSettingsPopover = { open, close, toggle, updateSummary, syncModel };
                    window.VoiceStudioOpen = false;
                    window.VoiceStudio = {
                        open,
                        close,
                        closeIfOpen: close,
                        log: LiveChatTranscript.log,
                        logThought: LiveChatTranscript.logThought,
                        isStudioMode: () => isStsModel(),
                        syncDock: () => updateSummary()
                    };
                    updateSummary();
                }

                return { init, open, close, toggle, updateSummary, syncModel };
            })();
            AudioSettingsPopover.init();

            let currentRtPlayer = null;

            function stopStsPlayback() {
                if (currentRtPlayer) {
                    currentRtPlayer.stop();
                    currentRtPlayer = null;
                }
                if (stsPlaybackAudio) {
                    try { stsPlaybackAudio.pause(); } catch (e) {}
                    try { stsPlaybackAudio.src = ''; } catch (e) {}
                    stsPlaybackAudio = null;
                }
            }
            async function playStsAudio(url) {
                stopStsPlayback();
                const audio = new Audio();
                audio.src = url;
                audio.preload = 'auto';
                audio.autoplay = true;
                audio.playsInline = true;
                stsPlaybackAudio = audio;
                await audio.play();
                return new Promise(resolve => {
                    audio.onended = () => resolve('ended');
                    audio.onerror = () => resolve('error');
                });
            }
            function cancelRecording() {
                if (rtVoiceSession.isActive()) {
                    rtVoiceSession._cancel();
                    return;
                }
                if (mediaRecorder && mediaRecorder.state === "recording") {
                    stsCancelPending = true;
                    mediaRecorder.stop();
                }
            }
            function getMicCaptureConstraints() {
                const stsMode = isStsModel();
                const supported = (navigator.mediaDevices && navigator.mediaDevices.getSupportedConstraints)
                    ? navigator.mediaDevices.getSupportedConstraints()
                    : {};
                const audio = { channelCount: 1 };
                const isLiveDuplex = stsMode
                    && !isTranscriptionModel()
                    && !isGeminiLiveTranscribeModel()
                    && !isXaiLiveTranscribeModel();
                if (isLiveDuplex) {
                    if (supported.echoCancellation !== false) audio.echoCancellation = true;
                    if (supported.noiseSuppression !== false) audio.noiseSuppression = true;
                    if (supported.autoGainControl !== false) audio.autoGainControl = true;
                    return { audio };
                }
                if (stsMode) return { audio: true };
                if (supported.echoCancellation) audio.echoCancellation = false;
                if (supported.noiseSuppression) audio.noiseSuppression = false;
                if (supported.autoGainControl) audio.autoGainControl = false;
                return { audio };
            }
            get('mic-btn').onclick = async () => {
                if (abortController) {
                    showToast("回答生成中です。完了までお待ちいただくか、停止してください。", "warning", true);
                    return;
                }
                if (uploadProgressState.active > 0) {
                    showToast("ファイルの送信・処理中です。しばらくお待ちください。", "warning", true);
                    return;
                }
                if (rtVoiceSession.isActive()) {
                    if (!rtVoiceSession.capturing) {
                        await rtVoiceSession.enableMicCapture();
                        return;
                    }
                    get('mic-btn').classList.remove('bg-red-600', 'animate-pulse', 'is-live-active');
                    get('mic-btn').classList.add('bg-gray-700');
                    rtVoiceSession.stop();
                    return;
                }
                if (mediaRecorder && mediaRecorder.state === "recording") {
                    mediaRecorder.stop();
                    get('mic-btn').classList.remove('bg-red-600', 'animate-pulse');
                    get('mic-btn').classList.add('bg-gray-700');
                    if (!isStsModel()) setMicRecordingIndicator('録音を処理中…', 'processing');
                    if (isStsModel()) setStsStatus('Processing...', true);
                    return;
                }
                try {
                    // Pre-activate audio for STS to bypass browser autoplay restrictions
                    if (isStsModel()) {
                        try {
                            const dummyAudio = new Audio();
                            dummyAudio.src = 'data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=';
                            dummyAudio.play().catch(() => {});
                        } catch (e) {}
                    }

                    if (isRealtimeSessionModel()) {
                        await rtVoiceSession.start();
                        return;
                    }

                    if (!isStsModel()) {
                        resetMicWaveformBars();
                        setMicRecordingIndicator('録音準備中…', 'processing');
                    }
                    const stream = await navigator.mediaDevices.getUserMedia(getMicCaptureConstraints());
                    mediaRecorder = new MediaRecorder(stream);
                    audioChunks = [];
                    stsCancelPending = false;
                    const recordingStartedInStsMode = isStsModel();
                    mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
                    mediaRecorder.onstop = async () => {
                        if (stsCancelPending) {
                            audioChunks = [];
                            get('file-preview').classList.add('hidden');
                            stream.getTracks().forEach(track => track.stop());
                            stopSilenceMonitor();
                            stopMicWaveform();
                            if (!recordingStartedInStsMode) {
                                setMicRecordingIndicator('録音をキャンセルしました', 'idle');
                                micIndicatorHideTimer = setTimeout(() => setMicRecordingIndicator('', 'hidden'), 900);
                            }
                            if (isStsModel()) setStsStatus('Canceled', false);
                            setTimeout(() => { if (isStsModel()) setStsStatus('Tap to speak', false); }, 800);
                            return;
                        }
                        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                        const file = new File([audioBlob], "recording.webm", { type: 'audio/webm' });
                        const fd = new FormData();
                        fd.append('file', file);
                        get('file-preview').classList.remove('hidden');
                        const stsMode = recordingStartedInStsMode;
                        get('file-name').innerText = stsMode ? "Processing voice..." : "Transcribing...";
                        try {
                            if (stsMode) {
                                if (!currentThreadId) {
                                    const r = await apiFetch(CHAT_CONFIG.urls.handleThreads, {
                                        method:'POST',
                                        headers:{'Content-Type':'application/json'},
                                        body: JSON.stringify({ is_temporary: temporaryChatEnabled })
                                    });
                                    const d = await r.json();
                                    currentThreadId = d.id !== null && d.id !== undefined ? String(d.id) : d.id;
                                    setTemporaryChatUiState(!!(d && d.is_temporary));
                                    setCurrentChatHeaderTitle(d && d.title);
                                    applyTemporaryChatRuntimeMeta(d || {});
                                    ensureTemporaryChatHeartbeat(true);
                                    history.pushState({}, '', '/c/' + d.id);
                                    get('welcome-screen').classList.add('hidden');
                                }
                                if (currentThreadId && activeSkill) {
                                    threadSkillMap[currentThreadId] = activeSkill;
                                    pendingSkillForNewThread = null;
                                }
                                fd.append('model', get('model-select').value);
                                fd.append('thread_id', currentThreadId);
                                if (get('sts-voice')) fd.append('sts_voice', get('sts-voice').value || '');
                                if (get('sts-reasoning-effort')) fd.append('sts_reasoning_effort', get('sts-reasoning-effort').value || '');
                                if (get('sts-speed')) fd.append('sts_speed', get('sts-speed').value || '');
                                if (get('sts-rate-in')) fd.append('sts_rate_in', get('sts-rate-in').value || '');
                                if (get('sts-rate-out')) fd.append('sts_rate_out', get('sts-rate-out').value || '');
                                if (get('sts-thinking-level')) fd.append('sts_thinking_level', get('sts-thinking-level').value || '');
                                if (get('sts-include-thoughts')) fd.append('sts_include_thoughts', get('sts-include-thoughts').checked ? 'true' : '');
                                setStsStatus('Sending audio...', true);
                                const stsRes = await apiFetch("/sts", { method: 'POST', body: fd });
                                if (!stsRes.ok) {
                                    const errData = await stsRes.json().catch(() => ({}));
                                    throw new Error(errData.error || "Speech-to-speech failed");
                                }

                                const reader = stsRes.body.getReader();
                                const decoder = new TextDecoder();
                                let buffer = '';
                                let stsData = null;
                                let rtPlayer = null;
                                if (stsOpt('sts-auto-play')) {
                                    rtPlayer = new RealTimeAudioPlayer();
                                    currentRtPlayer = rtPlayer;
                                }

                                setStsStatus(isTranscriptionModel() ? 'Transcribing...' : 'Processing audio...', true);

                                let firstChunk = true;
                                let studioInput = '';
                                let studioAssistant = '';
                                while (true) {
                                    const { done, value } = await reader.read();
                                    if (done) break;

                                    buffer += decoder.decode(value, { stream: true });
                                    const lines = buffer.split('\n');
                                    buffer = lines.pop();

                                    for (const line of lines) {
                                        if (!line.trim()) continue;
                                        const chunk = JSON.parse(line);
                                        if (chunk.error) throw new Error(chunk.error);

                                        if (chunk.audio_delta && rtPlayer) {
                                            if (firstChunk) {
                                                setStsStatus('Playing response...', false);
                                                firstChunk = false;
                                            }
                                            await rtPlayer.addChunk(chunk.audio_delta);
                                        }
                                        if (chunk.input_delta) {
                                            studioInput += chunk.input_delta;
                                            if (window.VoiceStudio) window.VoiceStudio.log('user', studioInput);
                                        }
                                        if (chunk.transcript_delta) {
                                            studioAssistant += chunk.transcript_delta;
                                            if (window.VoiceStudio) window.VoiceStudio.log('assistant', studioAssistant);
                                        }
                                        // Streaming models end with `final`; the one-shot reply (Realtime Whisper) carries `audio_url`.
                                        if (chunk.final || chunk.audio_url) {
                                            stsData = chunk;
                                        }
                                    }
                                }
                                if (window.VoiceStudio && !studioInput.trim()) {
                                    window.VoiceStudio.log('user', '（音声メッセージ）');
                                }

                                if (stsData && (stsData.audio_url || stsData.transcription_only)) {
                                    if (stsOpt('sts-auto-restart') && isStsModel()) {
                                        // Wait a bit for rtPlayer to finish if it's still playing
                                        setTimeout(() => {
                                            setStsStatus('Listening...', true);
                                            get('mic-btn').click();
                                        }, 500);
                                    } else {
                                        setStsStatus('Tap to speak', false);
                                    }
                                    await loadMessages(currentThreadId);
                                } else if (!stsData && !rtPlayer) {
                                     // Fallback for sync responses if any
                                }
                            } else {
                                const micModeEl = get('set-mic-transcribe-mode');
                                const llmMicMode = !!(micModeEl && micModeEl.value === 'llm');
                                if (llmMicMode && !supportsAudioInputModel()) {
                                    showToast("現在のモデルはLLM音声文字起こし（音声入力）に対応していません", "error", true);
                                    return;
                                }
                                fd.append('llm_model', get('model-select') ? (get('model-select').value || '') : '');
                                const transRes = await apiFetch(CHAT_CONFIG.urls.transcribe, {
                                    method: 'POST',
                                    body: fd
                                });
                                const transData = await transRes.json();
                                if (transData.transcript) {
                                    const input = get('prompt-input');
                                    input.value += (input.value ? " " : "") + transData.transcript;
                                    input.style.height = 'auto';
                                    input.style.height = input.scrollHeight + 'px';
                                } else {
                                    showToast(transData.error || "Transcription failed", "error", true);
                                }
                            }
                        } catch (err) {
                            showToast("Audio processing error: " + err.message, "error", true);
                        } finally {
                            get('file-preview').classList.add('hidden');
                            stream.getTracks().forEach(track => track.stop());
                            stopSilenceMonitor();
                            stopMicWaveform();
                            if (!stsMode) setMicRecordingIndicator('', 'hidden');
                            if (stsMode) setStsStatus('Tap to speak', false);
                        }
                    };
                    mediaRecorder.start();
                    get('mic-btn').classList.remove('bg-gray-700');
                    get('mic-btn').classList.add('bg-red-600', 'animate-pulse');
                    if (!isStsModel()) {
                        setMicRecordingIndicator('録音中…', 'recording');
                        startMicWaveform(stream);
                    }
                    startSilenceMonitor(stream);
                    if (isStsModel()) setStsStatus('Recording... Tap to stop', true);
                } catch (err) {
                    stopMicWaveform();
                    if (!isStsModel()) setMicRecordingIndicator('', 'hidden');
                    alert("Microphone access denied or not available.");
                }
            };
