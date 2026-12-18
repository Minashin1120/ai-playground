            function stopSilenceMonitor() {
                if (stsSilenceInterval) { clearInterval(stsSilenceInterval); stsSilenceInterval = null; }
                if (stsSource) { try { stsSource.disconnect(); } catch(e) {} stsSource = null; }
                if (stsAudioCtx) { try { stsAudioCtx.close(); } catch(e) {} stsAudioCtx = null; }
                stsAnalyser = null;
            }
            function startSilenceMonitor(stream) {
                if (!isStsModel() || !stsOpt('sts-auto-send')) return;
                stopSilenceMonitor();
                const AC = window.AudioContext || window.webkitAudioContext;
                if (!AC) return;
                stsAudioCtx = new AC();
                stsAnalyser = stsAudioCtx.createAnalyser();
                stsAnalyser.fftSize = 2048;
                stsSource = stsAudioCtx.createMediaStreamSource(stream);
                stsSource.connect(stsAnalyser);
                const data = new Uint8Array(stsAnalyser.fftSize);
                const silenceMs = getStsSilenceMs();
                const threshold = 0.02;
                stsLastSoundTs = 0;
                stsHasSound = false;
                stsSilenceInterval = setInterval(() => {
                    if (!stsAnalyser) return;
                    stsAnalyser.getByteTimeDomainData(data);
                    let sum = 0;
                    for (let i = 0; i < data.length; i++) {
                        const v = (data[i] - 128) / 128;
                        sum += v * v;
                    }
                    const rms = Math.sqrt(sum / data.length);
                    if (rms > threshold) {
                        if (!stsHasSound) stsHasSound = true;
                        stsLastSoundTs = Date.now();
                        return;
                    }
                    if (stsHasSound && Date.now() - stsLastSoundTs > silenceMs) {
                        if (mediaRecorder && mediaRecorder.state === "recording") {
                            mediaRecorder.stop();
                        }
                    }
                }, 200);
            }
            class RealTimeAudioPlayer {
                constructor(sampleRate = 24000, onIdle = null) {
                    const AC = window.AudioContext || window.webkitAudioContext;
                    this.ctx = new AC({ sampleRate });
                    this.nextStartTime = 0;
                    this.bufferDelay = 0.06; // 60ms low-latency jitter buffer
                    this.started = false;
                    this.sources = new Set();
                    this.onIdle = typeof onIdle === 'function' ? onIdle : null;
                    this._idleTimer = null;
                }
                isPlaying() {
                    return this.sources.size > 0;
                }
                async addChunk(base64Data) {
                    if (!this.ctx) return;
                    if (this._idleTimer) { clearTimeout(this._idleTimer); this._idleTimer = null; }
                    const binary = atob(base64Data);
                    const bytes = new Uint8Array(binary.length);
                    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                    const pcm = new Int16Array(bytes.buffer);
                    if (!pcm.length) return;
                    const float32 = new Float32Array(pcm.length);
                    for (let i = 0; i < pcm.length; i++) float32[i] = pcm[i] / 32768.0;

                    const buffer = this.ctx.createBuffer(1, float32.length, this.ctx.sampleRate);
                    buffer.getChannelData(0).set(float32);

                    if (this.ctx.state === 'suspended') await this.ctx.resume();

                    const source = this.ctx.createBufferSource();
                    source.buffer = buffer;
                    source.connect(this.ctx.destination);
                    this.sources.add(source);
                    source.onended = () => {
                        this.sources.delete(source);
                        if (this.sources.size === 0 && this.ctx && this.onIdle) {
                            if (this._idleTimer) clearTimeout(this._idleTimer);
                            this._idleTimer = setTimeout(() => {
                                this._idleTimer = null;
                                if (this.sources.size === 0 && this.ctx && this.onIdle) this.onIdle();
                            }, 280);
                        }
                    };

                    if (!this.started || this.nextStartTime < this.ctx.currentTime) {
                        this.nextStartTime = this.ctx.currentTime + this.bufferDelay;
                        this.started = true;
                    }
                    const startTime = Math.max(this.ctx.currentTime, this.nextStartTime);
                    source.start(startTime);
                    this.nextStartTime = startTime + buffer.duration;
                }
                flush() {
                    if (this._idleTimer) { clearTimeout(this._idleTimer); this._idleTimer = null; }
                    this.sources.forEach((src) => {
                        try { src.onended = null; src.stop(); src.disconnect(); } catch (e) {}
                    });
                    this.sources.clear();
                    this.nextStartTime = 0;
                    this.started = false;
                }
                stop() {
                    this.flush();
                    if (this.ctx) {
                        try { this.ctx.close(); } catch (e) {}
                        this.ctx = null;
                    }
                }
            }

            // ===========================================================================
            // RealtimeVoiceSession — true real-time STS over a server-held session.
            // The server keeps the provider WebSocket open; this controller streams
            // microphone PCM to the server via HTTP, consumes audio/transcripts over
            // SSE, and plays responses while the user keeps talking (server VAD or
            // Gemini's natural turn handling drives turn-taking).
            // ===========================================================================
            class RealtimeVoiceSession {
                constructor() {
                    this.active = false;
                    this.capturing = false;
                    this.sessionId = null;
                    this.abortCtrl = null;
                    this.reader = null;
                    this.audioCtx = null;
                    this.processor = null;
                    this.stream = null;
                    this.rtPlayer = null;
                    this.rateIn = 24000;
                    this.rateOut = 24000;
                    this.userTranscript = '';
                    this.assistantTranscript = '';
                    this.assistantThought = '';
                    this.speechActive = false;
                    this.responseDoneCount = 0;
                    this.lastAudioAt = 0;
                    this.streamError = null;
                    this.saved = false;
                    this.saving = false;
                    this.stopping = false;
                    this.audioQueue = [];
                    this.audioFlush = null;
                    // Browser-direct Gemini Live transport (ephemeral token).
                    // Non-Gemini models (and Vertex AI) use the server session.
                    this.direct = false;
                    this.ws = null;
                    this.directReady = null;
                    this.directUrl = '';
                    this.directToken = '';
                    this.directExpiresAt = 0;
                    this.resumeHandle = null;
                    this.directResumes = 0;
                    this.directSetup = null;
                    this.directModel = '';
                    this.directTranscribe = false;
                    this.directTranslate = false;
                    this.directThinking = false;
                    this.transcriptionMode = 'VERBATIM';
                    this.assistantAudioChunks = [];
                    this.assistantAudioBytes = 0;
                    this.userRecorder = null;
                    this.userAudioChunks = [];
                    this.userRecorderDone = null;
                    this.userTurnBreak = false;
                    this.assistantTurnBreak = false;
                    this.userInterim = '';
                    this.goAwayNotified = false;
                    this.fullDuplex = false;
                    this.liveMode = 'conversation';
                    this.micMuted = false;
                    this.audioGen = 0;
                    this.liveTurns = [];
                    this.liveTurnMap = new Map();
                    this.directTurnSeq = 0;
                    this.activeDirectUserTurnId = null;
                    this.activeDirectAssistantTurnId = null;
                    this.directTurnAudioChunks = new Map();
                }

                isActive() {
                    return this.active;
                }

                async start(opts = {}) {
                    if (this.active) return;
                    const textOnly = !!(opts && opts.textOnly);
                    if (this.saving || this.stopping) {
                        showToast('前の会話を処理中です。しばらくお待ちください。', 'warning', true);
                        return;
                    }
                    const model = get('model-select') ? get('model-select').value : '';
                    if (!isRealtimeSessionModel()) {
                        showToast('このモデルはリアルタイム会話に対応していません', 'warning', true);
                        return;
                    }
                    if (window.LiveChatTranscript) window.LiveChatTranscript.reset();
                    if (!currentThreadId) {
                        try {
                            const r = await apiFetch(CHAT_CONFIG.urls.handleThreads, {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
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
                        } catch (e) {
                            showToast('スレッドの作成に失敗しました: ' + e.message, 'error', true);
                            return;
                        }
                    }
                    const isOpenAiLiveModel = typeof OPENAI_LIVE_STS_MODELS !== 'undefined' && OPENAI_LIVE_STS_MODELS.has(model);
                    const isOpenAiLiveEagernessModel = typeof OPENAI_LIVE_EAGERNESS_MODELS !== 'undefined' && OPENAI_LIVE_EAGERNESS_MODELS.has(model);
                    const liveMode = (isOpenAiLiveModel && get('sts-live-mode')) ? (get('sts-live-mode').value || 'conversation') : 'conversation';
                    const speechEagerness = (isOpenAiLiveEagernessModel && get('sts-speech-eagerness')) ? (get('sts-speech-eagerness').value || '') : '';
                    const payload = {
                        model,
                        thread_id: currentThreadId,
                        voice: get('sts-voice') ? get('sts-voice').value : '',
                        speed: get('sts-speed') ? get('sts-speed').value : '',
                        rate_in: get('sts-rate-in') ? get('sts-rate-in').value : '',
                        rate_out: get('sts-rate-out') ? get('sts-rate-out').value : '',
                        thinking_level: get('sts-thinking-level') ? get('sts-thinking-level').value : '',
                        include_thoughts: get('sts-include-thoughts') ? get('sts-include-thoughts').checked : false,
                        reasoning_effort: get('sts-reasoning-effort') ? get('sts-reasoning-effort').value : '',
                        live_mode: isOpenAiLiveModel ? liveMode : '',
                        speech_eagerness: speechEagerness,
                        target_lang: ((isGeminiLiveTranslateModel() || model === 'gpt-realtime-translate' || (isOpenAiLiveModel && liveMode === 'translate')) && get('sts-target-lang')) ? get('sts-target-lang').value : ''
                    };
                    if (isXaiLiveTranscribeModel() && get('sts-custom-vocab')) payload.custom_vocabulary = get('sts-custom-vocab').value.split(/[,、\n]/);
                    if (isGeminiLiveTranscribeModel()) {
                        payload.transcription_mode = get('sts-transcribe-mode') ? get('sts-transcribe-mode').value : 'VERBATIM';
                        payload.custom_vocabulary = get('sts-custom-vocab')
                            ? get('sts-custom-vocab').value.split(/[,、\n]/).map((s) => s.trim()).filter(Boolean).slice(0, 1000)
                            : [];
                    }
                    this.saved = false;
                    this.userTranscript = '';
                    this.assistantTranscript = '';
                    this.assistantThought = '';
                    this.responseDoneCount = 0;
                    this.lastAudioAt = 0;
                    this.streamError = null;
                    this.rtPlayer = null;
                    this.audioQueue = [];
                    this.audioFlush = null;
                    this.assistantAudioChunks = [];
                    this.assistantAudioBytes = 0;
                    this.userAudioChunks = [];
                    this.userTurnBreak = false;
                    this.assistantTurnBreak = false;
                    this.userInterim = '';
                    this.fullDuplex = isOpenAiLiveModel;
                    this.liveMode = isOpenAiLiveModel ? liveMode : 'conversation';
                    this.micMuted = false;
                    this.audioGen = 0;
                    this.liveTurns = [];
                    this.liveTurnMap = new Map();
                    this.directTurnSeq = 0;
                    this.activeDirectUserTurnId = null;
                    this.activeDirectAssistantTurnId = null;
                    this.directTurnAudioChunks = new Map();
                    setStsStatus('接続中...', true);
                    let connected = false;
                    if (isGeminiLiveModel()) {
                        connected = await this._tryStartDirect(payload);
                    }
                    if (!connected) {
                        try {
                            const resp = await apiFetch('/api/realtime/start', {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify(payload)
                            });
                            const data = await resp.json().catch(() => ({}));
                            if (!resp.ok) throw new Error(data.error || 'セッション開始に失敗しました');
                            this.sessionId = data.session_id;
                            this.rateIn = data.rate_in || this.rateIn;
                            this.rateOut = data.rate_out || this.rateOut;
                            if (typeof data.full_duplex === 'boolean') this.fullDuplex = data.full_duplex;
                            if (typeof data.live_mode === 'string' && data.live_mode) this.liveMode = data.live_mode;
                        } catch (e) {
                            setStsStatus('接続エラー', false);
                            showToast('リアルタイムセッションを開始できませんでした: ' + e.message, 'error', true);
                            return;
                        }
                        // Open the SSE stream first so audio events are not missed.
                        this.abortCtrl = new AbortController();
                        this._openStream();
                    }
                    this.active = true;
                    this.capturing = false;
                    if (typeof this._syncMuteUi === 'function') this._syncMuteUi();

                    if (!textOnly) {
                        // Start mic capture: direct models send PCM over the
                        // WebSocket, server sessions POST it to /api/realtime/audio.
                        try {
                            await this._startCapture();
                            this.capturing = true;
                        } catch (e) {
                            setStsStatus('マイクエラー', false);
                            showToast('マイクを利用できません: ' + e.message, 'error', true);
                            this._cancel();
                            return;
                        }
                        if (get('mic-btn')) {
                            get('mic-btn').classList.remove('bg-gray-700');
                            get('mic-btn').classList.add('bg-red-600', 'animate-pulse');
                        }
                        setStsStatus(
                            this.fullDuplex
                                ? (this.liveMode === 'translate' ? '同時通訳中（話しながら翻訳します）' : '会話中（聞きながら話せます）')
                                : '話してください...',
                            true
                        );
                    } else {
                        setStsStatus('ライブ接続中（テキスト/音声）', true);
                    }
                }

                // ------------------------------------------------------------------
                // Browser-direct Gemini Live (ephemeral token, v1beta)
                // ------------------------------------------------------------------
                _buildDirectSetup(payload) {
                    const model = payload.model;
                    const transcribe = this.directTranscribe;
                    const translate = this.directTranslate;
                    const generationConfig = {
                        responseModalities: transcribe ? ['TEXT'] : ['AUDIO']
                    };
                    const setup = {
                        model: 'models/' + model,
                        generationConfig,
                        // Ask for resumption handles so a provider-side reset
                        // can reconnect within the token lifetime (docs).
                        sessionResumption: {}
                    };
                    if (transcribe) {
                        setup.inputAudioTranscription = {
                            mode: payload.transcription_mode || 'VERBATIM',
                            languageCodes: []
                        };
                        if (payload.custom_vocabulary && payload.custom_vocabulary.length) {
                            setup.inputAudioTranscription.customVocabulary = payload.custom_vocabulary;
                        }
                    } else {
                        setup.inputAudioTranscription = {};
                        setup.outputAudioTranscription = {};
                        if (translate) {
                            generationConfig.translationConfig = {
                                targetLanguageCode: normalizeGeminiTargetLang(payload.target_lang),
                                echoTargetLanguage: false
                            };
                        } else if (payload.voice) {
                            generationConfig.speechConfig = {
                                voiceConfig: { prebuiltVoiceConfig: { voiceName: payload.voice } }
                            };
                        }
                        if (this.directThinking && payload.thinking_level) {
                            generationConfig.thinkingConfig = {
                                thinkingLevel: payload.thinking_level,
                                includeThoughts: !!payload.include_thoughts
                            };
                        }
                    }
                    return { setup };
                }

                async _tryStartDirect(payload) {
                    let info = null;
                    // Capture the panel choices now so a model change during
                    // the session cannot alter the running setup or save model.
                    this.directModel = payload.model;
                    this.directTranscribe = isGeminiLiveTranscribeModel();
                    this.directTranslate = isGeminiLiveTranslateModel();
                    this.directThinking = isGeminiLiveThinkingModel();
                    const body = { model: payload.model };
                    if (this.directTranscribe) {
                        body.transcription_mode = payload.transcription_mode || 'VERBATIM';
                        body.custom_vocabulary = payload.custom_vocabulary || [];
                    } else {
                        body.voice = payload.voice;
                        body.thinking_level = payload.thinking_level;
                        body.include_thoughts = payload.include_thoughts;
                        body.target_lang = payload.target_lang;
                    }
                    try {
                        const resp = await apiFetch('/api/gemini/session', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify(body)
                        });
                        const data = await resp.json().catch(() => ({}));
                        if (!resp.ok || !data.direct || !data.token) {
                            if (data.reason !== 'vertex_ai') {
                                console.warn('Gemini Live: browser-direct unavailable, using the server session', data.reason || data.error || resp.status);
                            }
                            return false;
                        }
                        info = data;
                    } catch (e) {
                        console.warn('Gemini Live: token request failed, using the server session', e);
                        return false;
                    }
                    this.rateIn = info.rate_in || 16000;
                    this.rateOut = info.rate_out || 24000;
                    this.directUrl = info.url;
                    this.directToken = info.token;
                    this.directExpiresAt = Date.parse(info.expires_at || '') || 0;
                    this.directSetup = this._buildDirectSetup(payload);
                    this.transcriptionMode = (payload.transcription_mode || 'VERBATIM').toUpperCase();
                    this.resumeHandle = null;
                    this.directResumes = 0;
                    this.goAwayNotified = false;
                    this.usageMetadata = null;
                    this.directStartedAt = Date.now();
                    try {
                        await this._connectDirect();
                        return true;
                    } catch (e) {
                        console.warn('Gemini Live: direct connection failed, using the server session', e);
                        this.direct = false;
                        this.directSetup = null;
                        if (this.ws) { try { this.ws.close(); } catch (err) {} this.ws = null; }
                        this.rateIn = 24000;
                        this.rateOut = 24000;
                        return false;
                    }
                }

                _connectDirect() {
                    return new Promise((resolve, reject) => {
                        let settled = false;
                        const finish = (err) => {
                            if (settled) return;
                            settled = true;
                            clearTimeout(timer);
                            if (err) reject(err); else resolve();
                        };
                        const timer = setTimeout(() => finish(new Error('接続がタイムアウトしました')), 12000);
                        let ws;
                        try {
                            ws = new WebSocket(this.directUrl + '?access_token=' + encodeURIComponent(this.directToken));
                        } catch (e) {
                            finish(e);
                            return;
                        }
                        this.ws = ws;
                        this.direct = true;
                        this.directReady = finish;
                        ws.binaryType = 'arraybuffer';
                        ws.onopen = () => {
                            if (this.ws !== ws) return;
                            const msg = JSON.parse(JSON.stringify(this.directSetup));
                            if (this.resumeHandle) msg.setup.sessionResumption = { handle: this.resumeHandle };
                            try { ws.send(JSON.stringify(msg)); } catch (e) { finish(e); }
                        };
                        ws.onmessage = (e) => { if (this.ws === ws) this._handleDirectMessage(e); };
                        ws.onerror = () => finish(new Error('接続に失敗しました'));
                        ws.onclose = (ev) => { if (this.ws === ws) this._directClosed(ev); };
                    });
                }

                _handleDirectMessage(e) {
                    let msg = null;
                    try {
                        msg = JSON.parse(typeof e.data === 'string' ? e.data : new TextDecoder().decode(e.data));
                    } catch (err) { return; }
                    if (msg.setupComplete !== undefined) {
                        const ready = this.directReady;
                        this.directReady = null;
                        if (ready) ready();
                    }
                    const um = msg.usageMetadata || msg.usage_metadata;
                    if (um && typeof um === 'object') {
                        this.usageMetadata = um;
                    }
                    const sc = msg.serverContent;
                    if (sc) {
                        if (sc.modelTurn) {
                            (sc.modelTurn.parts || []).forEach((p) => {
                                const inline = p.inlineData || {};
                                if (inline.data) this._playDirectAudio(inline.data);
                                if (p.text) {
                                    if (p.thought) {
                                        this.assistantThought += p.text;
                                        if (!this.directTranscribe) {
                                            const turn = this._ensureDirectTurn('assistant');
                                            turn.thought += p.text;
                                            if (window.LiveChatTranscript && window.LiveChatTranscript.upsertThought) {
                                                window.LiveChatTranscript.upsertThought(turn.id, turn.thought);
                                            }
                                        } else if (window.LiveChatTranscript) {
                                            window.LiveChatTranscript.logThought(this.assistantThought);
                                        }
                                    } else if (!this.directTranscribe) {
                                        this._appendDirectAssistant(p.text);
                                    }
                                }
                            });
                        }
                        if (sc.outputTranscription && sc.outputTranscription.text) {
                            this._appendDirectAssistant(sc.outputTranscription.text);
                        }
                        if (sc.inputTranscription && sc.inputTranscription.text) {
                            const text = String(sc.inputTranscription.text);
                            const smart = this.directTranscribe && this.transcriptionMode === 'SMART';
                            if (smart) {
                                this.userTranscript = text;
                            } else {
                                this.userTranscript += (this.userTurnBreak && this.userTranscript ? '\n' : '') + text;
                            }
                            this.userInterim = '';
                            this.userTurnBreak = false;
                            if (!this.directTranscribe && window.LiveChatTranscript && window.LiveChatTranscript.upsertTurn) {
                                const turn = this._ensureDirectTurn('user');
                                turn.text += text;
                                window.LiveChatTranscript.upsertTurn(turn.id, 'user', turn.text);
                            } else if (window.VoiceStudio) {
                                window.VoiceStudio.log('user', this.userTranscript);
                            }
                        } else if (sc.interimInputTranscription && typeof sc.interimInputTranscription.text === 'string') {
                            this.userInterim = sc.interimInputTranscription.text;
                            if (!this.directTranscribe && window.LiveChatTranscript && window.LiveChatTranscript.upsertTurn) {
                                const turn = this._ensureDirectTurn('user');
                                const shownTurn = this.userInterim
                                    ? (turn.text ? turn.text + ' ' + this.userInterim : this.userInterim)
                                    : turn.text;
                                if (shownTurn) window.LiveChatTranscript.upsertTurn(turn.id, 'user', shownTurn);
                            } else {
                                const shown = this.userInterim
                                    ? (this.userTranscript ? this.userTranscript + '\n' + this.userInterim : this.userInterim)
                                    : this.userTranscript;
                                if (window.VoiceStudio) window.VoiceStudio.log('user', shown);
                            }
                        }
                        if (sc.interrupted) {
                            this._flushPlayback();
                        }
                        if (sc.turnComplete) {
                            this.userTurnBreak = true;
                            this.assistantTurnBreak = true;
                            this.activeDirectUserTurnId = null;
                            this.activeDirectAssistantTurnId = null;
                            this.responseDoneCount += 1;
                            if (this.active && (!this.rtPlayer || !this.rtPlayer.isPlaying())) {
                                setStsStatus(this.micMuted ? 'マイクミュート中' : '話してください...', true);
                            }
                        }
                    }
                    const interactionStatus = msg.interactionStatus
                        || (msg.serverContent && msg.serverContent.interactionStatus);
                    if (interactionStatus) {
                        const st = String(interactionStatus).toUpperCase();
                        setStsStatus(st === 'IN_PROGRESS' ? '考え中...' : (this.micMuted ? 'マイクミュート中' : '話してください...'), true);
                        if (st === 'IDLE') {
                            this.activeDirectAssistantTurnId = null;
                            this.assistantTurnBreak = true;
                            this.responseDoneCount += 1;
                        }
                    }
                    const update = msg.sessionResumptionUpdate;
                    if (update && update.resumable && update.newHandle) this.resumeHandle = update.newHandle;
                    if (msg.goAway && !this.goAwayNotified) {
                        this.goAwayNotified = true;
                        showToast('Gemini Liveのセッション上限が近づいています。まもなく自動で終了します。', 'warning', true);
                    }
                    if (msg.error) {
                        this.streamError = (msg.error && msg.error.message) || 'Gemini Live エラー';
                        setStsStatus('エラー', false);
                    }
                }

                _ensureDirectTurn(role, forceNew = false) {
                    const activeId = role === 'user' ? this.activeDirectUserTurnId : this.activeDirectAssistantTurnId;
                    if (!forceNew && activeId && this.liveTurnMap.has(activeId)) {
                        return this.liveTurnMap.get(activeId);
                    }
                    this.directTurnSeq += 1;
                    const id = (role === 'user' ? 'du' : 'da') + this.directTurnSeq;
                    const turn = { id, role, text: '', thought: '' };
                    this.liveTurns.push(turn);
                    this.liveTurnMap.set(id, turn);
                    if (role === 'user') this.activeDirectUserTurnId = id;
                    else this.activeDirectAssistantTurnId = id;
                    return turn;
                }

                _appendDirectAssistant(text) {
                    if (!text) return;
                    const startNew = this.assistantTurnBreak || !this.activeDirectAssistantTurnId;
                    const raw = String(text);
                    if (this.assistantTurnBreak && this.assistantTranscript && !this.assistantTranscript.endsWith('\n')) text = '\n' + text;
                    this.assistantTurnBreak = false;
                    this.assistantTranscript += text;
                    if (!this.directTranscribe && window.LiveChatTranscript && window.LiveChatTranscript.upsertTurn) {
                        const turn = this._ensureDirectTurn('assistant', startNew);
                        turn.text += raw;
                        window.LiveChatTranscript.upsertTurn(turn.id, 'assistant', turn.text);
                    } else if (window.VoiceStudio) {
                        window.VoiceStudio.log('assistant', this.assistantTranscript);
                    }
                }

                _playDirectAudio(data) {
                    this.lastAudioAt = Date.now();
                    const binary = atob(data);
                    const bytes = new Uint8Array(binary.length);
                    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                    // save_sts accepts 25 MB; stop buffering before that so a
                    // long session still saves its transcript and newest audio.
                    if (this.assistantAudioBytes + bytes.length <= 20 * 1024 * 1024) {
                        this.assistantAudioChunks.push(bytes);
                        this.assistantAudioBytes += bytes.length;
                        if (!this.directTranscribe) {
                            const turn = this._ensureDirectTurn('assistant', this.assistantTurnBreak && !this.activeDirectAssistantTurnId);
                            let list = this.directTurnAudioChunks.get(turn.id);
                            if (!list) { list = []; this.directTurnAudioChunks.set(turn.id, list); }
                            list.push(bytes);
                        }
                    }
                    if (!stsOpt('sts-auto-play')) return;
                    if (!this.rtPlayer) {
                        this.rtPlayer = new RealTimeAudioPlayer(this.rateOut || 24000, () => {
                            if (this.active && !this.stopping) {
                                setStsStatus(this.micMuted ? 'マイクミュート中' : '話してください...', true);
                            }
                        });
                        currentRtPlayer = this.rtPlayer;
                    }
                    setStsStatus('再生中...', true);
                    this.rtPlayer.addChunk(data);
                }

                _directClosed(ev) {
                    const ready = this.directReady;
                    this.directReady = null;
                    if (ready) ready(new Error('接続が終了しました'));
                    this.ws = null;
                    if (!this.direct || !this.active || this.saved || this.stopping) return;
                    if (this.resumeHandle && (!this.directExpiresAt || Date.now() < this.directExpiresAt) && this.directResumes < 3) {
                        this.directResumes += 1;
                        setStsStatus('再接続中...', true);
                        this._connectDirect().catch(() => {
                            this.streamError = 'Gemini Live の再接続に失敗しました';
                            this.stop();
                        });
                        return;
                    }
                    if (ev && ev.code && ev.code !== 1000) {
                        this.streamError = 'Gemini Live の接続が終了しました' + (ev.reason ? ': ' + ev.reason : ' (code ' + ev.code + ')');
                    }
                    this.stop();
                }

