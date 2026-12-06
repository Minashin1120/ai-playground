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
                constructor(sampleRate = 24000) {
                    const AC = window.AudioContext || window.webkitAudioContext;
                    this.ctx = new AC({ sampleRate });
                    this.nextStartTime = 0;
                    this.bufferDelay = 0.1; // 100ms jitter buffer
                    this.started = false;
                }
                async addChunk(base64Data) {
                    if (!this.ctx) return;
                    const binary = atob(base64Data);
                    const bytes = new Uint8Array(binary.length);
                    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                    const pcm = new Int16Array(bytes.buffer);
                    const float32 = new Float32Array(pcm.length);
                    for (let i = 0; i < pcm.length; i++) float32[i] = pcm[i] / 32768.0;

                    const buffer = this.ctx.createBuffer(1, float32.length, this.ctx.sampleRate);
                    buffer.getChannelData(0).set(float32);

                    if (this.ctx.state === 'suspended') await this.ctx.resume();

                    const source = this.ctx.createBufferSource();
                    source.buffer = buffer;
                    source.connect(this.ctx.destination);

                    if (!this.started) {
                        this.nextStartTime = this.ctx.currentTime + this.bufferDelay;
                        this.started = true;
                    }
                    const startTime = Math.max(this.ctx.currentTime, this.nextStartTime);
                    source.start(startTime);
                    this.nextStartTime = startTime + buffer.duration;
                }
                stop() {
                    if (this.ctx) {
                        this.ctx.close();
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
                        target_lang: ((isGeminiLiveTranslateModel() || model === 'gpt-realtime-translate') && get('sts-target-lang')) ? get('sts-target-lang').value : ''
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
                        setStsStatus('話してください...', true);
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
                                        if (window.LiveChatTranscript) window.LiveChatTranscript.logThought(this.assistantThought);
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
                            if (window.VoiceStudio) window.VoiceStudio.log('user', this.userTranscript);
                        } else if (sc.interimInputTranscription && typeof sc.interimInputTranscription.text === 'string') {
                            this.userInterim = sc.interimInputTranscription.text;
                            const shown = this.userInterim
                                ? (this.userTranscript ? this.userTranscript + '\n' + this.userInterim : this.userInterim)
                                : this.userTranscript;
                            if (window.VoiceStudio) window.VoiceStudio.log('user', shown);
                        }
                        if (sc.interrupted) {
                            this._stopPlayback();
                        }
                        if (sc.turnComplete) {
                            this.userTurnBreak = true;
                            this.assistantTurnBreak = true;
                            this.responseDoneCount += 1;
                        }
                    }
                    const interactionStatus = msg.interactionStatus
                        || (msg.serverContent && msg.serverContent.interactionStatus);
                    if (interactionStatus) {
                        const st = String(interactionStatus).toUpperCase();
                        setStsStatus(st === 'IN_PROGRESS' ? '考え中...' : '話してください...', true);
                        if (st === 'IDLE') this.responseDoneCount += 1;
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

                _appendDirectAssistant(text) {
                    if (!text) return;
                    if (this.assistantTurnBreak && this.assistantTranscript && !this.assistantTranscript.endsWith('\n')) text = '\n' + text;
                    this.assistantTurnBreak = false;
                    this.assistantTranscript += text;
                    if (window.VoiceStudio) window.VoiceStudio.log('assistant', this.assistantTranscript);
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
                    }
                    if (!stsOpt('sts-auto-play')) return;
                    if (!this.rtPlayer) {
                        this.rtPlayer = new RealTimeAudioPlayer(this.rateOut || 24000);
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

