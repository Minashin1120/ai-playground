package com.minashin1120.aiplayground

import android.app.Application
import android.media.AudioManager
import android.media.AudioTrack
import android.util.Base64
import com.minashin1120.aiplayground.data.*
import com.minashin1120.aiplayground.data.backend.ChatBackend
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.URLEncoder
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Web `RealtimeVoiceSession` plus the one-shot `/sts` recorder (`mic-btn` for transcription models):
 * starting and stopping a realtime session, capture and playback of PCM audio, and the `/sts` clip upload.
 * State lives in the view model (`ChatState.realtime`); this class only reads it and reports through `mutable`.
 */
internal class ChatRealtimeSession(
    private val state: StateFlow<ChatState>,
    private val mutable: MutableStateFlow<ChatState>,
    private val scope: CoroutineScope,
    private val application: Application,
    private val api: () -> PlaygroundApi,
    private val backend: () -> ChatBackend,
    private val token: () -> String,
    private val notify: (String) -> Unit,
    private val notifyOffline: (String) -> Boolean,
    private val ensureThread: (() -> Unit) -> Unit,
    private val openThreadId: (String) -> Unit,
    private val loadMessages: suspend (String) -> Unit,
) {
    private var realtimeStreamJob: Job? = null
    private var realtimeCaptureJob: Job? = null
    private var realtimeTrack: AudioTrack? = null
    private var realtimePlaybackQueue: Channel<Pair<Int, ByteArray>>? = null
    private var realtimePlaybackJob: Job? = null
    private val realtimePlaybackGen = AtomicInteger(0)
    private var realtimeVoiceCommunication = false
    private var previousAudioMode: Int? = null

    private val directWsClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
    }
    private var directMode = false
    private var directWs: WebSocket? = null
    private var directSetupJson: JSONObject? = null
    private var directUrl = ""
    private var directToken = ""
    private var directResumeHandle: String? = null
    private var directResumes = 0
    private var directGoAwayNotified = false
    private var directUsageMetadata: JSONObject? = null
    private var directModel = ""
    private var directRateIn = 16000
    private var directRateOut = 24000
    private var directTranscribe = false
    private var directTranscriptionMode = "VERBATIM"
    private var directUserTurnBreak = false
    private var directAssistantTurnBreak = false
    private var directUserCommitted = ""
    private var directUserInterim = ""
    private val directAudioBuffer = ByteArrayOutputStream()
    private var directAudioInBytes = 0L
    private var directReady: CompletableDeferred<Unit>? = null

    fun start(
        modelId: String,
        voice: String = "alloy",
        targetLanguage: String = "ja",
        thinkingLevel: String = "minimal",
        transcriptionMode: String = "VERBATIM",
        customVocabulary: String = "",
        includeThoughts: Boolean = false,
        speed: Float? = null,
        rateIn: Int? = null,
        rateOut: Int? = null,
        autoPlay: Boolean = true,
        reasoningEffort: String? = null,
        textOnly: Boolean = false,
        initialText: String? = null,
    ) {
        if (notifyOffline("オフライン中はRealtimeを開始できません。")) return
        rtAutoPlay = autoPlay
        rtResponseDone = 0
        rtLastAudioAt = 0L
        rtSpeechActive = false
        rtStreamError = null
        if (state.value.realtime.active || modelId.isBlank()) return
        rtStopping = false
        // Web creates the chat before starting so the saved answer stays in this conversation.
        ensureThread {
            mutable.update { it.copy(realtime = RealtimeState(model = modelId, status = "接続中...")) }
            scope.launch {
                try {
                    val directStarted = if (isGeminiLiveModel(modelId)) {
                        tryStartDirect(
                            modelId = modelId,
                            voice = voice,
                            targetLanguage = targetLanguage,
                            thinkingLevel = thinkingLevel,
                            transcriptionMode = transcriptionMode,
                            customVocabulary = customVocabulary,
                            includeThoughts = includeThoughts,
                        )
                    } else {
                        false
                    }
                    val sessionId: String
                    val resolvedRateIn: Int
                    val resolvedRateOut: Int
                    if (directStarted) {
                        sessionId = "direct-${UUID.randomUUID()}"
                        resolvedRateIn = directRateIn
                        resolvedRateOut = directRateOut
                    } else {
                        val started = backend().post("/api/realtime/start", JSONObject()
                            .put("model", modelId)
                            .put("voice", voice)
                            .put("target_lang", targetLanguage.trim().lowercase().take(16).ifBlank { "ja" })
                            .put("thinking_level", thinkingLevel.trim().lowercase().ifBlank { "minimal" })
                            .put("include_thoughts", includeThoughts)
                            .put("transcription_mode", transcriptionMode.trim().uppercase().ifBlank { "VERBATIM" })
                            .put("custom_vocabulary", JSONArray(customVocabulary.split(',', '、', '\n')
                                .map { it.trim() }.filter { it.isNotBlank() }.take(1000)))
                            .apply {
                                speed?.let { put("speed", it.toDouble()) }
                                rateIn?.let { put("rate_in", it) }
                                rateOut?.let { put("rate_out", it) }
                                reasoningEffort?.let { put("reasoning_effort", it) }
                            }, token())
                        sessionId = started.getString("session_id")
                        resolvedRateOut = started.optInt("rate_out", 24000).coerceIn(8000, 48000)
                        resolvedRateIn = started.optInt("rate_in", resolvedRateOut).coerceIn(8000, 48000)
                    }
                    val voiceComm = !isTranscriptionOnlyModel(modelId)
                    realtimeVoiceCommunication = voiceComm
                    if (voiceComm) enterVoiceCommunicationMode()
                    realtimeTrack = newChatAudioTrack(resolvedRateOut, stereo = false, voiceCommunication = voiceComm)
                    startRealtimeAudioPlayback()
                    mutable.update {
                        it.copy(realtime = RealtimeState(
                            active = true,
                            model = modelId,
                            sessionId = sessionId,
                            status = if (textOnly) "ライブ接続中（テキスト/音声）" else "話してください...",
                        ))
                    }
                    if (!textOnly) {
                        realtimeCaptureJob = scope.launch(Dispatchers.IO) {
                            try { captureRealtimeAudio(sessionId, resolvedRateIn, voiceComm) }
                            catch (e: CancellationException) { throw e }
                            catch (e: Exception) {
                                mutable.update { it.copy(realtime = it.realtime.copy(status = "マイクエラー", error = e.message)) }
                                notify("マイクを利用できません: " + (e.message ?: ""))
                            }
                        }
                    }
                    if (!directStarted) {
                        realtimeStreamJob = scope.launch(Dispatchers.IO) {
                            try {
                                api().streamSse("/api/realtime/stream?session_id=${URLEncoder.encode(sessionId, "UTF-8")}", token()) { event ->
                                    handleRealtimeEvent(event, resolvedRateOut)
                                }
                            } catch (e: CancellationException) { throw e }
                            catch (e: Exception) {
                                if (state.value.realtime.sessionId == sessionId && !rtStopping) {
                                    mutable.update { it.copy(realtime = it.realtime.copy(status = "ストリームエラー")) }
                                    notify("リアルタイム接続が切断されました")
                                }
                            }
                        }
                    }
                    if (!initialText.isNullOrBlank()) {
                        sendText(initialText)
                    }
                } catch (e: CancellationException) { throw e }
                catch (e: Exception) {
                    val message = (e as? ApiException)?.payload?.optString("error")?.ifBlank { null } ?: e.message ?: "セッション開始に失敗しました"
                    mutable.update { it.copy(realtime = RealtimeState(status = "接続エラー")) }
                    notify("リアルタイムセッションを開始できませんでした: $message")
                }
            }
        }
    }

    fun sendText(text: String) {
        val clean = text.trim()
        val realtime = state.value.realtime
        if (clean.isEmpty() || !realtime.active || realtime.sessionId.isBlank()) return
        scope.launch {
            try {
                if (directMode) {
                    val ws = directWs ?: throw IOException("リアルタイム接続が切断されています")
                    val payload = JSONObject().put("clientContent", JSONObject()
                        .put("turns", JSONArray().put(JSONObject()
                            .put("role", "user")
                            .put("parts", JSONArray().put(JSONObject().put("text", clean)))))
                        .put("turnComplete", true))
                    if (!ws.send(payload.toString())) throw IOException("テキスト送信に失敗しました")
                    directUserCommitted = if (directUserCommitted.isBlank()) clean else "$directUserCommitted\n$clean"
                    directUserInterim = ""
                    directUserTurnBreak = true
                    mutable.update {
                        it.copy(realtime = it.realtime.copy(userText = directUserCommitted, status = "応答待ち..."))
                    }
                } else {
                    backend().post("/api/realtime/text", JSONObject()
                        .put("session_id", realtime.sessionId)
                        .put("text", clean), token())
                    mutable.update { it.copy(realtime = it.realtime.copy(status = "応答待ち...")) }
                }
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) {
                val message = (e as? ApiException)?.payload?.optString("error")?.ifBlank { null } ?: e.message ?: "テキスト送信に失敗しました"
                notify("テキスト送信に失敗しました: $message")
            }
        }
    }

    fun isCapturing(): Boolean = realtimeCaptureJob?.isActive == true

    fun enableMicCapture(rateIn: Int = 24000) {
        val realtime = state.value.realtime
        if (!realtime.active || realtime.sessionId.isBlank() || isCapturing()) return
        val sid = realtime.sessionId
        val voiceComm = realtimeVoiceCommunication
        realtimeCaptureJob = scope.launch(Dispatchers.IO) {
            try {
                mutable.update { it.copy(realtime = it.realtime.copy(status = "話してください...")) }
                captureRealtimeAudio(sid, rateIn.coerceIn(8000, 48000), voiceComm)
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) {
                mutable.update { it.copy(realtime = it.realtime.copy(status = "マイクエラー", error = e.message)) }
                notify("マイクを利用できません: " + (e.message ?: ""))
            }
        }
    }

    private suspend fun captureRealtimeAudio(sessionId: String, rate: Int, voiceCommunication: Boolean) {
        val capture = if (voiceCommunication) {
            openVoiceCommunicationAudioRecord(application, rate)
        } else {
            openBuiltInAudioRecord(application, rate)
        }
        try {
            val frameSize = capture.channelCount * 2
            val targetBytes = (rate / 5) * capture.channelCount
            val bufferSize = ((targetBytes.coerceAtLeast(4096) + frameSize - 1) / frameSize) * frameSize
            val buffer = ByteArray(bufferSize.coerceAtLeast(frameSize * 2))
            val carry = ByteArray(frameSize)
            var carryLen = 0
            while (currentCoroutineContext().isActive && state.value.realtime.active && state.value.realtime.sessionId == sessionId) {
                val read = capture.recorder.read(buffer, carryLen, buffer.size - carryLen)
                if (read > 0) {
                    val total = carryLen + read
                    val aligned = total - (total % frameSize)
                    if (aligned > 0) {
                        val mono = downmixPcm16ToMono(buffer, aligned, capture.channelCount)
                        if (directMode) {
                            directAudioInBytes += mono.size
                            val payload = JSONObject().put("realtimeInput", JSONObject()
                                .put("audio", JSONObject()
                                    .put("data", Base64.encodeToString(mono, Base64.NO_WRAP))
                                    .put("mimeType", "audio/pcm;rate=$rate")))
                            directWs?.send(payload.toString())
                        } else {
                            api().postBytes(
                                "/api/realtime/audio?session_id=${URLEncoder.encode(sessionId, "UTF-8")}",
                                mono,
                                "audio/pcm",
                                token(),
                            )
                        }
                    }
                    carryLen = total - aligned
                    if (carryLen > 0) {
                        System.arraycopy(buffer, aligned, carry, 0, carryLen)
                        System.arraycopy(carry, 0, buffer, 0, carryLen)
                    }
                }
            }
        } finally {
            capture.release()
        }
    }

    private var rtAutoPlay = true
    private var rtResponseDone = 0
    private var rtLastAudioAt = 0L
    private var rtSpeechActive = false
    private var rtStreamError: String? = null
    private var rtStopping = false

    private fun setRealtimeStatus(text: String) = mutable.update { it.copy(realtime = it.realtime.copy(status = text)) }

    /** Web `RealtimeVoiceSession._handleEvent`. */
    private fun handleRealtimeEvent(event: JSONObject, rateOut: Int) {
        when (event.optString("type")) {
            "status" -> if (event.optString("status") == "ready" && state.value.realtime.active && !rtStopping) setRealtimeStatus("話してください...")
            // Gemini 3.8 Extended Thinking: interaction_status replaces turnComplete for the UI state.
            "interaction_status" -> if (state.value.realtime.active && !rtStopping) {
                setRealtimeStatus(if (event.optString("status") == "IN_PROGRESS") "考え中..." else "話してください...")
            }
            "audio" -> {
                rtLastAudioAt = System.currentTimeMillis()
                if (!rtAutoPlay) return
                val encoded = event.nullableString("data")
                val bytes = runCatching { android.util.Base64.decode(encoded, android.util.Base64.DEFAULT) }.getOrNull() ?: ByteArray(0)
                if (bytes.isNotEmpty()) {
                    enqueueRealtimeAudio(bytes)
                    mutable.update { it.copy(realtime = it.realtime.copy(audioBytes = it.realtime.audioBytes + bytes.size,
                        status = if (rtStopping) it.realtime.status else "再生中...")) }
                }
            }
            "transcript" -> {
                val role = event.optString("role")
                val delta = event.nullableString("delta")
                mutable.update { current -> current.copy(realtime = current.realtime.copy(
                    userText = if (role == "user" && event.optBoolean("cumulative")) delta else if (role == "user") current.realtime.userText + delta else current.realtime.userText,
                    assistantText = if (role == "assistant") current.realtime.assistantText + delta else current.realtime.assistantText,
                    thoughtText = if (role == "thought") current.realtime.thoughtText + delta else current.realtime.thoughtText,
                )) }
            }
            "speech_started" -> {
                rtSpeechActive = true
                flushRealtimeAudio()
                if (!rtStopping) setRealtimeStatus("聞き取り中...")
            }
            "speech_stopped" -> { rtSpeechActive = false; if (!rtStopping) setRealtimeStatus("応答待ち...") }
            "interrupted" -> flushRealtimeAudio()
            "response_done", "turn_complete" -> rtResponseDone += 1
            // Recoverable provider error: the session stays open (Web shows a warning toast).
            "notice" -> event.nullableString("message").takeIf { it.isNotBlank() }?.let { notify("リアルタイム音声: $it") }
            "error" -> {
                rtStreamError = event.nullableString("message").ifBlank { "リアルタイムエラー" }
                mutable.update { it.copy(realtime = it.realtime.copy(status = "エラー", error = rtStreamError)) }
            }
            "final" -> if (state.value.realtime.active && !rtStopping) stop(save = true)
        }
    }

    /**
     * Web `RealtimeVoiceSession.stop` / `_cancel`: saving commits the last audio, waits for the reply (or a
     * quiet moment, up to 20s) and stores the conversation in the chat; cancelling discards it.
     */
    fun stop(save: Boolean) {
        if (stsRecorder != null) { stopOneShotSts(save); return }
        val current = state.value.realtime
        if (!current.active && current.sessionId.isBlank()) return
        if (rtStopping) return
        rtStopping = true
        scope.launch {
            val sid = current.sessionId
            val isDirect = directMode
            realtimeCaptureJob?.cancelAndJoin()
            if (!save) {
                if (isDirect) {
                    closeDirectWebSocket()
                } else {
                    realtimeStreamJob?.cancelAndJoin()
                    if (sid.isNotBlank()) runCatching { backend().post("/api/realtime/cancel", JSONObject().put("session_id", sid), token()) }
                }
                finishRealtime("Canceled", 800)
                return@launch
            }
            setRealtimeStatus("応答を待っています...")
            if (isDirect) {
                runCatching { directWs?.send(JSONObject().put("realtimeInput", JSONObject().put("audioStreamEnd", true)).toString()) }
            } else {
                runCatching { backend().post("/api/realtime/commit", JSONObject().put("session_id", sid), token()) }
            }
            val startedAt = System.currentTimeMillis()
            val before = rtResponseDone
            var lastActivity = rtLastAudioAt
            while (System.currentTimeMillis() - startedAt < 20_000) {
                if (rtResponseDone > before) break
                if (rtLastAudioAt > lastActivity) lastActivity = rtLastAudioAt
                val now = System.currentTimeMillis()
                if (!rtSpeechActive && now - startedAt > 2_000 && now - lastActivity > 2_500) break
                delay(250)
            }
            if (isDirect) {
                closeDirectWebSocket()
            } else {
                realtimeStreamJob?.cancelAndJoin()
            }
            try {
                val reply = if (isDirect) {
                    saveDirectSession()
                } else {
                    backend().post("/api/realtime/save", JSONObject().put("session_id", sid)
                        .apply { state.value.selected?.id?.let { put("thread_id", it) } }, token())
                }
                val error = rtStreamError
                val threadId = reply.optString("thread_id").ifBlank { state.value.selected?.id.orEmpty() }
                if (error != null) {
                    finishRealtime("エラー", 0)
                    notify("リアルタイム会話でエラーが発生しました: $error")
                } else {
                    finishRealtime("保存しました", 1200)
                }
                if (threadId.isNotBlank() && reply.optString("status") != "empty") {
                    if (state.value.selected?.id == threadId) runCatching { loadMessages(threadId) } else openThreadId(threadId)
                }
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) {
                finishRealtime("保存エラー", 0)
                notify("音声会話の保存に失敗しました: " + ((e as? ApiException)?.payload?.optString("error")?.ifBlank { null } ?: e.message ?: ""))
            }
        }
    }

    /** Releases the session and shows [status]; after [resetMillis] the dock returns to "Tap to speak". */
    // region: Web one-shot speech-to-speech (/sts) for transcription models

    private var stsRecorder: BuiltInMonoAacRecorder? = null
    private var stsFile: File? = null
    private var stsRequest: Map<String, String> = emptyMap()
    private var stsAutoPlay = true
    private var stsAutoRestart = false

    /**
     * Web `mic-btn` for models that are not realtime sessions (gpt-transcribe, gpt-live-transcribe,
     * gpt-realtime-whisper, grok-voice-transcribe-2.0-file): records until the next tap, then sends the clip to `/sts`.
     */
    fun startOneShot(modelId: String, fields: Map<String, String>, autoPlay: Boolean, autoRestart: Boolean) {
        if (notifyOffline("オフライン中はRealtimeを開始できません。")) return
        if (stsRecorder != null || state.value.realtime.active) return
        stsRequest = fields + ("model" to modelId)
        stsAutoPlay = autoPlay
        stsAutoRestart = autoRestart
        val app = application
        val file = File(app.cacheDir, "sts_recording.m4a")
        try {
            stsRecorder = BuiltInMonoAacRecorder.start(app, file, sampleRate = 44_100, bitRate = 96_000)
            stsFile = file
        } catch (e: Exception) {
            stsRecorder?.cancel()
            stsRecorder = null
            notify("Microphone access denied or not available.")
            return
        }
        mutable.update { it.copy(realtime = RealtimeState(active = true, model = modelId, status = "Recording... Tap to stop")) }
    }

    private fun stopOneShotSts(save: Boolean) {
        val recorder = stsRecorder ?: return
        stsRecorder = null
        val stopped = if (save) runCatching { recorder.stopAndRelease() }.getOrDefault(false) else {
            recorder.cancel()
            false
        }
        val file = stsFile
        val modelId = stsRequest["model"].orEmpty()
        if (!save || !stopped || file == null || !file.exists() || file.length() == 0L) {
            file?.delete()
            scope.launch { finishRealtime("Canceled", 800) }
            return
        }
        mutable.update { it.copy(realtime = it.realtime.copy(active = false, status = "Sending audio...")) }
        ensureThread {
            scope.launch {
                val threadId = state.value.selected?.id.orEmpty()
                var track: AudioTrack? = null
                var firstAudio = true
                var saved = false
                try {
                    val transcription = modelId == "gpt-transcribe" || modelId == "gpt-live-transcribe" || modelId == "gpt-realtime-whisper" || modelId == "grok-voice-transcribe-2.0-file"
                    mutable.update { it.copy(realtime = it.realtime.copy(status = if (transcription) "Transcribing..." else "Processing audio...")) }
                    val rate = stsRequest["sts_rate_out"]?.toIntOrNull() ?: 24000
                    withContext(Dispatchers.IO) {
                        api().sts(file, stsRequest + ("thread_id" to threadId), token()) { chunk ->
                            chunk.optString("error").takeIf { it.isNotBlank() && !chunk.isNull("error") }?.let { throw IOException(it) }
                            val audio = chunk.optString("audio_delta")
                            if (audio.isNotEmpty() && stsAutoPlay) {
                                if (firstAudio) {
                                    firstAudio = false
                                    mutable.update { it.copy(realtime = it.realtime.copy(status = "Playing response...")) }
                                }
                                val pcm = android.util.Base64.decode(audio, android.util.Base64.DEFAULT)
                                val out = track ?: newChatAudioTrack(rate, stereo = false).also { track = it }
                                out.write(pcm, 0, pcm.size)
                            }
                            chunk.optString("input_delta").takeIf { it.isNotEmpty() }?.let { delta ->
                                mutable.update { it.copy(realtime = it.realtime.copy(userText = it.realtime.userText + delta)) }
                            }
                            chunk.optString("transcript_delta").takeIf { it.isNotEmpty() }?.let { delta ->
                                mutable.update { it.copy(realtime = it.realtime.copy(assistantText = it.realtime.assistantText + delta)) }
                            }
                            if (chunk.optBoolean("final") || chunk.has("audio_url")) saved = true
                        }
                    }
                    if (saved && threadId.isNotBlank()) runCatching { loadMessages(threadId) }
                } catch (e: CancellationException) { throw e }
                catch (e: Exception) {
                    notify("Audio processing error: " + ((e as? ApiException)?.payload?.optString("error")?.ifBlank { null } ?: e.message ?: ""))
                    saved = false
                } finally {
                    file.delete()
                    // stop() lets the written audio finish; release it once that has played.
                    track?.let { played -> runCatching { played.stop() }; scope.launch { delay(1500); runCatching { played.release() } } }
                }
                if (saved && stsAutoRestart && state.value.model == modelId) {
                    mutable.update { it.copy(realtime = RealtimeState(model = modelId, status = "Listening...")) }
                    delay(500)
                    startOneShot(modelId, stsRequest - "model" - "thread_id", stsAutoPlay, stsAutoRestart)
                } else mutable.update { it.copy(realtime = RealtimeState(model = modelId, status = "Tap to speak")) }
            }
        }
    }

    private suspend fun finishRealtime(status: String, resetMillis: Long) {
        closeDirectWebSocket()
        directMode = false
        stopRealtimeAudioPlayback()
        realtimeTrack?.let { track -> runCatching { track.stop(); track.release() } }; realtimeTrack = null
        realtimeVoiceCommunication = false
        restoreAudioMode()
        rtStopping = false
        mutable.update { it.copy(realtime = RealtimeState(status = status)) }
        if (resetMillis > 0) {
            delay(resetMillis)
            mutable.update { if (!it.realtime.active && it.realtime.status == status) it.copy(realtime = RealtimeState()) else it }
        }
    }

    /**
     * Drops the session and playback without saving (Web `_cancel`; BAN screen and sign-out).
     * [except] is the caller's own job during sign-out, exactly as the view model cancelled its jobs before.
     */
    fun release(except: Job? = null) {
        if (realtimeCaptureJob !== except) realtimeCaptureJob?.cancel()
        realtimeCaptureJob = null
        if (realtimeStreamJob !== except) realtimeStreamJob?.cancel()
        realtimeStreamJob = null
        closeDirectWebSocket()
        directMode = false
        stopRealtimeAudioPlayback()
        realtimeTrack?.let { track -> runCatching { track.stop(); track.release() } }; realtimeTrack = null
        realtimeVoiceCommunication = false
        restoreAudioMode()
        stsRecorder?.cancel()
        stsRecorder = null
        stsFile?.delete(); stsFile = null
    }

    private fun isTranscriptionOnlyModel(model: String): Boolean =
        model == "gemini-3.5-transcribe-live" || model == "grok-voice-transcribe-2.0"

    private fun enterVoiceCommunicationMode() {
        val audioManager = application.getSystemService(AudioManager::class.java) ?: return
        runCatching {
            if (previousAudioMode == null) previousAudioMode = audioManager.mode
            audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        }
    }

    private fun restoreAudioMode() {
        val prev = previousAudioMode ?: return
        previousAudioMode = null
        val audioManager = application.getSystemService(AudioManager::class.java) ?: return
        runCatching { audioManager.mode = prev }
    }

    private fun startRealtimeAudioPlayback() {
        stopRealtimeAudioPlayback()
        val channel = Channel<Pair<Int, ByteArray>>(Channel.UNLIMITED)
        realtimePlaybackQueue = channel
        realtimePlaybackJob = scope.launch(Dispatchers.IO) {
            for ((gen, bytes) in channel) {
                if (gen != realtimePlaybackGen.get()) continue
                val track = realtimeTrack ?: continue
                var offset = 0
                while (offset < bytes.size && currentCoroutineContext().isActive && gen == realtimePlaybackGen.get()) {
                    val written = runCatching {
                        track.write(bytes, offset, bytes.size - offset, AudioTrack.WRITE_BLOCKING)
                    }.getOrDefault(-1)
                    if (written <= 0) break
                    offset += written
                }
            }
        }
    }

    private fun enqueueRealtimeAudio(bytes: ByteArray) {
        if (bytes.isEmpty()) return
        realtimePlaybackQueue?.trySend(realtimePlaybackGen.get() to bytes)
    }

    private fun flushRealtimeAudio() {
        realtimePlaybackGen.incrementAndGet()
        val channel = realtimePlaybackQueue
        while (channel != null && channel.tryReceive().isSuccess) {
            // Drain queued chunks from the interrupted turn.
        }
        realtimeTrack?.let { track -> runCatching { track.pause(); track.flush(); track.play() } }
    }

    private fun stopRealtimeAudioPlayback() {
        realtimePlaybackGen.incrementAndGet()
        realtimePlaybackQueue?.close()
        realtimePlaybackQueue = null
        realtimePlaybackJob?.cancel()
        realtimePlaybackJob = null
    }

    // region: Direct Gemini Live WebSocket (ephemeral token)

    private fun isGeminiLiveModel(model: String): Boolean =
        model == "gemini-2.5-flash-native-audio-preview-12-2025" ||
            model.startsWith("gemini-3.1-flash-live") ||
            model == "gemini-3.8-live" ||
            model == "gemini-3.8-live-extended-thinking" ||
            model == "gemini-3.5-live-translate-preview" ||
            model == "gemini-3.5-transcribe-live"

    private fun normalizeGeminiTargetLang(value: String): String {
        val key = value.trim().lowercase()
        val aliases = mapOf(
            "zh" to "zh-Hans", "zh-cn" to "zh-Hans", "zh-hans" to "zh-Hans",
            "zh-tw" to "zh-Hant", "zh-hant" to "zh-Hant",
            "pt" to "pt-BR", "pt-br" to "pt-BR", "pt-pt" to "pt-PT",
        )
        aliases[key]?.let { return it }
        return key.split('-', '_').firstOrNull()?.ifBlank { null } ?: "ja"
    }

    private suspend fun tryStartDirect(
        modelId: String,
        voice: String,
        targetLanguage: String,
        thinkingLevel: String,
        transcriptionMode: String,
        customVocabulary: String,
        includeThoughts: Boolean,
    ): Boolean {
        closeDirectWebSocket()
        directMode = false
        directModel = modelId
        directTranscribe = modelId == "gemini-3.5-transcribe-live"
        directTranscriptionMode = transcriptionMode.trim().uppercase().ifBlank { "VERBATIM" }
        directResumeHandle = null
        directResumes = 0
        directGoAwayNotified = false
        directUsageMetadata = null
        directUserTurnBreak = false
        directAssistantTurnBreak = false
        directUserCommitted = ""
        directUserInterim = ""
        directAudioInBytes = 0L
        synchronized(directAudioBuffer) { directAudioBuffer.reset() }

        val vocab = customVocabulary.split(',', '、', '\n').map { it.trim() }.filter { it.isNotBlank() }.take(1000)
        val reqBody = JSONObject().put("model", modelId).apply {
            if (directTranscribe) {
                put("transcription_mode", directTranscriptionMode)
                put("custom_vocabulary", JSONArray(vocab))
            } else {
                put("voice", voice)
                put("thinking_level", thinkingLevel.trim().lowercase().ifBlank { "minimal" })
                put("include_thoughts", includeThoughts)
                put("target_lang", targetLanguage.trim().lowercase().take(16).ifBlank { "ja" })
            }
        }
        val info = runCatching { backend().post("/api/gemini/session", reqBody, token()) }.getOrNull() ?: return false
        if (!info.optBoolean("direct") || info.optString("token").isBlank() || info.optString("url").isBlank()) {
            return false
        }
        directUrl = info.getString("url")
        directToken = info.getString("token")
        directRateIn = info.optInt("rate_in", 16000).coerceIn(8000, 48000)
        directRateOut = info.optInt("rate_out", 24000).coerceIn(8000, 48000)
        directSetupJson = buildDirectSetup(modelId, voice, targetLanguage, thinkingLevel, includeThoughts, vocab)

        return try {
            connectDirectWebSocket()
            directMode = true
            true
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            closeDirectWebSocket()
            directMode = false
            directSetupJson = null
            false
        }
    }

    private fun buildDirectSetup(
        modelId: String,
        voice: String,
        targetLanguage: String,
        thinkingLevel: String,
        includeThoughts: Boolean,
        vocab: List<String>,
    ): JSONObject {
        val isTranslate = modelId == "gemini-3.5-live-translate-preview"
        val isThinking = modelId == "gemini-3.1-flash-live-preview" || modelId == "gemini-3.8-live-extended-thinking"
        val generationConfig = JSONObject().put(
            "responseModalities",
            JSONArray().put(if (directTranscribe) "TEXT" else "AUDIO"),
        )
        val setup = JSONObject()
            .put("model", "models/$modelId")
            .put("generationConfig", generationConfig)
            .put("sessionResumption", JSONObject())
        if (directTranscribe) {
            val inputTr = JSONObject()
                .put("mode", directTranscriptionMode)
                .put("languageCodes", JSONArray())
            if (vocab.isNotEmpty()) inputTr.put("customVocabulary", JSONArray(vocab))
            setup.put("inputAudioTranscription", inputTr)
        } else {
            setup.put("inputAudioTranscription", JSONObject())
            setup.put("outputAudioTranscription", JSONObject())
            if (isTranslate) {
                generationConfig.put(
                    "translationConfig",
                    JSONObject()
                        .put("targetLanguageCode", normalizeGeminiTargetLang(targetLanguage))
                        .put("echoTargetLanguage", false),
                )
            } else if (voice.isNotBlank()) {
                generationConfig.put(
                    "speechConfig",
                    JSONObject().put(
                        "voiceConfig",
                        JSONObject().put("prebuiltVoiceConfig", JSONObject().put("voiceName", voice)),
                    ),
                )
            }
            val cleanThinking = thinkingLevel.trim().lowercase()
            if (isThinking && cleanThinking.isNotBlank()) {
                generationConfig.put(
                    "thinkingConfig",
                    JSONObject()
                        .put("thinkingLevel", cleanThinking)
                        .put("includeThoughts", includeThoughts),
                )
            }
        }
        return JSONObject().put("setup", setup)
    }

    private suspend fun connectDirectWebSocket() {
        val ready = CompletableDeferred<Unit>()
        directReady = ready
        val wsUrl = "$directUrl?access_token=${URLEncoder.encode(directToken, "UTF-8")}"
        val request = Request.Builder().url(wsUrl).build()
        val socket = directWsClient.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                if (directWs !== webSocket) return
                val baseSetup = directSetupJson ?: return
                val msg = JSONObject(baseSetup.toString())
                directResumeHandle?.let { handle ->
                    msg.optJSONObject("setup")?.put("sessionResumption", JSONObject().put("handle", handle))
                }
                if (!webSocket.send(msg.toString())) {
                    ready.completeExceptionally(IOException("セットアップ送信に失敗しました"))
                }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (directWs === webSocket) handleDirectMessage(text)
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                if (directWs === webSocket) handleDirectMessage(bytes.utf8())
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                if (directWs !== webSocket) return
                ready.completeExceptionally(t)
                if (directMode && state.value.realtime.active && !rtStopping) {
                    rtStreamError = t.message ?: "Gemini Live 接続エラー"
                    mutable.update { it.copy(realtime = it.realtime.copy(status = "ストリームエラー", error = rtStreamError)) }
                    notify("リアルタイム接続が切断されました")
                }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                if (directWs !== webSocket) return
                ready.completeExceptionally(IOException("接続が終了しました"))
                directWs = null
                if (!directMode || !state.value.realtime.active || rtStopping) return
                val handle = directResumeHandle
                if (handle != null && directResumes < 3) {
                    directResumes += 1
                    setRealtimeStatus("再接続中...")
                    scope.launch(Dispatchers.IO) {
                        runCatching { connectDirectWebSocket() }.onFailure {
                            rtStreamError = "Gemini Live の再接続に失敗しました"
                            stop(save = true)
                        }
                    }
                    return
                }
                if (code != 1000) {
                    rtStreamError = "Gemini Live の接続が終了しました" + if (reason.isNotBlank()) ": $reason" else " (code $code)"
                }
                stop(save = true)
            }
        })
        directWs = socket
        withTimeout(12_000) { ready.await() }
    }

    private fun handleDirectMessage(raw: String) {
        val msg = runCatching { JSONObject(raw) }.getOrNull() ?: return
        if (msg.has("setupComplete")) {
            directReady?.complete(Unit)
            directReady = null
            if (state.value.realtime.active && !rtStopping) setRealtimeStatus("話してください...")
        }
        (msg.optJSONObject("usageMetadata") ?: msg.optJSONObject("usage_metadata"))?.let {
            directUsageMetadata = it
        }
        msg.optJSONObject("serverContent")?.let { sc ->
            sc.optJSONObject("modelTurn")?.optJSONArray("parts")?.let { parts ->
                for (i in 0 until parts.length()) {
                    val p = parts.optJSONObject(i) ?: continue
                    val inlineData = p.optJSONObject("inlineData")?.nullableString("data").orEmpty()
                    if (inlineData.isNotBlank()) playDirectAudio(inlineData)
                    val text = p.nullableString("text")
                    if (text.isNotEmpty()) {
                        if (p.optBoolean("thought")) {
                            mutable.update { it.copy(realtime = it.realtime.copy(thoughtText = it.realtime.thoughtText + text)) }
                        } else if (!directTranscribe) {
                            appendDirectAssistant(text)
                        }
                    }
                }
            }
            sc.optJSONObject("outputTranscription")?.nullableString("text")?.takeIf { it.isNotEmpty() }?.let {
                appendDirectAssistant(it)
            }
            val inputText = sc.optJSONObject("inputTranscription")?.nullableString("text").orEmpty()
            val interimObj = sc.optJSONObject("interimInputTranscription")
            if (inputText.isNotEmpty()) {
                val smart = directTranscribe && directTranscriptionMode == "SMART"
                directUserCommitted = if (smart) {
                    inputText
                } else {
                    directUserCommitted + (if (directUserTurnBreak && directUserCommitted.isNotEmpty()) "\n" else "") + inputText
                }
                directUserInterim = ""
                directUserTurnBreak = false
                refreshDirectUserText()
            } else if (interimObj != null && interimObj.has("text")) {
                directUserInterim = interimObj.nullableString("text")
                refreshDirectUserText()
            }
            if (sc.optBoolean("turnComplete")) {
                directUserTurnBreak = true
                directAssistantTurnBreak = true
                rtResponseDone += 1
            }
            if (sc.optBoolean("interrupted")) {
                flushRealtimeAudio()
            }
        }
        val interactionStatus = msg.nullableString("interactionStatus")
            .ifBlank { msg.optJSONObject("serverContent")?.nullableString("interactionStatus").orEmpty() }
        if (interactionStatus.isNotBlank() && state.value.realtime.active && !rtStopping) {
            val upper = interactionStatus.uppercase()
            setRealtimeStatus(if (upper == "IN_PROGRESS") "考え中..." else "話してください...")
            if (upper == "IDLE") rtResponseDone += 1
        }
        msg.optJSONObject("sessionResumptionUpdate")?.let { update ->
            val handle = update.nullableString("newHandle")
            if (update.optBoolean("resumable") && handle.isNotBlank()) directResumeHandle = handle
        }
        if (msg.has("goAway") && !directGoAwayNotified) {
            directGoAwayNotified = true
            notify("Gemini Liveのセッション上限が近づいています。まもなく自動で終了します。")
        }
        msg.optJSONObject("error")?.let { err ->
            rtStreamError = err.nullableString("message").ifBlank { "Gemini Live エラー" }
            mutable.update { it.copy(realtime = it.realtime.copy(status = "エラー", error = rtStreamError)) }
        }
    }

    private fun refreshDirectUserText() {
        val shown = when {
            directUserInterim.isBlank() -> directUserCommitted
            directUserCommitted.isBlank() -> directUserInterim
            directUserCommitted.endsWith('\n') -> directUserCommitted + directUserInterim
            else -> "$directUserCommitted\n$directUserInterim"
        }
        mutable.update { current ->
            current.copy(realtime = current.realtime.copy(userText = shown))
        }
    }

    private fun appendDirectAssistant(rawText: String) {
        if (rawText.isEmpty()) return
        mutable.update { current ->
            val prev = current.realtime.assistantText
            val prefix = if (directAssistantTurnBreak && prev.isNotEmpty() && !prev.endsWith('\n')) "\n" else ""
            directAssistantTurnBreak = false
            current.copy(realtime = current.realtime.copy(assistantText = prev + prefix + rawText))
        }
    }

    private fun playDirectAudio(encoded: String) {
        rtLastAudioAt = System.currentTimeMillis()
        val bytes = runCatching { Base64.decode(encoded, Base64.DEFAULT) }.getOrNull() ?: return
        if (bytes.isEmpty()) return
        synchronized(directAudioBuffer) {
            if (directAudioBuffer.size() + bytes.size <= 20 * 1024 * 1024) {
                directAudioBuffer.write(bytes)
            }
        }
        if (!rtAutoPlay) return
        enqueueRealtimeAudio(bytes)
        mutable.update {
            it.copy(realtime = it.realtime.copy(
                audioBytes = it.realtime.audioBytes + bytes.size,
                status = if (rtStopping) it.realtime.status else "再生中...",
            ))
        }
    }

    private fun closeDirectWebSocket() {
        val ws = directWs
        directWs = null
        runCatching { ws?.close(1000, "closed") }
        directReady?.cancel()
        directReady = null
    }

    private suspend fun saveDirectSession(): JSONObject {
        val currentRt = state.value.realtime
        val audioBytes = synchronized(directAudioBuffer) {
            directAudioBuffer.toByteArray().also { directAudioBuffer.reset() }
        }
        val audioInMs = if (directRateIn > 0) (directAudioInBytes * 1000L / (directRateIn * 2L)) else 0L
        val payload = JSONObject()
            .put("model", directModel)
            .put("user_text", currentRt.userText)
            .put("assistant_text", currentRt.assistantText)
            .put("assistant_thought", currentRt.thoughtText)
            .put("audio_in_ms", audioInMs)
            .apply {
                state.value.selected?.id?.let { put("thread_id", it) }
                if (audioBytes.isNotEmpty()) put("audio_base64", Base64.encodeToString(audioBytes, Base64.NO_WRAP))
                directUsageMetadata?.let { put("usage_metadata", it) }
            }
        return backend().post("/api/gemini/save_sts", payload, token())
    }

    // endregion
}
