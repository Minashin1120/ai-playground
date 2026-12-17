package com.minashin1120.aiplayground

import android.app.Application
import android.media.AudioTrack
import android.util.Base64
import com.minashin1120.aiplayground.data.*
import com.minashin1120.aiplayground.data.backend.ChatBackend
import kotlinx.coroutines.*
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
    private val playback = RealtimeAudioPlayback(scope)
    private var playbackIdleJob: Job? = null
    private val realtimeAudioGen = AtomicInteger(0)
    private var realtimeVoiceCommunication = false
    private val voiceRouter = RealtimeVoiceAudioRouter(application)
    private var activeRateIn = 24000
    private var activeFullDuplex = false
    private var activeLiveMode = "conversation"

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
    private val directTurnAudioBuffers = LinkedHashMap<String, ByteArrayOutputStream>()
    private var directTurnSeq = 0
    private var activeDirectUserTurnId: String? = null
    private var activeDirectAssistantTurnId: String? = null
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
        liveMode: String = "conversation",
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
                    val directStarted = if (isGeminiLiveRealtimeModel(modelId)) {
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
                    var serverFullDuplex = isFullDuplexRealtimeModel(modelId)
                    var serverLiveMode = if (serverFullDuplex && liveMode == "translate") "translate" else "conversation"
                    if (directStarted) {
                        sessionId = "direct-${UUID.randomUUID()}"
                        resolvedRateIn = directRateIn
                        resolvedRateOut = directRateOut
                    } else {
                        val started = backend().post("/api/realtime/start", JSONObject()
                            .put("model", modelId)
                            .put("voice", voice)
                            .put("target_lang", targetLanguage.trim().take(16).ifBlank { "ja" })
                            .put("thinking_level", thinkingLevel.trim().lowercase().ifBlank { "minimal" })
                            .put("include_thoughts", includeThoughts)
                            .put("transcription_mode", transcriptionMode.trim().uppercase().ifBlank { "VERBATIM" })
                            .put("custom_vocabulary", JSONArray(customVocabulary.split(',', '、', '\n')
                                .map { it.trim() }.filter { it.isNotBlank() }.take(1000)))
                            .apply {
                                state.value.selected?.id?.takeIf { it.isNotBlank() }?.let { put("thread_id", it) }
                                if (serverFullDuplex) put("live_mode", serverLiveMode)
                                speed?.let { put("speed", it.toDouble()) }
                                rateIn?.let { put("rate_in", it) }
                                rateOut?.let { put("rate_out", it) }
                                reasoningEffort?.let { put("reasoning_effort", it) }
                            }, token())
                        sessionId = started.getString("session_id")
                        resolvedRateOut = started.optInt("rate_out", 24000).coerceIn(8000, 48000)
                        resolvedRateIn = started.optInt("rate_in", resolvedRateOut).coerceIn(8000, 48000)
                        if (started.has("full_duplex")) serverFullDuplex = started.optBoolean("full_duplex", serverFullDuplex)
                        val returnedMode = started.optString("live_mode").trim().lowercase()
                        if (returnedMode == "translate" || returnedMode == "conversation") serverLiveMode = returnedMode
                    }
                    activeRateIn = resolvedRateIn
                    activeFullDuplex = serverFullDuplex
                    activeLiveMode = serverLiveMode
                    realtimeAudioGen.set(0)
                    synchronized(directTurnAudioBuffers) { directTurnAudioBuffers.clear() }
                    directTurnSeq = 0
                    activeDirectUserTurnId = null
                    activeDirectAssistantTurnId = null
                    val voiceComm = !isTranscriptionOnlyModel(modelId)
                    realtimeVoiceCommunication = voiceComm
                    if (voiceComm) voiceRouter.enter()
                    playback.start(resolvedRateOut, voiceCommunication = voiceComm)
                    mutable.update {
                        it.copy(realtime = RealtimeState(
                            active = true,
                            model = modelId,
                            sessionId = sessionId,
                            fullDuplex = serverFullDuplex,
                            liveMode = serverLiveMode,
                            status = if (textOnly) "ライブ接続中（テキスト/音声）" else readyStatusLabel(muted = false),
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
                    val textTurnId = if (!directTranscribe) {
                        activeDirectUserTurnId = null
                        nextDirectTurnId("du")
                    } else null
                    mutable.update { current ->
                        val nextTurns = if (textTurnId != null) {
                            upsertRealtimeTurn(current.realtime.turns, textTurnId, "user", clean)
                        } else current.realtime.turns
                        current.copy(realtime = current.realtime.copy(
                            userText = directUserCommitted,
                            turns = nextTurns,
                            status = "応答待ち...",
                        ))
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

    private fun readyStatusLabel(muted: Boolean = state.value.realtime.micMuted): String = when {
        muted -> "マイクミュート中"
        activeFullDuplex && activeLiveMode == "translate" -> "同時通訳中（話しながら翻訳します）"
        activeFullDuplex -> "会話中（聞きながら話せます）"
        else -> "話してください..."
    }

    fun toggleMicMute() {
        val current = state.value.realtime
        if (!current.active) return
        val nextMuted = !current.micMuted
        mutable.update {
            it.copy(realtime = it.realtime.copy(
                micMuted = nextMuted,
                status = if (rtStopping) it.realtime.status else readyStatusLabel(nextMuted),
            ))
        }
        if (!directMode && current.sessionId.isNotBlank() && activeFullDuplex) {
            val sid = current.sessionId
            scope.launch(Dispatchers.IO) {
                runCatching {
                    backend().post(
                        "/api/realtime/mute",
                        JSONObject().put("session_id", sid).put("muted", nextMuted),
                        token(),
                    )
                }
            }
        }
    }

    fun enableMicCapture(rateIn: Int = activeRateIn) {
        val realtime = state.value.realtime
        if (!realtime.active || realtime.sessionId.isBlank() || isCapturing()) return
        val sid = realtime.sessionId
        val voiceComm = realtimeVoiceCommunication
        val targetRate = rateIn.coerceIn(8000, 48000)
        realtimeCaptureJob = scope.launch(Dispatchers.IO) {
            try {
                mutable.update { it.copy(realtime = it.realtime.copy(status = readyStatusLabel())) }
                captureRealtimeAudio(sid, targetRate, voiceComm)
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) {
                mutable.update { it.copy(realtime = it.realtime.copy(status = "マイクエラー", error = e.message)) }
                notify("マイクを利用できません: " + (e.message ?: ""))
            }
        }
    }

    private suspend fun captureRealtimeAudio(sessionId: String, rate: Int, voiceCommunication: Boolean) {
        runDecoupledRealtimeCapture(
            application = application,
            rate = rate,
            voiceCommunication = voiceCommunication,
            isActiveCheck = { state.value.realtime.active && state.value.realtime.sessionId == sessionId },
            isMutedCheck = { state.value.realtime.micMuted },
        ) { chunk ->
            if (directMode) {
                directAudioInBytes += chunk.size
                val payload = JSONObject().put("realtimeInput", JSONObject()
                    .put("audio", JSONObject()
                        .put("data", Base64.encodeToString(chunk, Base64.NO_WRAP))
                        .put("mimeType", "audio/pcm;rate=$rate")))
                directWs?.send(payload.toString())
            } else {
                runCatching {
                    api().postBytes(
                        "/api/realtime/audio?session_id=${URLEncoder.encode(sessionId, "UTF-8")}",
                        chunk,
                        "audio/pcm",
                        token(),
                    )
                }
            }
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
            "status" -> if (state.value.realtime.active && !rtStopping) {
                when (event.optString("status")) {
                    "ready" -> setRealtimeStatus(readyStatusLabel())
                    "muted" -> setRealtimeStatus("マイクミュート中")
                    "paused" -> setRealtimeStatus("待機中...")
                }
            }
            // Gemini 3.8 Extended Thinking: interaction_status replaces turnComplete for the UI state.
            "interaction_status" -> if (state.value.realtime.active && !rtStopping) {
                setRealtimeStatus(if (event.optString("status") == "IN_PROGRESS") "考え中..." else readyStatusLabel())
            }
            "audio" -> {
                if (event.has("gen") && event.optInt("gen") < realtimeAudioGen.get()) return
                rtLastAudioAt = System.currentTimeMillis()
                if (!rtAutoPlay) return
                val encoded = event.nullableString("data")
                val bytes = runCatching { android.util.Base64.decode(encoded, android.util.Base64.DEFAULT) }.getOrNull() ?: ByteArray(0)
                if (bytes.isNotEmpty()) {
                    playback.enqueue(bytes)
                    mutable.update { it.copy(realtime = it.realtime.copy(audioBytes = it.realtime.audioBytes + bytes.size,
                        status = if (rtStopping) it.realtime.status
                        else if (activeFullDuplex && activeLiveMode == "translate") "同時通訳中（翻訳音声を再生中）"
                        else if (activeFullDuplex) "応答中（同時発話可）"
                        else "再生中...")) }
                    schedulePlaybackIdleReset()
                }
            }
            "transcript" -> {
                val role = event.optString("role")
                val delta = event.nullableString("delta")
                val turnId = event.nullableString("turn_id")
                val turnText = event.nullableString("turn_text")
                val turnThought = event.nullableString("turn_thought")
                mutable.update { current ->
                    val nextTurns = when {
                        turnId.isBlank() -> current.realtime.turns
                        role == "user" -> upsertRealtimeTurn(current.realtime.turns, turnId, "user", turnText.ifBlank { delta })
                        role == "assistant" -> upsertRealtimeTurn(current.realtime.turns, turnId, "assistant", turnText.ifBlank { delta })
                        role == "thought" -> upsertRealtimeThought(current.realtime.turns, turnId, turnThought.ifBlank { delta })
                        else -> current.realtime.turns
                    }
                    current.copy(realtime = current.realtime.copy(
                        userText = if (role == "user" && event.optBoolean("cumulative")) delta else if (role == "user") current.realtime.userText + delta else current.realtime.userText,
                        assistantText = if (role == "assistant") current.realtime.assistantText + delta else current.realtime.assistantText,
                        thoughtText = if (role == "thought") current.realtime.thoughtText + delta else current.realtime.thoughtText,
                        turns = nextTurns,
                    ))
                }
            }
            "speech_started" -> {
                rtSpeechActive = true
                bumpAudioGen(event.optInt("gen", 0))
                playback.flush()
                if (!rtStopping) setRealtimeStatus("聞き取り中...")
            }
            "speech_stopped" -> { rtSpeechActive = false; if (!rtStopping) setRealtimeStatus("応答待ち...") }
            "interrupted" -> {
                bumpAudioGen(event.optInt("gen", 0))
                playback.flush()
            }
            "response_done", "turn_complete" -> {
                rtResponseDone += 1
                schedulePlaybackIdleReset()
            }
            // Recoverable provider error: the session stays open (Web shows a warning toast).
            "notice" -> event.nullableString("message").takeIf { it.isNotBlank() }?.let { notify("リアルタイム音声: $it") }
            "error" -> {
                rtStreamError = event.nullableString("message").ifBlank { "リアルタイムエラー" }
                mutable.update { it.copy(realtime = it.realtime.copy(status = "エラー", error = rtStreamError)) }
            }
            "final" -> if (state.value.realtime.active && !rtStopping) stop(save = true)
        }
    }

    private fun bumpAudioGen(serverGen: Int) {
        realtimeAudioGen.updateAndGet { current -> maxOf(current + 1, serverGen) }
    }

    private fun schedulePlaybackIdleReset() {
        playbackIdleJob?.cancel()
        playbackIdleJob = scope.launch {
            delay(450)
            if (state.value.realtime.active && !rtStopping && System.currentTimeMillis() - rtLastAudioAt >= 400) {
                setRealtimeStatus(readyStatusLabel())
            }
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
        playbackIdleJob?.cancel(); playbackIdleJob = null
        playback.stop()
        realtimeVoiceCommunication = false
        activeFullDuplex = false
        activeLiveMode = "conversation"
        voiceRouter.restore()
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
        playbackIdleJob?.cancel(); playbackIdleJob = null
        playback.stop()
        realtimeVoiceCommunication = false
        activeFullDuplex = false
        activeLiveMode = "conversation"
        voiceRouter.restore()
        stsRecorder?.cancel()
        stsRecorder = null
        stsFile?.delete(); stsFile = null
    }

    private fun isTranscriptionOnlyModel(model: String): Boolean =
        model == "gemini-3.5-transcribe-live" || model == "grok-voice-transcribe-2.0"

    // region: Direct Gemini Live WebSocket (ephemeral token)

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
                        .put("targetLanguageCode", normalizeGeminiLiveTargetLang(targetLanguage))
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
                            val turnId = if (!directTranscribe) ensureDirectAssistantTurnId() else null
                            mutable.update { current ->
                                val nextTurns = if (turnId != null) {
                                    val prev = current.realtime.turns.firstOrNull { it.id == turnId }?.thought.orEmpty()
                                    upsertRealtimeThought(current.realtime.turns, turnId, prev + text)
                                } else current.realtime.turns
                                current.copy(realtime = current.realtime.copy(
                                    thoughtText = current.realtime.thoughtText + text,
                                    turns = nextTurns,
                                ))
                            }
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
                if (!directTranscribe) {
                    val turnId = ensureDirectUserTurnId()
                    mutable.update { current ->
                        val prev = current.realtime.turns.firstOrNull { it.id == turnId }?.text.orEmpty()
                        current.copy(realtime = current.realtime.copy(
                            userText = directUserCommitted,
                            turns = upsertRealtimeTurn(current.realtime.turns, turnId, "user", prev + inputText),
                        ))
                    }
                } else {
                    refreshDirectUserText()
                }
            } else if (interimObj != null && interimObj.has("text")) {
                directUserInterim = interimObj.nullableString("text")
                if (!directTranscribe && directUserInterim.isNotBlank()) {
                    val turnId = ensureDirectUserTurnId()
                    mutable.update { current ->
                        val prev = current.realtime.turns.firstOrNull { it.id == turnId }?.text.orEmpty()
                        val merged = if (prev.isBlank()) directUserInterim else "$prev $directUserInterim"
                        current.copy(realtime = current.realtime.copy(
                            turns = upsertRealtimeTurn(current.realtime.turns, turnId, "user", merged),
                        ))
                    }
                }
                refreshDirectUserText()
            }
            if (sc.optBoolean("turnComplete")) {
                directUserTurnBreak = true
                directAssistantTurnBreak = true
                activeDirectUserTurnId = null
                activeDirectAssistantTurnId = null
                rtResponseDone += 1
                schedulePlaybackIdleReset()
            }
            if (sc.optBoolean("interrupted")) {
                playback.flush()
            }
        }
        val interactionStatus = msg.nullableString("interactionStatus")
            .ifBlank { msg.optJSONObject("serverContent")?.nullableString("interactionStatus").orEmpty() }
        if (interactionStatus.isNotBlank() && state.value.realtime.active && !rtStopping) {
            val upper = interactionStatus.uppercase()
            setRealtimeStatus(if (upper == "IN_PROGRESS") "考え中..." else readyStatusLabel())
            if (upper == "IDLE") {
                activeDirectAssistantTurnId = null
                directAssistantTurnBreak = true
                rtResponseDone += 1
            }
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

    private fun nextDirectTurnId(prefix: String): String {
        directTurnSeq += 1
        return "$prefix$directTurnSeq"
    }

    private fun ensureDirectUserTurnId(): String =
        activeDirectUserTurnId ?: nextDirectTurnId("du").also { activeDirectUserTurnId = it }

    private fun ensureDirectAssistantTurnId(forceNew: Boolean = false): String {
        if (!forceNew) activeDirectAssistantTurnId?.let { return it }
        return nextDirectTurnId("da").also { activeDirectAssistantTurnId = it }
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
        val startNew = directAssistantTurnBreak || activeDirectAssistantTurnId == null
        val turnId = if (!directTranscribe) ensureDirectAssistantTurnId(startNew) else null
        mutable.update { current ->
            val prev = current.realtime.assistantText
            val prefix = if (directAssistantTurnBreak && prev.isNotEmpty() && !prev.endsWith('\n')) "\n" else ""
            directAssistantTurnBreak = false
            val nextTurns = if (turnId != null) {
                val prevTurnText = current.realtime.turns.firstOrNull { it.id == turnId }?.text.orEmpty()
                upsertRealtimeTurn(current.realtime.turns, turnId, "assistant", prevTurnText + rawText)
            } else current.realtime.turns
            current.copy(realtime = current.realtime.copy(assistantText = prev + prefix + rawText, turns = nextTurns))
        }
    }

    private fun playDirectAudio(encoded: String) {
        rtLastAudioAt = System.currentTimeMillis()
        val bytes = runCatching { Base64.decode(encoded, Base64.DEFAULT) }.getOrNull() ?: return
        if (bytes.isEmpty()) return
        val turnId = if (!directTranscribe) ensureDirectAssistantTurnId(directAssistantTurnBreak && activeDirectAssistantTurnId == null) else null
        synchronized(directAudioBuffer) {
            if (directAudioBuffer.size() + bytes.size <= 20 * 1024 * 1024) {
                directAudioBuffer.write(bytes)
                if (turnId != null) {
                    synchronized(directTurnAudioBuffers) {
                        directTurnAudioBuffers.getOrPut(turnId) { ByteArrayOutputStream() }.write(bytes)
                    }
                }
            }
        }
        if (!rtAutoPlay) return
        playback.enqueue(bytes)
        mutable.update {
            it.copy(realtime = it.realtime.copy(
                audioBytes = it.realtime.audioBytes + bytes.size,
                status = if (rtStopping) it.realtime.status else "再生中...",
            ))
        }
        schedulePlaybackIdleReset()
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
        val turnAudios = synchronized(directTurnAudioBuffers) {
            directTurnAudioBuffers.mapValues { it.value.toByteArray() }.also { directTurnAudioBuffers.clear() }
        }
        val audioInMs = if (directRateIn > 0) (directAudioInBytes * 1000L / (directRateIn * 2L)) else 0L
        val payload = buildDirectGeminiSavePayload(
            model = directModel,
            currentRt = currentRt,
            threadId = state.value.selected?.id,
            directTranscribe = directTranscribe,
            audioBytes = audioBytes,
            turnAudios = turnAudios,
            audioInMs = audioInMs,
            usageMetadata = directUsageMetadata,
        )
        return backend().post("/api/gemini/save_sts", payload, token())
    }

    // endregion
}
