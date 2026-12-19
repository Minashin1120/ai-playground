package com.minashin1120.aiplayground

import android.app.Application
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import java.util.Base64
import android.util.Log
import com.minashin1120.aiplayground.data.RealtimeState
import com.minashin1120.aiplayground.data.RealtimeTurn
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicInteger

private const val REALTIME_ROUTING_TAG = "RealtimeAudioRouting"

private val FULL_DUPLEX_REALTIME_MODELS = setOf("gpt-live-1", "gpt-live-1.1", "gpt-live-1.2")

/** Return true for full-duplex live models where user and model speak concurrently. */
internal fun isFullDuplexRealtimeModel(modelId: String): Boolean = modelId.trim() in FULL_DUPLEX_REALTIME_MODELS

/** Upsert a live transcript turn in chronological order by [turnId]. */
internal fun upsertRealtimeTurn(
    turns: List<RealtimeTurn>,
    turnId: String,
    role: String,
    text: String,
): List<RealtimeTurn> {
    if (turnId.isBlank() || text.isBlank()) return turns
    val idx = turns.indexOfFirst { it.id == turnId }
    if (idx >= 0) {
        val current = turns[idx]
        if (current.text == text && current.role == role) return turns
        return turns.toMutableList().apply { this[idx] = current.copy(role = role, text = text) }
    }
    return turns + RealtimeTurn(id = turnId, role = role, text = text)
}

/** Upsert assistant thought text on an existing or newly created turn by [turnId]. */
internal fun upsertRealtimeThought(
    turns: List<RealtimeTurn>,
    turnId: String,
    thought: String,
): List<RealtimeTurn> {
    if (turnId.isBlank() || thought.isBlank()) return turns
    val idx = turns.indexOfFirst { it.id == turnId }
    if (idx >= 0) {
        val current = turns[idx]
        if (current.thought == thought) return turns
        return turns.toMutableList().apply { this[idx] = current.copy(thought = thought) }
    }
    return turns + RealtimeTurn(id = turnId, role = "assistant", thought = thought)
}

/**
 * Manages `MODE_IN_COMMUNICATION`, audio focus, and speakerphone/headset routing during duplex
 * live voice sessions so hardware AEC cancels AI output while keeping audio audible on speaker
 * (or routed to a connected headset/Bluetooth device).
 */
internal class RealtimeVoiceAudioRouter(private val application: Application) {
    private var previousAudioMode: Int? = null
    private var previousSpeakerphoneOn: Boolean? = null
    private var communicationDeviceSet = false
    private var focusRequest: AudioFocusRequest? = null

    fun enter() {
        val audioManager = application.getSystemService(AudioManager::class.java) ?: return
        runCatching {
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAcceptsDelayedFocusGain(false)
                .build()
            audioManager.requestAudioFocus(req)
            focusRequest = req
        }.onFailure {
            Log.w(REALTIME_ROUTING_TAG, "AudioFocus request failed: ${it.message}")
        }
        runCatching {
            if (previousAudioMode == null) previousAudioMode = audioManager.mode
            audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        }.onFailure {
            Log.w(REALTIME_ROUTING_TAG, "Failed to enter MODE_IN_COMMUNICATION: ${it.message}")
        }
        routeCommunicationOutput(audioManager)
    }

    fun restore() {
        val audioManager = application.getSystemService(AudioManager::class.java)
        if (audioManager != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && communicationDeviceSet) {
                runCatching { audioManager.clearCommunicationDevice() }
                communicationDeviceSet = false
            }
            val prevSpeaker = previousSpeakerphoneOn
            if (prevSpeaker != null) {
                previousSpeakerphoneOn = null
                @Suppress("DEPRECATION")
                runCatching { audioManager.isSpeakerphoneOn = prevSpeaker }
            }
            val prevMode = previousAudioMode
            if (prevMode != null) {
                previousAudioMode = null
                runCatching { audioManager.mode = prevMode }
            }
            val req = focusRequest
            if (req != null) {
                focusRequest = null
                runCatching { audioManager.abandonAudioFocusRequest(req) }
            }
        } else {
            previousAudioMode = null
            previousSpeakerphoneOn = null
            communicationDeviceSet = false
            focusRequest = null
        }
    }

    private fun routeCommunicationOutput(audioManager: AudioManager) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching {
                val devices = audioManager.availableCommunicationDevices
                val preferred = devices.firstOrNull { isExternalCommunicationDevice(it.type) }
                    ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
                if (preferred != null) {
                    communicationDeviceSet = audioManager.setCommunicationDevice(preferred)
                    Log.i(REALTIME_ROUTING_TAG, "Communication device set: type=${preferred.type} ok=$communicationDeviceSet")
                }
            }.onFailure {
                Log.w(REALTIME_ROUTING_TAG, "setCommunicationDevice failed: ${it.message}")
            }
        } else {
            runCatching {
                val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
                val hasExternal = outputs.any { isExternalCommunicationDevice(it.type) }
                @Suppress("DEPRECATION")
                if (previousSpeakerphoneOn == null) previousSpeakerphoneOn = audioManager.isSpeakerphoneOn
                @Suppress("DEPRECATION")
                audioManager.isSpeakerphoneOn = !hasExternal
                Log.i(REALTIME_ROUTING_TAG, "Legacy speakerphone routing: speaker=${!hasExternal}")
            }.onFailure {
                Log.w(REALTIME_ROUTING_TAG, "Legacy speakerphone routing failed: ${it.message}")
            }
        }
    }

    private fun isExternalCommunicationDevice(type: Int): Boolean {
        if (type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
            type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
            type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
            type == AudioDeviceInfo.TYPE_USB_HEADSET
        ) {
            return true
        }
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && type == AudioDeviceInfo.TYPE_BLE_HEADSET
    }
}

/**
 * Thread-safe, low-latency streaming AudioTrack playback queue with immediate barge-in flush.
 */
internal class RealtimeAudioPlayback(private val scope: CoroutineScope) {
    private var track: AudioTrack? = null
    private var queue: Channel<Pair<Int, ByteArray>>? = null
    private var job: Job? = null
    private val generation = AtomicInteger(0)
    private val trackLock = Any()
    private val byteLock = Any()
    private var pendingByte: Byte? = null

    fun start(rate: Int, voiceCommunication: Boolean) {
        stop()
        synchronized(byteLock) { pendingByte = null }
        val created = newChatAudioTrack(rate, stereo = false, voiceCommunication = voiceCommunication)
        synchronized(trackLock) { track = created }
        val channel = Channel<Pair<Int, ByteArray>>(Channel.UNLIMITED)
        queue = channel
        job = scope.launch(Dispatchers.IO) {
            for ((gen, bytes) in channel) {
                if (gen != generation.get()) continue
                var offset = 0
                while (offset < bytes.size && currentCoroutineContext().isActive && gen == generation.get()) {
                    val step = (bytes.size - offset).coerceAtMost(1920)
                    val written = synchronized(trackLock) {
                        val activeTrack = track
                        if (activeTrack == null || gen != generation.get()) -1
                        else runCatching {
                            activeTrack.write(bytes, offset, step, AudioTrack.WRITE_BLOCKING)
                        }.getOrDefault(-1)
                    }
                    if (written <= 0) break
                    offset += written
                }
            }
        }
    }

    fun enqueue(bytes: ByteArray) {
        if (bytes.isEmpty()) return
        val aligned = synchronized(byteLock) {
            val prev = pendingByte
            val merged = if (prev != null) {
                ByteArray(bytes.size + 1).also {
                    it[0] = prev
                    System.arraycopy(bytes, 0, it, 1, bytes.size)
                }
            } else {
                bytes
            }
            if (merged.size % 2 == 1) {
                pendingByte = merged.last()
                merged.copyOf(merged.size - 1)
            } else {
                pendingByte = null
                merged
            }
        }
        if (aligned.isEmpty()) return
        queue?.trySend(generation.get() to aligned)
    }

    fun flush() {
        generation.incrementAndGet()
        synchronized(byteLock) { pendingByte = null }
        val channel = queue
        while (channel != null && channel.tryReceive().isSuccess) {
            // Drain queued chunks from the interrupted turn.
        }
        synchronized(trackLock) {
            track?.let { active -> runCatching { active.pause(); active.flush(); active.play() } }
        }
    }

    fun stop() {
        generation.incrementAndGet()
        synchronized(byteLock) { pendingByte = null }
        queue?.close()
        queue = null
        job?.cancel()
        job = null
        synchronized(trackLock) {
            track?.let { active -> runCatching { active.stop(); active.release() } }
            track = null
        }
    }
}

/**
 * Captures mono PCM16 audio without blocking [AudioRecord.read] on network uploads.
 */
internal suspend fun runDecoupledRealtimeCapture(
    application: Application,
    rate: Int,
    voiceCommunication: Boolean,
    isActiveCheck: () -> Boolean,
    isMutedCheck: () -> Boolean,
    onChunk: suspend (ByteArray) -> Unit,
) {
    val capture = if (voiceCommunication) {
        openVoiceCommunicationAudioRecord(application, rate)
    } else {
        openBuiltInAudioRecord(application, rate)
    }
    val uploadQueue = Channel<ByteArray>(capacity = 24, onBufferOverflow = BufferOverflow.DROP_OLDEST)
    try {
        coroutineScope {
            val sender = launch(Dispatchers.IO) {
                val batch = ByteArrayOutputStream()
                for (first in uploadQueue) {
                    batch.reset()
                    batch.write(first)
                    while (batch.size() < 48_000) {
                        val next = uploadQueue.tryReceive().getOrNull() ?: break
                        batch.write(next)
                    }
                    val chunk = batch.toByteArray()
                    if (chunk.isEmpty()) continue
                    if (!isActiveCheck()) break
                    onChunk(chunk)
                }
            }
            try {
                val frameSize = capture.channelCount * 2
                val targetBytes = (rate / 10) * frameSize
                val bufferSize = ((targetBytes.coerceAtLeast(3840) + frameSize - 1) / frameSize) * frameSize
                val buffer = ByteArray(bufferSize.coerceAtLeast(frameSize * 2))
                val carry = ByteArray(frameSize)
                var carryLen = 0
                while (currentCoroutineContext().isActive && isActiveCheck()) {
                    val read = capture.recorder.read(buffer, carryLen, buffer.size - carryLen)
                    if (read > 0) {
                        val total = carryLen + read
                        val aligned = total - (total % frameSize)
                        if (aligned > 0 && !isMutedCheck()) {
                            val mono = downmixPcm16ToMono(buffer, aligned, capture.channelCount)
                            uploadQueue.trySend(mono)
                        }
                        carryLen = total - aligned
                        if (carryLen > 0) {
                            System.arraycopy(buffer, aligned, carry, 0, carryLen)
                            System.arraycopy(carry, 0, buffer, 0, carryLen)
                        }
                    }
                }
            } finally {
                uploadQueue.close()
                sender.cancel()
            }
        }
    } finally {
        capture.release()
    }
}

internal fun isGeminiLiveRealtimeModel(model: String): Boolean =
    model == "gemini-2.5-flash-native-audio-preview-12-2025" ||
        model.startsWith("gemini-3.1-flash-live") ||
        model == "gemini-3.8-live" ||
        model == "gemini-3.8-live-extended-thinking" ||
        model == "gemini-3.5-live-translate-preview" ||
        model == "gemini-3.5-transcribe-live"

internal fun normalizeGeminiLiveTargetLang(value: String): String {
    val key = value.trim().lowercase()
    val aliases = mapOf(
        "zh" to "zh-Hans", "zh-cn" to "zh-Hans", "zh-hans" to "zh-Hans",
        "zh-tw" to "zh-Hant", "zh-hant" to "zh-Hant",
        "pt" to "pt-BR", "pt-br" to "pt-BR", "pt-pt" to "pt-PT",
    )
    aliases[key]?.let { return it }
    return key.split('-', '_').firstOrNull()?.ifBlank { null } ?: "ja"
}

internal fun buildDirectGeminiSavePayload(
    model: String,
    currentRt: RealtimeState,
    threadId: String?,
    directTranscribe: Boolean,
    audioBytes: ByteArray,
    turnAudios: Map<String, ByteArray>,
    audioInMs: Long,
    usageMetadata: JSONObject?,
): JSONObject {
    val turnsJson = if (!directTranscribe && currentRt.turns.isNotEmpty()) {
        JSONArray().apply {
            currentRt.turns.forEach { t ->
                val audio = if (t.role == "assistant") turnAudios[t.id] else null
                if (t.text.isBlank() && t.thought.isBlank() && (audio == null || audio.isEmpty())) return@forEach
                put(JSONObject()
                    .put("role", t.role)
                    .put("text", t.text.trim())
                    .apply {
                        if (t.role == "assistant" && t.thought.isNotBlank()) put("thought", t.thought.trim())
                        if (audio != null && audio.isNotEmpty()) put("audio_base64", Base64.getEncoder().encodeToString(audio))
                    })
            }
        }
    } else null
    return JSONObject()
        .put("model", model)
        .put("user_text", currentRt.userText)
        .put("assistant_text", currentRt.assistantText)
        .put("assistant_thought", currentRt.thoughtText)
        .put("audio_in_ms", audioInMs)
        .apply {
            threadId?.let { put("thread_id", it) }
            if (audioBytes.isNotEmpty()) put("audio_base64", Base64.getEncoder().encodeToString(audioBytes))
            if (turnsJson != null && turnsJson.length() > 0) put("turns", turnsJson)
            usageMetadata?.let { put("usage_metadata", it) }
        }
}
