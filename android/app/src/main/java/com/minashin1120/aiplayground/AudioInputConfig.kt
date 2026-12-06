package com.minashin1120.aiplayground

import android.annotation.SuppressLint
import android.app.Application
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.media.MediaRecorder
import android.media.MicrophoneDirection
import android.media.MicrophoneInfo
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.util.Log
import java.io.File
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

private const val AUDIO_INPUT_TAG = "AudioInputConfig"
private const val MAX_AUDIO_RECORD_CHANNELS = 8
private const val CODEC_TIMEOUT_US = 10_000L

/**
 * 端末内蔵マイク候補の比較用メタデータ。
 * 複数の `TYPE_BUILTIN_MIC` が返る端末で、全マイクを束ねる最良の入力デバイスを選ぶために使う。
 */
internal class BuiltInMicCandidate(
    val id: Int,
    val address: String,
    val channelCounts: IntArray,
    val channelIndexMasks: IntArray,
    val channelMasks: IntArray,
)

/**
 * `AudioRecord` のチャンネル構成候補。
 * Android 公式ドキュメントに従い、マルチチャンネル時は `channelIndexMask` のみを設定し `channelPositionMask` と併用しない。
 */
internal data class AudioRecordChannelPlan(
    val channelCount: Int,
    val channelIndexMask: Int = 0,
    val channelPositionMask: Int = 0,
)

/**
 * ノイズキャンセル無効・内蔵マイク固定・マルチチャンネル構成済みの `AudioRecord` と付随リソース。
 */
internal class ConfiguredAudioRecord(
    val recorder: AudioRecord,
    val channelCount: Int,
    val audioSource: Int,
    private val noiseSuppressor: NoiseSuppressor?,
    private val echoCanceler: AcousticEchoCanceler? = null,
) {
    fun release() {
        echoCanceler?.let { runCatching { it.release() } }
        noiseSuppressor?.let { runCatching { it.release() } }
        runCatching { recorder.stop() }
        recorder.release()
    }
}

/**
 * ノイズ除去・自動音量調整を無効にする音源を返す。
 * Android 公式ドキュメントに従い、`UNPROCESSED` 対応端末では `UNPROCESSED`、非対応端末では `VOICE_RECOGNITION` を使う。
 */
internal fun preferredRawAudioSource(unprocessedSupported: Boolean): Int =
    if (unprocessedSupported) MediaRecorder.AudioSource.UNPROCESSED
    else MediaRecorder.AudioSource.VOICE_RECOGNITION

/**
 * 複数の `TYPE_BUILTIN_MIC` 候補から、最も多くのマイクチャンネルを扱える内蔵マイクのインデックスを選ぶ。
 */
internal fun pickBestBuiltInMicIndex(candidates: List<BuiltInMicCandidate>): Int {
    if (candidates.isEmpty()) return -1
    var bestIndex = 0
    var bestScore = candidateScore(candidates[0])
    var bestEmptyAddress = candidates[0].address.isEmpty()
    for (i in 1 until candidates.size) {
        val score = candidateScore(candidates[i])
        val emptyAddress = candidates[i].address.isEmpty()
        if (score > bestScore || (score == bestScore && emptyAddress && !bestEmptyAddress)) {
            bestIndex = i
            bestScore = score
            bestEmptyAddress = emptyAddress
        }
    }
    return bestIndex
}

private fun candidateScore(candidate: BuiltInMicCandidate): Int {
    val maxCount = candidate.channelCounts.maxOrNull() ?: 0
    val maxIndexBits = candidate.channelIndexMasks.maxOfOrNull { Integer.bitCount(it) } ?: 0
    val maxMaskBits = candidate.channelMasks.maxOfOrNull { Integer.bitCount(it) } ?: 0
    val maxExplicit = maxOf(maxCount, maxIndexBits, maxMaskBits)
    // AudioDeviceInfo の仕様では、配列が空の場合は任意チャンネル対応を表す。
    return if (maxExplicit == 0) Int.MAX_VALUE else maxExplicit
}

/**
 * `AudioRecord` で端末の全内蔵マイクを録音するためのチャンネル構成候補を優先順（多チャンネル優先）で返す。
 */
internal fun buildAudioRecordChannelCandidates(
    deviceChannelIndexMasks: IntArray,
    deviceChannelCounts: IntArray,
    builtInMicCount: Int,
): List<AudioRecordChannelPlan> {
    val plans = mutableListOf<AudioRecordChannelPlan>()
    val seenIndexMasks = HashSet<Int>()

    // 1. デバイスが明示する channelIndexMasks のうち 2ch 以上のものをチャンネル数降順で優先する。
    deviceChannelIndexMasks
        .filter { Integer.bitCount(it) in 2..MAX_AUDIO_RECORD_CHANNELS }
        .sortedByDescending { Integer.bitCount(it) }
        .forEach { mask ->
            if (seenIndexMasks.add(mask)) {
                plans += AudioRecordChannelPlan(channelCount = Integer.bitCount(mask), channelIndexMask = mask)
            }
        }

    // 2. 物理内蔵マイク数およびデバイスの対応チャンネル数から最大チャンネル数を求め、canonical index mask を降順で試す。
    val maxFromCounts = deviceChannelCounts.filter { it in 2..MAX_AUDIO_RECORD_CHANNELS }.maxOrNull() ?: 0
    val maxFromMics = builtInMicCount.coerceIn(0, MAX_AUDIO_RECORD_CHANNELS)
    val maxFromIndexMasks = deviceChannelIndexMasks.maxOfOrNull { Integer.bitCount(it) }?.coerceAtMost(MAX_AUDIO_RECORD_CHANNELS) ?: 0
    val targetMax = maxOf(maxFromCounts, maxFromMics, maxFromIndexMasks, 2)
    for (ch in targetMax downTo 2) {
        val canonicalMask = (1 shl ch) - 1
        if (seenIndexMasks.add(canonicalMask)) {
            plans += AudioRecordChannelPlan(channelCount = ch, channelIndexMask = canonicalMask)
        }
    }

    // 3. index mask が使えない HAL 向けのステレオ・モノラルフォールバック。
    plans += AudioRecordChannelPlan(channelCount = 2, channelPositionMask = AudioFormat.CHANNEL_IN_STEREO)
    plans += AudioRecordChannelPlan(channelCount = 1, channelPositionMask = AudioFormat.CHANNEL_IN_MONO)
    return plans
}

/**
 * マルチチャンネル 16-bit Little-Endian PCM を全チャンネル平均でモノラル PCM へダウンミックスする。
 * [length] は `channelCount * 2` の倍数であることを前提とする（端数は切り捨てる）。
 */
internal fun downmixPcm16ToMono(input: ByteArray, length: Int, channelCount: Int): ByteArray {
    val safeLen = length.coerceIn(0, input.size)
    if (channelCount <= 1) return input.copyOf(safeLen)
    val frameSize = channelCount * 2
    val frameCount = safeLen / frameSize
    val output = ByteArray(frameCount * 2)
    var inOffset = 0
    var outOffset = 0
    for (frame in 0 until frameCount) {
        var sum = 0
        for (ch in 0 until channelCount) {
            val lo = input[inOffset].toInt() and 0xFF
            val hi = input[inOffset + 1].toInt()
            sum += (hi shl 8) or lo
            inOffset += 2
        }
        val mixed = (sum / channelCount).coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
        output[outOffset] = (mixed and 0xFF).toByte()
        output[outOffset + 1] = ((mixed ushr 8) and 0xFF).toByte()
        outOffset += 2
    }
    return output
}

/**
 * 16-bit Little-Endian PCM バッファの最大振幅（`0..32767`）を返す。
 */
internal fun pcm16PeakAmplitude(pcm: ByteArray, length: Int = pcm.size): Int {
    val safeLen = length.coerceIn(0, pcm.size) and 1.inv()
    var peak = 0
    var i = 0
    while (i < safeLen) {
        val lo = pcm[i].toInt() and 0xFF
        val hi = pcm[i + 1].toInt()
        val sample = (hi shl 8) or lo
        val magnitude = if (sample == Short.MIN_VALUE.toInt()) 32767 else abs(sample)
        if (magnitude > peak) peak = magnitude
        i += 2
    }
    return peak
}

private fun selectBuiltInMic(audioManager: AudioManager): AudioDeviceInfo {
    val builtInMics = audioManager
        .getDevices(AudioManager.GET_DEVICES_INPUTS)
        .filter { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }
    if (builtInMics.isEmpty()) throw IOException("built-in microphone not available")
    val candidates = builtInMics.map { device ->
        BuiltInMicCandidate(
            id = device.id,
            address = if (Build.VERSION.SDK_INT >= 28) device.address else "",
            channelCounts = device.channelCounts,
            channelIndexMasks = device.channelIndexMasks,
            channelMasks = device.channelMasks,
        )
    }
    val index = pickBestBuiltInMicIndex(candidates)
    return builtInMics[index.coerceAtLeast(0)]
}

private fun countBuiltInMicrophones(audioManager: AudioManager): Int {
    if (Build.VERSION.SDK_INT < 28) return 0
    return runCatching {
        audioManager.microphones.count { mic ->
            mic.location == MicrophoneInfo.LOCATION_MAINBODY ||
                mic.location == MicrophoneInfo.LOCATION_MAINBODY_MOVABLE
        }
    }.getOrDefault(0)
}

/**
 * ノイズキャンセル無効・全内蔵マイク優先・内蔵マイク固定で `AudioRecord` を開始する。
 * 呼び出し元は `RECORD_AUDIO` 権限を取得済みであること。
 */
@SuppressLint("MissingPermission")
internal fun openBuiltInAudioRecord(app: Application, sampleRate: Int): ConfiguredAudioRecord {
    val audioManager = app.getSystemService(AudioManager::class.java)
        ?: throw IOException("audio service not available")
    val builtInMic = selectBuiltInMic(audioManager)
    val unprocessed = audioManager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true"
    val source = preferredRawAudioSource(unprocessed)
    val builtInMicCount = countBuiltInMicrophones(audioManager)
    val monoMin = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    if (monoMin <= 0) throw IOException("マイクを初期化できません。")
    val plans = buildAudioRecordChannelCandidates(builtInMic.channelIndexMasks, builtInMic.channelCounts, builtInMicCount)

    var lastError: Exception? = null
    for (plan in plans) {
        var recorder: AudioRecord? = null
        var noiseSuppressor: NoiseSuppressor? = null
        try {
            val formatBuilder = AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRate)
            if (plan.channelIndexMask != 0) {
                formatBuilder.setChannelIndexMask(plan.channelIndexMask)
            } else {
                formatBuilder.setChannelMask(plan.channelPositionMask)
            }
            val bufferSize = (monoMin * plan.channelCount * 2).coerceAtLeast(4096 * plan.channelCount)
            recorder = AudioRecord.Builder()
                .setAudioSource(source)
                .setAudioFormat(formatBuilder.build())
                .setBufferSizeInBytes(bufferSize)
                .build()
            if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                recorder.release()
                continue
            }
            if (!recorder.setPreferredDevice(builtInMic)) {
                throw IOException("cannot route to built-in microphone")
            }
            if (Build.VERSION.SDK_INT >= 29) {
                recorder.setPreferredMicrophoneDirection(MicrophoneDirection.MIC_DIRECTION_UNSPECIFIED)
                recorder.setPreferredMicrophoneFieldDimension(-1.0f)
            }
            if (NoiseSuppressor.isAvailable()) {
                noiseSuppressor = runCatching {
                    NoiseSuppressor.create(recorder.audioSessionId)?.also { it.enabled = false }
                }.getOrNull()
            }
            recorder.startRecording()
            if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                throw IOException("AudioRecord did not enter recording state")
            }
            val routed = recorder.routedDevice
            if (routed != null && routed.type != AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                noiseSuppressor?.let { runCatching { it.release() } }
                runCatching { recorder.stop() }
                recorder.release()
                throw IOException("recording was routed to a non built-in microphone")
            }
            Log.i(
                AUDIO_INPUT_TAG,
                "AudioRecord started: source=$source channels=${plan.channelCount} indexMask=${plan.channelIndexMask} posMask=${plan.channelPositionMask} nsDisabled=${noiseSuppressor != null} builtInMics=$builtInMicCount",
            )
            return ConfiguredAudioRecord(recorder, plan.channelCount, source, noiseSuppressor)
        } catch (e: SecurityException) {
            noiseSuppressor?.let { runCatching { it.release() } }
            recorder?.let { runCatching { it.stop() }; it.release() }
            throw IOException("マイクの権限が必要です。", e)
        } catch (e: IOException) {
            noiseSuppressor?.let { runCatching { it.release() } }
            recorder?.let { runCatching { it.stop() }; it.release() }
            if (e.message == "recording was routed to a non built-in microphone") throw e
            lastError = e
            Log.w(AUDIO_INPUT_TAG, "AudioRecord plan failed (channels=${plan.channelCount}): ${e.message}")
        } catch (e: Exception) {
            noiseSuppressor?.let { runCatching { it.release() } }
            recorder?.let { runCatching { it.stop() }; it.release() }
            lastError = e
            Log.w(AUDIO_INPUT_TAG, "AudioRecord plan failed (channels=${plan.channelCount}): ${e.message}")
        }
    }
    throw IOException(lastError?.message ?: "マイクを初期化できません。", lastError)
}

/**
 * 双方向リアルタイム音声会話（Live STS）向けの `AudioRecord` を開始する。
 * スピーカーから再生されるAI音声をマイクが拾って割り込み判定・ループになるのを防ぐため、
 * `VOICE_COMMUNICATION` 音源とハードウェア `AcousticEchoCanceler` / `NoiseSuppressor` を有効化する。
 */
@SuppressLint("MissingPermission")
internal fun openVoiceCommunicationAudioRecord(app: Application, sampleRate: Int): ConfiguredAudioRecord {
    val monoMin = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    if (monoMin <= 0) return openBuiltInAudioRecord(app, sampleRate)
    var recorder: AudioRecord? = null
    var echoCanceler: AcousticEchoCanceler? = null
    var noiseSuppressor: NoiseSuppressor? = null
    try {
        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(sampleRate)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()
        val bufferSize = (monoMin * 2).coerceAtLeast(4096)
        recorder = AudioRecord.Builder()
            .setAudioSource(MediaRecorder.AudioSource.VOICE_COMMUNICATION)
            .setAudioFormat(format)
            .setBufferSizeInBytes(bufferSize)
            .build()
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            return openBuiltInAudioRecord(app, sampleRate)
        }
        if (AcousticEchoCanceler.isAvailable()) {
            echoCanceler = runCatching {
                AcousticEchoCanceler.create(recorder.audioSessionId)?.also { it.enabled = true }
            }.getOrNull()
        }
        if (NoiseSuppressor.isAvailable()) {
            noiseSuppressor = runCatching {
                NoiseSuppressor.create(recorder.audioSessionId)?.also { it.enabled = true }
            }.getOrNull()
        }
        recorder.startRecording()
        if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
            throw IOException("AudioRecord did not enter recording state")
        }
        Log.i(
            AUDIO_INPUT_TAG,
            "VoiceCommunication AudioRecord started: rate=$sampleRate aec=${echoCanceler?.enabled} ns=${noiseSuppressor?.enabled}",
        )
        return ConfiguredAudioRecord(
            recorder = recorder,
            channelCount = 1,
            audioSource = MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            noiseSuppressor = noiseSuppressor,
            echoCanceler = echoCanceler,
        )
    } catch (e: SecurityException) {
        echoCanceler?.let { runCatching { it.release() } }
        noiseSuppressor?.let { runCatching { it.release() } }
        recorder?.let { runCatching { it.stop() }; it.release() }
        throw IOException("マイクの権限が必要です。", e)
    } catch (e: Exception) {
        echoCanceler?.let { runCatching { it.release() } }
        noiseSuppressor?.let { runCatching { it.release() } }
        recorder?.let { runCatching { it.stop() }; it.release() }
        Log.w(AUDIO_INPUT_TAG, "VoiceCommunication AudioRecord fallback to built-in: ${e.message}")
        return openBuiltInAudioRecord(app, sampleRate)
    }
}

/**
 * 全内蔵マイクからノイズキャンセル無効で録音し、全チャンネルをモノラル合成して
 * 標準 1ch AAC (`.m4a`) ファイルとして保存するレコーダー。
 * モノラル専用または 3ch+ 非対応のモデル・API でも確実に処理できる出力を保証する。
 */
internal class BuiltInMonoAacRecorder private constructor(
    private val capture: ConfiguredAudioRecord,
    private val codec: MediaCodec,
    private val muxer: MediaMuxer,
    private val sampleRate: Int,
) {
    private val running = AtomicBoolean(true)
    private val peakAmplitude = AtomicInteger(0)
    @Volatile
    private var failed = false
    @Volatile
    private var muxerStarted = false
    private var trackIndex = -1

    private val worker = Thread(::encodeLoop, "BuiltInMonoAacRecorder")

    init {
        worker.start()
    }

    /** 直近の読み取り以降の最大振幅（`0..32767`）を返してリセットする。 */
    fun consumeMaxAmplitude(): Int = peakAmplitude.getAndSet(0)

    /** 録音を終了して `.m4a` の書き出しを完了させる。正常に閉じられた場合は `true` を返す。 */
    fun stopAndRelease(): Boolean {
        running.set(false)
        runCatching { worker.join(4_000) }
        return !failed && muxerStarted
    }

    /** 録音を中止し、リソースを解放する。 */
    fun cancel() {
        running.set(false)
        runCatching { capture.recorder.stop() }
        runCatching { worker.join(2_000) }
    }

    private fun encodeLoop() {
        val frameSize = capture.channelCount * 2
        // 約 50ms ごとに読み取りを返し、停止要求への応答を速く保つ。
        val readFrames = (sampleRate / 20).coerceAtLeast(512)
        val rawBuffer = ByteArray(readFrames * frameSize)
        val carry = ByteArray(frameSize)
        var carryLen = 0
        var totalMonoSamples = 0L
        val bufferInfo = MediaCodec.BufferInfo()

        try {
            while (running.get()) {
                val read = capture.recorder.read(rawBuffer, carryLen, rawBuffer.size - carryLen)
                if (read <= 0) continue
                val total = carryLen + read
                val aligned = total - (total % frameSize)
                if (aligned > 0) {
                    val mono = downmixPcm16ToMono(rawBuffer, aligned, capture.channelCount)
                    updatePeak(pcm16PeakAmplitude(mono))
                    totalMonoSamples = feedMonoPcm(mono, totalMonoSamples, bufferInfo)
                }
                carryLen = total - aligned
                if (carryLen > 0) {
                    System.arraycopy(rawBuffer, aligned, carry, 0, carryLen)
                    System.arraycopy(carry, 0, rawBuffer, 0, carryLen)
                }
            }
            // EOS を送って残りのエンコード済みフレームをすべて書き出す。
            val eosPts = totalMonoSamples * 1_000_000L / sampleRate
            var eosQueued = false
            for (attempt in 0 until 20) {
                val inIdx = codec.dequeueInputBuffer(CODEC_TIMEOUT_US)
                if (inIdx >= 0) {
                    codec.queueInputBuffer(inIdx, 0, 0, eosPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    eosQueued = true
                    break
                }
                drainEncoder(bufferInfo, waitForEos = false)
            }
            if (eosQueued) {
                drainEncoder(bufferInfo, waitForEos = true)
            }
        } catch (e: Exception) {
            failed = true
            Log.w(AUDIO_INPUT_TAG, "Mono AAC recording loop failed: ${e.message}")
        } finally {
            capture.release()
            runCatching { codec.stop() }
            runCatching { codec.release() }
            if (muxerStarted) {
                runCatching { muxer.stop() }.onFailure { failed = true }
            }
            runCatching { muxer.release() }
        }
    }

    private fun updatePeak(amplitude: Int) {
        while (true) {
            val current = peakAmplitude.get()
            if (amplitude <= current) return
            if (peakAmplitude.compareAndSet(current, amplitude)) return
        }
    }

    private fun feedMonoPcm(
        mono: ByteArray,
        startSamples: Long,
        bufferInfo: MediaCodec.BufferInfo,
    ): Long {
        var offset = 0
        var samples = startSamples
        while (offset < mono.size) {
            val inIdx = codec.dequeueInputBuffer(CODEC_TIMEOUT_US)
            if (inIdx >= 0) {
                val inputBuf = codec.getInputBuffer(inIdx) ?: continue
                inputBuf.clear()
                val chunk = (mono.size - offset).coerceAtMost(inputBuf.remaining()) and 1.inv()
                if (chunk > 0) {
                    inputBuf.put(mono, offset, chunk)
                    val ptsUs = samples * 1_000_000L / sampleRate
                    codec.queueInputBuffer(inIdx, 0, chunk, ptsUs, 0)
                    offset += chunk
                    samples += chunk / 2
                } else {
                    codec.queueInputBuffer(inIdx, 0, 0, samples * 1_000_000L / sampleRate, 0)
                    break
                }
            }
            drainEncoder(bufferInfo, waitForEos = false)
        }
        return samples
    }

    private fun drainEncoder(
        bufferInfo: MediaCodec.BufferInfo,
        waitForEos: Boolean,
    ) {
        var idleRounds = 0
        while (true) {
            val outIdx = codec.dequeueOutputBuffer(bufferInfo, if (waitForEos) CODEC_TIMEOUT_US else 0L)
            when {
                outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!waitForEos) return
                    idleRounds += 1
                    if (idleRounds >= 200) return
                }
                outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxerStarted) {
                        trackIndex = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        muxerStarted = true
                    }
                }
                outIdx >= 0 -> {
                    idleRounds = 0
                    val encoded = codec.getOutputBuffer(outIdx)
                    val isConfig = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                    if (encoded != null && !isConfig && bufferInfo.size > 0 && muxerStarted && trackIndex >= 0) {
                        encoded.position(bufferInfo.offset)
                        encoded.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(trackIndex, encoded, bufferInfo)
                    }
                    codec.releaseOutputBuffer(outIdx, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return
                }
            }
        }
    }

    companion object {
        fun start(
            app: Application,
            outputFile: File,
            sampleRate: Int = 44_100,
            bitRate: Int = 96_000,
        ): BuiltInMonoAacRecorder {
            val capture = openBuiltInAudioRecord(app, sampleRate)
            var codec: MediaCodec? = null
            var muxer: MediaMuxer? = null
            try {
                val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, 1).apply {
                    setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                    setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
                    setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 32_768)
                }
                codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
                codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                codec.start()
                muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                Log.i(
                    AUDIO_INPUT_TAG,
                    "BuiltInMonoAacRecorder started: inputChannels=${capture.channelCount} outputChannels=1 sampleRate=$sampleRate bitRate=$bitRate",
                )
                return BuiltInMonoAacRecorder(capture, codec, muxer, sampleRate)
            } catch (e: Exception) {
                codec?.let { runCatching { it.stop() }; runCatching { it.release() } }
                muxer?.let { runCatching { it.release() } }
                capture.release()
                throw IOException(e.message ?: "mono AAC recorder init failed", e)
            }
        }
    }
}
