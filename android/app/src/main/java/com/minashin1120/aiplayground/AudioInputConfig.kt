package com.minashin1120.aiplayground

import android.annotation.SuppressLint
import android.app.Application
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.MicrophoneDirection
import android.media.MicrophoneInfo
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.util.Log
import java.io.File
import java.io.IOException

private const val AUDIO_INPUT_TAG = "AudioInputConfig"
private const val MAX_AUDIO_RECORD_CHANNELS = 8
private const val MAX_MEDIA_RECORDER_CHANNELS = 6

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
) {
    fun release() {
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
 * `MediaRecorder.setAudioChannels` で試すチャンネル数候補を降順で返す（最大 6ch、最低 1ch）。
 */
internal fun buildMediaRecorderChannelCandidates(
    deviceChannelCounts: IntArray,
    deviceChannelIndexMasks: IntArray,
    builtInMicCount: Int,
): List<Int> {
    val maxFromCounts = deviceChannelCounts.filter { it in 2..MAX_MEDIA_RECORDER_CHANNELS }.maxOrNull() ?: 0
    val maxFromIndexMasks = deviceChannelIndexMasks.maxOfOrNull { Integer.bitCount(it) }?.coerceAtMost(MAX_MEDIA_RECORDER_CHANNELS) ?: 0
    val maxFromMics = builtInMicCount.coerceIn(0, MAX_MEDIA_RECORDER_CHANNELS)
    val targetMax = maxOf(maxFromCounts, maxFromIndexMasks, maxFromMics, 2)
    return (targetMax downTo 1).toList()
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
 * ノイズキャンセル無効・全内蔵マイク優先・内蔵マイク固定で `MediaRecorder` を開始する。
 * API 28 未満では `MediaRecorder.setPreferredDevice` が存在しないため録音を開始しない。
 */
internal fun startBuiltInMediaRecorder(
    app: Application,
    outputFile: File,
    sampleRate: Int = 44_100,
    baseBitRate: Int = 128_000,
): MediaRecorder {
    if (Build.VERSION.SDK_INT < 28) {
        throw IOException("cannot pin recording to the built-in microphone")
    }
    val audioManager = app.getSystemService(AudioManager::class.java)
        ?: throw IOException("audio service not available")
    val builtInMic = selectBuiltInMic(audioManager)
    val unprocessed = audioManager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true"
    val source = preferredRawAudioSource(unprocessed)
    val builtInMicCount = countBuiltInMicrophones(audioManager)
    val channelCandidates = buildMediaRecorderChannelCandidates(
        builtInMic.channelCounts,
        builtInMic.channelIndexMasks,
        builtInMicCount,
    )

    var lastError: Exception? = null
    for (channels in channelCandidates) {
        var mediaRecorder: MediaRecorder? = null
        try {
            mediaRecorder = if (Build.VERSION.SDK_INT >= 31) {
                MediaRecorder(app)
            } else {
                @Suppress("DEPRECATION")
                MediaRecorder()
            }
            mediaRecorder.setAudioSource(source)
            if (!mediaRecorder.setPreferredDevice(builtInMic)) {
                throw IOException("cannot route to built-in microphone")
            }
            if (Build.VERSION.SDK_INT >= 29) {
                mediaRecorder.setPreferredMicrophoneDirection(MicrophoneDirection.MIC_DIRECTION_UNSPECIFIED)
                mediaRecorder.setPreferredMicrophoneFieldDimension(-1.0f)
            }
            mediaRecorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            mediaRecorder.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            mediaRecorder.setAudioChannels(channels)
            mediaRecorder.setAudioSamplingRate(sampleRate)
            val bitRate = if (channels <= 2) baseBitRate else (64_000 * channels).coerceAtLeast(baseBitRate)
            mediaRecorder.setAudioEncodingBitRate(bitRate)
            mediaRecorder.setOutputFile(outputFile.absolutePath)
            mediaRecorder.prepare()
            mediaRecorder.start()
            val routed = mediaRecorder.routedDevice
            if (routed != null && routed.type != AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                runCatching { mediaRecorder.stop() }
                mediaRecorder.release()
                throw IOException("recording was routed to a non built-in microphone")
            }
            Log.i(
                AUDIO_INPUT_TAG,
                "MediaRecorder started: source=$source channels=$channels bitRate=$bitRate builtInMics=$builtInMicCount",
            )
            return mediaRecorder
        } catch (e: IOException) {
            mediaRecorder?.let { runCatching { it.stop() }; it.release() }
            if (e.message == "recording was routed to a non built-in microphone") throw e
            lastError = e
            Log.w(AUDIO_INPUT_TAG, "MediaRecorder channels=$channels failed: ${e.message}")
        } catch (e: Exception) {
            mediaRecorder?.let { runCatching { it.stop() }; it.release() }
            lastError = e
            Log.w(AUDIO_INPUT_TAG, "MediaRecorder channels=$channels failed: ${e.message}")
        }
    }
    throw IOException(lastError?.message ?: "built-in microphone recording failed", lastError)
}
