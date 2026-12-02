package com.minashin1120.aiplayground

import android.media.AudioFormat
import android.media.MediaRecorder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class AudioInputConfigTest {
    @Test
    fun preferredRawAudioSourceUsesUnprocessedWhenSupportedAndFallsBackToVoiceRecognition() {
        assertEquals(
            "expected UNPROCESSED when device reports support",
            MediaRecorder.AudioSource.UNPROCESSED,
            preferredRawAudioSource(unprocessedSupported = true),
        )
        assertEquals(
            "expected VOICE_RECOGNITION fallback when UNPROCESSED is not supported",
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            preferredRawAudioSource(unprocessedSupported = false),
        )
    }

    @Test
    fun pickBestBuiltInMicIndexPrefersHigherChannelCountAndEmptyAddress() {
        val singleMic = BuiltInMicCandidate(1, "bottom", intArrayOf(1), intArrayOf(), intArrayOf())
        val quadMic = BuiltInMicCandidate(2, "array", intArrayOf(1, 2, 4), intArrayOf(0xF), intArrayOf())
        assertEquals(
            "expected 4-channel built-in mic to win over 1-channel mic",
            1,
            pickBestBuiltInMicIndex(listOf(singleMic, quadMic)),
        )

        val specificAddress = BuiltInMicCandidate(3, "top", intArrayOf(), intArrayOf(), intArrayOf())
        val aggregateDefault = BuiltInMicCandidate(4, "", intArrayOf(), intArrayOf(), intArrayOf())
        assertEquals(
            "expected empty-address aggregate device to win on equal arbitrary-channel score",
            1,
            pickBestBuiltInMicIndex(listOf(specificAddress, aggregateDefault)),
        )
    }

    @Test
    fun buildAudioRecordChannelCandidatesPrioritizesAllMicIndexMasksAndNeverSetsBothMasks() {
        val plans = buildAudioRecordChannelCandidates(
            deviceChannelIndexMasks = intArrayOf(0x3, 0xF),
            deviceChannelCounts = intArrayOf(1, 2, 4),
            builtInMicCount = 4,
        )
        assertTrue("plans should not be empty: $plans", plans.isNotEmpty())
        assertEquals("first plan should be 4-channel index mask 0xF: $plans", 4, plans.first().channelCount)
        assertEquals("first plan index mask should be 0xF: $plans", 0xF, plans.first().channelIndexMask)
        assertTrue(
            "every plan must set either channelIndexMask or channelPositionMask, never both: $plans",
            plans.all { (it.channelIndexMask != 0) xor (it.channelPositionMask != 0) },
        )
        assertEquals(
            "second-to-last fallback should be stereo positional mask: $plans",
            AudioFormat.CHANNEL_IN_STEREO,
            plans[plans.size - 2].channelPositionMask,
        )
        assertEquals(
            "last fallback should be mono positional mask: $plans",
            AudioFormat.CHANNEL_IN_MONO,
            plans.last().channelPositionMask,
        )
    }

    @Test
    fun pcm16PeakAmplitudeHandlesPositiveNegativeAndMinShort() {
        val samples = shortArrayOf(0, -1200, 3400, Short.MIN_VALUE)
        val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        samples.forEach { buf.putShort(it) }
        assertEquals(
            "Short.MIN_VALUE should clamp safely to 32767",
            32767,
            pcm16PeakAmplitude(buf.array()),
        )

        val quiet = shortArrayOf(-500, 1250, -900)
        val quietBuf = ByteBuffer.allocate(quiet.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        quiet.forEach { quietBuf.putShort(it) }
        assertEquals(
            "expected peak amplitude 1250",
            1250,
            pcm16PeakAmplitude(quietBuf.array()),
        )
    }

    @Test
    fun downmixPcm16ToMonoAveragesAllChannelsWithoutOverflow() {
        val quadSamples = shortArrayOf(
            // Frame 0: (1000 + 2000 + 3000 + 4000) / 4 = 2500
            1000, 2000, 3000, 4000,
            // Frame 1: (-32000 - 32000 - 32000 - 32000) / 4 = -32000
            -32000, -32000, -32000, -32000,
        )
        val raw = ByteBuffer.allocate(quadSamples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        quadSamples.forEach { raw.putShort(it) }
        val monoBytes = downmixPcm16ToMono(raw.array(), raw.array().size, channelCount = 4)
        assertEquals("expected 2 mono frames (4 bytes)", 4, monoBytes.size)
        val outBuf = ByteBuffer.wrap(monoBytes).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("frame 0 average", 2500.toShort(), outBuf.short)
        assertEquals("frame 1 average", (-32000).toShort(), outBuf.short)

        val monoPassthrough = byteArrayOf(1, 2, 3, 4)
        assertArrayEquals(
            "mono input should pass through unchanged",
            monoPassthrough,
            downmixPcm16ToMono(monoPassthrough, monoPassthrough.size, channelCount = 1),
        )
    }
}
