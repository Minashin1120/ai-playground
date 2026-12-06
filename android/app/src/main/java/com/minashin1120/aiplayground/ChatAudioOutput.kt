package com.minashin1120.aiplayground

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack

/**
 * Streaming PCM output shared by the realtime voice session and the Lyria RealTime studio
 * (Web `AudioContext`). The caller writes the decoded chunks.
 */
internal fun newChatAudioTrack(rate: Int, stereo: Boolean, voiceCommunication: Boolean = false): AudioTrack {
    val channels = if (stereo) AudioFormat.CHANNEL_OUT_STEREO else AudioFormat.CHANNEL_OUT_MONO
    val frameBytes = if (stereo) 4 else 2
    val min = AudioTrack.getMinBufferSize(rate, channels, AudioFormat.ENCODING_PCM_16BIT).coerceAtLeast(4096)
    val bufferBytes = (min * 4).coerceAtLeast((rate / 2) * frameBytes)
    val usage = if (voiceCommunication) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_MEDIA
    return AudioTrack.Builder().setAudioAttributes(AudioAttributes.Builder()
        .setUsage(usage).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
        .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(rate).setChannelMask(channels).build())
        .setBufferSizeInBytes(bufferBytes).setTransferMode(AudioTrack.MODE_STREAM).build().also { it.play() }
}
