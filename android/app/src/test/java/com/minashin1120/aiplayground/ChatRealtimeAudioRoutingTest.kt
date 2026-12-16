package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.RealtimeState
import com.minashin1120.aiplayground.data.RealtimeTurn
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

class ChatRealtimeAudioRoutingTest {
    @Test
    fun fullDuplexModelDetectionMatchesGptLive() {
        assertTrue(isFullDuplexRealtimeModel("gpt-live-1"))
        assertFalse(isFullDuplexRealtimeModel("gpt-realtime-2"))
        assertFalse(isFullDuplexRealtimeModel("gemini-3.8-live"))
    }

    @Test
    fun upsertRealtimeTurnSplitsDistinctTurnsAndUpdatesInPlace() {
        var turns = emptyList<RealtimeTurn>()
        turns = upsertRealtimeTurn(turns, "u1", "user", "こんにちは")
        turns = upsertRealtimeTurn(turns, "a1", "assistant", "こんにちは。")
        turns = upsertRealtimeTurn(turns, "u1", "user", "こんにちは、元気？")
        turns = upsertRealtimeTurn(turns, "u2", "user", "今日の天気は？")

        assertEquals(3, turns.size)
        assertEquals(RealtimeTurn("u1", "user", "こんにちは、元気？"), turns[0])
        assertEquals(RealtimeTurn("a1", "assistant", "こんにちは。"), turns[1])
        assertEquals(RealtimeTurn("u2", "user", "今日の天気は？"), turns[2])
    }

    @Test
    fun upsertRealtimeThoughtAttachesToAssistantTurn() {
        var turns = upsertRealtimeTurn(emptyList(), "a1", "assistant", "回答")
        turns = upsertRealtimeThought(turns, "a1", "思考中")
        assertEquals(1, turns.size)
        assertEquals("思考中", turns[0].thought)
        assertEquals("回答", turns[0].text)
    }

    @Test
    fun directGeminiSavePayloadSerializesPerTurnEntries() {
        val state = RealtimeState(
            active = true,
            model = "gemini-3.8-live",
            userText = "hello\nbye",
            assistantText = "hi\nsee ya",
            turns = listOf(
                RealtimeTurn("du1", "user", "hello"),
                RealtimeTurn("da1", "assistant", "hi"),
                RealtimeTurn("du2", "user", "bye"),
                RealtimeTurn("da2", "assistant", "see ya", "thinking"),
            ),
        )
        val payload = buildDirectGeminiSavePayload(
            model = "gemini-3.8-live",
            currentRt = state,
            threadId = "thread-1",
            directTranscribe = false,
            audioBytes = byteArrayOf(1, 2, 3, 4),
            turnAudios = mapOf("da1" to byteArrayOf(1, 2), "da2" to byteArrayOf(3, 4)),
            audioInMs = 1500L,
            usageMetadata = null,
        )
        val turns = payload.getJSONArray("turns")
        assertEquals("expected 4 turns in payload, actual=$turns", 4, turns.length())
        assertEquals("turn[0] role mismatch: ${turns.getJSONObject(0)}", "user", turns.getJSONObject(0).getString("role"))
        assertEquals("turn[0] text mismatch: ${turns.getJSONObject(0)}", "hello", turns.getJSONObject(0).getString("text"))
        assertEquals("turn[1] role mismatch: ${turns.getJSONObject(1)}", "assistant", turns.getJSONObject(1).getString("role"))
        assertEquals(
            "turn[1] audio_base64 mismatch: ${turns.getJSONObject(1)}",
            Base64.getEncoder().encodeToString(byteArrayOf(1, 2)),
            turns.getJSONObject(1).getString("audio_base64"),
        )
        assertEquals("turn[3] thought mismatch: ${turns.getJSONObject(3)}", "thinking", turns.getJSONObject(3).getString("thought"))
        assertEquals(
            "turn[3] audio_base64 mismatch: ${turns.getJSONObject(3)}",
            Base64.getEncoder().encodeToString(byteArrayOf(3, 4)),
            turns.getJSONObject(3).getString("audio_base64"),
        )
        assertEquals(
            "top-level audio_base64 mismatch: $payload",
            Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3, 4)),
            payload.getString("audio_base64"),
        )
    }
}
