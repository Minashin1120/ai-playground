package com.minashin1120.aiplayground.data

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class PromptCacheConfigTest {
    @Test fun parseDefaultsAndClamping() {
        val fallback = PromptCacheConfig.parse(null)
        assertFalse(fallback.autoEnableEnabled)
        assertEquals(PromptCacheConfig.DEFAULT_AUTO_THRESHOLD, fallback.autoEnableThreshold)

        val clampedLow = PromptCacheConfig.parse(
            JSONObject().put("auto_enable_enabled", true).put("auto_enable_threshold", 0),
        )
        assertTrue(clampedLow.autoEnableEnabled)
        assertEquals(PromptCacheConfig.MIN_AUTO_THRESHOLD, clampedLow.autoEnableThreshold)

        val clampedHigh = PromptCacheConfig.parse(
            JSONObject().put("auto_enable_enabled", "true").put("auto_enable_threshold", 99_999_999),
        )
        assertTrue(clampedHigh.autoEnableEnabled)
        assertEquals(PromptCacheConfig.MAX_AUTO_THRESHOLD, clampedHigh.autoEnableThreshold)

        val invalidThreshold = PromptCacheConfig.parse(
            JSONObject().put("auto_enable_enabled", true).put("auto_enable_threshold", "not-a-number"),
        )
        assertTrue(invalidThreshold.autoEnableEnabled)
        assertEquals(PromptCacheConfig.DEFAULT_AUTO_THRESHOLD, invalidThreshold.autoEnableThreshold)
    }

    @Test fun jsonRoundTripThroughPreferences() {
        val original = PromptCacheConfig(autoEnableEnabled = true, autoEnableThreshold = 25_000)
        val payload = JSONObject().put("prompt_cache_config", original.toJson())
        val parsed = payload.promptCacheConfig()
        assertEquals(original, parsed)

        val fromString = JSONObject().put("prompt_cache_config", original.toJson().toString()).promptCacheConfig()
        assertEquals(original, fromString)
    }
}
