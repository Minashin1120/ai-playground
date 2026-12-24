package com.minashin1120.aiplayground

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BackdropBlurSettingTest {
    @Test
    fun android15OrLowerSkipsFullSdkField() {
        var queriedFull = false
        val supported = isBackdropBlurSupported(sdkInt = 35) {
            queriedFull = true
            ANDROID_17_QPR2_SDK_FULL
        }
        assertFalse(supported)
        assertFalse(queriedFull)
    }

    @Test
    fun requiresAndroid17Qpr2MinorVersion() {
        assertFalse(isBackdropBlurSupported(sdkInt = 36) { 3600000 })
        assertFalse(isBackdropBlurSupported(sdkInt = 37) { 3700000 })
        assertFalse(isBackdropBlurSupported(sdkInt = 37) { 3700001 })
        assertTrue(isBackdropBlurSupported(sdkInt = 37) { 3700002 })
        assertTrue(isBackdropBlurSupported(sdkInt = 38) { 3800000 })
    }

    @Test
    fun handlesFullSdkLookupFailureSafely() {
        val supported = isBackdropBlurSupported(sdkInt = 36) {
            throw NoSuchFieldError("SDK_INT_FULL")
        }
        assertFalse(supported)
    }
}
