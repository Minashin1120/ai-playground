package com.minashin1120.aiplayground

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.minashin1120.aiplayground.ui.backdropGlassModalBlur
import com.minashin1120.aiplayground.ui.backdropGlassModalPanelBorderColor
import com.minashin1120.aiplayground.ui.backdropGlassScrimColor
import org.junit.Assert.assertEquals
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

    @Test
    fun modalBlurBoostsNonZeroBlurOnlyWhenEnabled() {
        assertEquals(10.dp, backdropGlassModalBlur(10.dp, enabled = false))
        assertEquals(0.dp, backdropGlassModalBlur(0.dp, enabled = true))
        assertEquals(22.dp, backdropGlassModalBlur(10.dp, enabled = true))
        assertEquals(28.dp, backdropGlassModalBlur(28.dp, enabled = true))
    }

    @Test
    fun modalScrimLightensOnlyWhenEnabled() {
        val darkScrim = Color(3, 7, 16).copy(alpha = 0.72f)
        assertEquals(darkScrim, backdropGlassScrimColor(darkScrim, enabled = false, isLight = false))
        val frostedDark = backdropGlassScrimColor(darkScrim, enabled = true, isLight = false)
        assertTrue(frostedDark.alpha < darkScrim.alpha)
        assertTrue(frostedDark.alpha in 0.14f..0.56f)

        val lightScrim = Color(15, 23, 42).copy(alpha = 0.35f)
        assertEquals(lightScrim, backdropGlassScrimColor(lightScrim, enabled = false, isLight = true))
        val frostedLight = backdropGlassScrimColor(lightScrim, enabled = true, isLight = true)
        assertTrue(frostedLight.alpha < lightScrim.alpha)
        assertTrue(frostedLight.alpha in 0.14f..0.56f)
    }

    @Test
    fun modalPanelBorderKeepsWebHairlineInsteadOfAddingExtraFrame() {
        val darkBorder = Color.White.copy(alpha = 0.08f)
        val lightBorder = Color(15, 23, 42).copy(alpha = 0.10f)
        assertEquals(darkBorder, backdropGlassModalPanelBorderColor(darkBorder))
        assertEquals(lightBorder, backdropGlassModalPanelBorderColor(lightBorder))
    }
}
