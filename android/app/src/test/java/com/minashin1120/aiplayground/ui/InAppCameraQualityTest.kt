package com.minashin1120.aiplayground.ui

import androidx.camera.core.ImageCapture
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionStrategy
import org.junit.Assert.assertEquals
import org.junit.Test

class InAppCameraQualityTest {
    @Test
    fun usesMaximizeQualityCaptureMode() {
        assertEquals(
            "In-app camera must use CAPTURE_MODE_MAXIMIZE_QUALITY",
            ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY,
            IN_APP_CAMERA_CAPTURE_MODE,
        )
    }

    @Test
    fun selectsHighestAvailableFourByThreeResolution() {
        val selector = createInAppCameraResolutionSelector()
        assertEquals(
            "In-app camera must prefer 4:3 with auto fallback",
            AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY,
            selector.aspectRatioStrategy,
        )
        assertEquals(
            "In-app camera must select the highest available resolution",
            ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY,
            selector.resolutionStrategy,
        )
    }
}
