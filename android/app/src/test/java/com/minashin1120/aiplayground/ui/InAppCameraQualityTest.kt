package com.minashin1120.aiplayground.ui

import android.hardware.camera2.CameraMetadata
import androidx.camera.core.ImageCapture
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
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
        assertEquals(
            "In-app camera must prefer higher resolution over capture rate",
            ResolutionSelector.PREFER_HIGHER_RESOLUTION_OVER_CAPTURE_RATE,
            selector.allowedResolutionMode,
        )
    }

    @Test
    fun detectsSupportedHighQualityIspModes() {
        assertTrue(
            "Expected HIGH_QUALITY noise reduction to be detected when present",
            supportsHighQualityMode(
                intArrayOf(
                    CameraMetadata.NOISE_REDUCTION_MODE_OFF,
                    CameraMetadata.NOISE_REDUCTION_MODE_FAST,
                    CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY,
                ),
                CameraMetadata.NOISE_REDUCTION_MODE_HIGH_QUALITY,
            ),
        )
        assertFalse(
            "Expected HIGH_QUALITY edge mode to be false when only FAST is available",
            supportsHighQualityMode(
                intArrayOf(CameraMetadata.EDGE_MODE_OFF, CameraMetadata.EDGE_MODE_FAST),
                CameraMetadata.EDGE_MODE_HIGH_QUALITY,
            ),
        )
        assertFalse(
            "Expected empty mode array to return false",
            supportsHighQualityMode(intArrayOf(), CameraMetadata.EDGE_MODE_HIGH_QUALITY),
        )
        assertFalse(
            "Expected null mode array to return false",
            supportsHighQualityMode(null, CameraMetadata.EDGE_MODE_HIGH_QUALITY),
        )
    }
}
