package com.minashin1120.aiplayground.ui

import android.hardware.camera2.CameraMetadata
import androidx.camera.extensions.ExtensionMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class InAppCameraQualityTest {
    @Test
    fun selectsAutoExtensionBeforeHdr() {
        assertEquals(ExtensionMode.AUTO, selectCameraExtensionMode { it == ExtensionMode.AUTO || it == ExtensionMode.HDR })
    }

    @Test
    fun fallsBackToHdrWhenAutoIsUnavailable() {
        assertEquals(ExtensionMode.HDR, selectCameraExtensionMode { it == ExtensionMode.HDR })
    }

    @Test
    fun returnsNoneWhenNoQualityExtensionIsAvailable() {
        assertEquals(ExtensionMode.NONE, selectCameraExtensionMode { false })
    }

    @Test
    fun detectsOpticalStabilizationSupport() {
        assertTrue(supportsOpticalStabilization(intArrayOf(
            CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF,
            CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON,
        )))
        assertFalse(supportsOpticalStabilization(intArrayOf(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)))
        assertFalse(supportsOpticalStabilization(intArrayOf()))
        assertFalse(supportsOpticalStabilization(null))
    }
}
