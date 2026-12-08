package com.minashin1120.aiplayground.ui

import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProtectedImageTest {
    @Test fun wideImagesFillTheWidth() {
        val (width, height) = fittedImageSize(1600, 800, 320.dp, Dp.Infinity)
        assertEquals(320f, width.value, 0.01f)
        assertEquals(160f, height.value, 0.01f)
    }

    @Test fun tallImagesKeepTheWidthWithoutAHeightCap() {
        val (width, height) = fittedImageSize(900, 1600, 320.dp, Dp.Infinity)
        assertEquals(320f, width.value, 0.01f)
        assertEquals(568.89f, height.value, 0.01f)
    }

    @Test fun heightCapShrinksTheFrameToTheImage() {
        val (width, height) = fittedImageSize(900, 1600, 400.dp, 400.dp)
        assertEquals(225f, width.value, 0.01f)
        assertEquals(400f, height.value, 0.01f)
    }

    @Test fun detectsSvgImageBytesForExternalSvgImages() {
        assertTrue(isSvgImageBytes("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"120\" height=\"60\"></svg>".toByteArray()))
        assertTrue(isSvgImageBytes("  <?xml version=\"1.0\"?><svg></svg>".toByteArray()))
        assertFalse(isSvgImageBytes(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47)))
        assertFalse(isSvgImageBytes(ByteArray(0)))
    }
}
