package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.ui.previewDecodeSample
import org.junit.Assert.assertEquals
import org.junit.Test

/** The image viewer must enlarge the real pixels instead of a downscaled copy. */
class ImageViewerDecodeSizeTest {
    private val budget = 16_000_000L

    @Test fun theViewerKeepsTheSourceResolution() {
        // Waifu2x 2× of a 1440×1920 photo: the old 2048 width cap halved it, so enlargement looked soft.
        assertEquals(1, previewDecodeSample(width = 2880, height = 3840, maxWidth = 0, budgetPixels = budget))
    }

    @Test fun thumbnailsKeepTheirWidthCap() {
        assertEquals(2, previewDecodeSample(width = 2880, height = 1920, maxWidth = 1280, budgetPixels = budget))
        assertEquals(1, previewDecodeSample(width = 1000, height = 800, maxWidth = 1280, budgetPixels = budget))
    }

    @Test fun thePixelBudgetOnlyTrimsWhatCannotFitInTheHeap() {
        assertEquals(2, previewDecodeSample(width = 5760, height = 7680, maxWidth = 0, budgetPixels = budget))
        assertEquals(4, previewDecodeSample(width = 8192, height = 8192, maxWidth = 0, budgetPixels = budget))
        // A wide panorama is still 12M pixels, so it stays at the source resolution.
        assertEquals(1, previewDecodeSample(width = 12000, height = 1000, maxWidth = 0, budgetPixels = budget))
    }
}
