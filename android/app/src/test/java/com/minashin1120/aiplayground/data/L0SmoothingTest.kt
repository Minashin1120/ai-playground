package com.minashin1120.aiplayground.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class L0SmoothingTest {
    @Test
    fun radix2FftRoundtripRestoresSignal() {
        val re = doubleArrayOf(0.1, 0.7, 0.3, 0.9, 0.2, 0.5, 0.8, 0.4)
        val im = DoubleArray(8)
        val expected = re.copyOf()
        L0Smoothing.radix2Fft(re, im, inverse = false)
        L0Smoothing.radix2Fft(re, im, inverse = true)
        for (i in expected.indices) {
            assertEquals(expected[i], re[i], 1e-9)
            assertEquals(0.0, im[i], 1e-9)
        }
    }

    @Test
    fun zeroLambdaReturnsIdenticalCopy() {
        val rgb = FloatArray(16 * 12 * 3) { (it % 17) / 17f }
        val out = L0Smoothing.smooth(rgb, 16, 12, lambda = 0f)
        assertEquals(rgb.size, out.size)
        for (i in rgb.indices) assertEquals(rgb[i], out[i], 0f)
    }

    @Test
    fun constantImageRemainsUnchanged() {
        val w = 24
        val h = 20
        val rgb = FloatArray(w * h * 3) { idx ->
            when (idx % 3) {
                0 -> 0.25f
                1 -> 0.50f
                else -> 0.75f
            }
        }
        val out = L0Smoothing.smooth(rgb, w, h, lambda = 0.002f)
        for (i in rgb.indices) {
            assertEquals(rgb[i], out[i], 1e-4f)
        }
    }

    @Test
    fun flattensSmallNoiseWhilePreservingStrongStepEdge() {
        val w = 32
        val h = 32
        val rgb = FloatArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val base = if (x < 16) 0.15f else 0.85f
                val ripple = if (((x + y) and 1) == 0) 0.015f else -0.015f
                val v = (base + ripple).coerceIn(0f, 1f)
                val off = (y * w + x) * 3
                rgb[off] = v
                rgb[off + 1] = v
                rgb[off + 2] = v
            }
        }
        val out = L0Smoothing.smooth(rgb, w, h, lambda = 0.005f)
        // Small ripple inside flat left/right halves should shrink noticeably.
        var leftVar = 0.0
        for (y in 4 until 28) {
            for (x in 4 until 12) {
                val v = out[(y * w + x) * 3]
                leftVar += abs(v - 0.15f)
            }
        }
        val meanLeftErr = leftVar / (24 * 8)
        assertTrue("Expected flattened left half, meanErr=$meanLeftErr", meanLeftErr < 0.006)
        // Step edge contrast across x=12 vs x=20 must stay sharp.
        val leftSample = out[(16 * w + 12) * 3]
        val rightSample = out[(16 * w + 20) * 3]
        assertTrue("Expected preserved edge jump, diff=${rightSample - leftSample}", rightSample - leftSample > 0.60f)
    }

    @Test
    fun tiledSmoothLargeProducesValidOutput() {
        val w = 64
        val h = 48
        val rgb = FloatArray(w * h * 3) { 0.4f }
        val out = L0Smoothing.smoothLarge(rgb, w, h, lambda = 0.001f, core = 24, halo = 8)
        assertEquals(rgb.size, out.size)
        for (v in out) assertEquals(0.4f, v, 1e-4f)
    }
}
