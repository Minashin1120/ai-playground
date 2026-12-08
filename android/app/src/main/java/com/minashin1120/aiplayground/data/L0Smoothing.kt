/*
 * 2D Radix-2 FFT L0 Gradient Minimization Smoothing (Kotlin)
 *
 * Adapted from:
 * - gpt-anime-denoise (https://github.com/CXP-2024/gpt-anime-denoise)
 * - GPT-anime-denoise-web (https://github.com/hhxki/GPT-anime-denoise-web)
 *   MIT License, Copyright (c) 2026 CXP-2024
 */
package com.minashin1120.aiplayground.data

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

internal object L0Smoothing {
    private const val BETA_MAX = 1e5
    private const val MAX_DIRECT_FFT_PIXELS = 524_288 // e.g. 1024 x 512 to stay safe in mobile heap

    internal fun nextPow2(value: Int): Int {
        var p = 2
        while (p < value) p = p shl 1
        return p
    }

    internal fun radix2Fft(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        val dir = if (inverse) 1.0 else -1.0
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val angle = dir * 2.0 * PI / len
            val wStepRe = cos(angle)
            val wStepIm = sin(angle)
            var start = 0
            while (start < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until half) {
                    val u = start + k
                    val v = u + half
                    val tRe = re[v] * wRe - im[v] * wIm
                    val tIm = re[v] * wIm + im[v] * wRe
                    re[v] = re[u] - tRe
                    im[v] = im[u] - tIm
                    re[u] += tRe
                    im[u] += tIm
                    val nextWRe = wRe * wStepRe - wIm * wStepIm
                    wIm = wRe * wStepIm + wIm * wStepRe
                    wRe = nextWRe
                }
                start += len
            }
            len = len shl 1
        }
        if (inverse) {
            val invN = 1.0 / n
            for (i in 0 until n) {
                re[i] *= invN
                im[i] *= invN
            }
        }
    }

    private fun fft2d(
        re: DoubleArray,
        im: DoubleArray,
        w: Int,
        h: Int,
        inverse: Boolean,
        rowRe: DoubleArray,
        rowIm: DoubleArray,
        colRe: DoubleArray,
        colIm: DoubleArray,
    ) {
        for (y in 0 until h) {
            val off = y * w
            for (x in 0 until w) {
                rowRe[x] = re[off + x]
                rowIm[x] = im[off + x]
            }
            radix2Fft(rowRe, rowIm, inverse)
            for (x in 0 until w) {
                re[off + x] = rowRe[x]
                im[off + x] = rowIm[x]
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                colRe[y] = re[y * w + x]
                colIm[y] = im[y * w + x]
            }
            radix2Fft(colRe, colIm, inverse)
            for (y in 0 until h) {
                re[y * w + x] = colRe[y]
                im[y * w + x] = colIm[y]
            }
        }
    }

    fun smooth(
        rgb: FloatArray,
        width: Int,
        height: Int,
        lambda: Float,
        checkCancel: () -> Unit = {},
        onProgress: (Float) -> Unit = {},
    ): FloatArray {
        require(lambda.isFinite() && lambda >= 0f) { "Invalid L0 strength" }
        require(width >= 1 && height >= 1 && rgb.size == width * height * 3) { "Invalid RGB image" }
        if (lambda == 0f) return rgb.copyOf()

        val lam = lambda.toDouble()
        val w = nextPow2(width)
        val h = nextPow2(height)
        val n = w * h
        val rowRe = DoubleArray(w)
        val rowIm = DoubleArray(w)
        val colRe = DoubleArray(h)
        val colIm = DoubleArray(h)

        val s = Array(3) { FloatArray(n) }
        val origRe = Array(3) { DoubleArray(n) }
        val origIm = Array(3) { DoubleArray(n) }
        for (y in 0 until h) {
            val sy = min(y, height - 1)
            for (x in 0 until w) {
                val sx = min(x, width - 1)
                val src = (sy * width + sx) * 3
                val dst = y * w + x
                for (c in 0 until 3) {
                    val v = rgb[src + c]
                    s[c][dst] = v
                    origRe[c][dst] = v.toDouble()
                }
            }
        }
        for (c in 0 until 3) {
            fft2d(origRe[c], origIm[c], w, h, false, rowRe, rowIm, colRe, colIm)
        }

        val otf = DoubleArray(n)
        for (y in 0 until h) {
            val cy = cos(2.0 * PI * y / h)
            val rowOff = y * w
            for (x in 0 until w) {
                otf[rowOff + x] = 4.0 - 2.0 * cos(2.0 * PI * x / w) - 2.0 * cy
            }
        }

        val dx = Array(3) { FloatArray(n) }
        val dy = Array(3) { FloatArray(n) }
        val workRe = DoubleArray(n)
        val workIm = DoubleArray(n)
        val totalIters = max(1, ceil(ln(BETA_MAX / (2.0 * lam)) / ln(2.0)).toInt())
        var iter = 0
        var beta = 2.0 * lam

        while (beta < BETA_MAX) {
            checkCancel()
            val thresh = (lam / beta).toFloat()
            val s0 = s[0]; val s1 = s[1]; val s2 = s[2]
            val dx0 = dx[0]; val dx1 = dx[1]; val dx2 = dx[2]
            val dy0 = dy[0]; val dy1 = dy[1]; val dy2 = dy[2]

            for (y in 0 until h) {
                val nextY = if (y + 1 < h) y + 1 else 0
                val rowOff = y * w
                val nextRowOff = nextY * w
                for (x in 0 until w) {
                    val i = rowOff + x
                    val right = rowOff + (if (x + 1 < w) x + 1 else 0)
                    val below = nextRowOff + x
                    val a0 = s0[right] - s0[i]; val b0 = s0[below] - s0[i]
                    val a1 = s1[right] - s1[i]; val b1 = s1[below] - s1[i]
                    val a2 = s2[right] - s2[i]; val b2 = s2[below] - s2[i]
                    val energy = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1 + a2 * a2 + b2 * b2
                    if (energy < thresh) {
                        dx0[i] = 0f; dy0[i] = 0f
                        dx1[i] = 0f; dy1[i] = 0f
                        dx2[i] = 0f; dy2[i] = 0f
                    } else {
                        dx0[i] = a0; dy0[i] = b0
                        dx1[i] = a1; dy1[i] = b1
                        dx2[i] = a2; dy2[i] = b2
                    }
                }
            }

            for (c in 0 until 3) {
                checkCancel()
                val dxc = dx[c]
                val dyc = dy[c]
                for (y in 0 until h) {
                    val prevY = if (y > 0) y - 1 else h - 1
                    val rowOff = y * w
                    val prevRowOff = prevY * w
                    for (x in 0 until w) {
                        val i = rowOff + x
                        val left = rowOff + (if (x > 0) x - 1 else w - 1)
                        val above = prevRowOff + x
                        workRe[i] = (dxc[left] - dxc[i] + dyc[above] - dyc[i]).toDouble()
                        workIm[i] = 0.0
                    }
                }
                fft2d(workRe, workIm, w, h, false, rowRe, rowIm, colRe, colIm)
                val oRe = origRe[c]
                val oIm = origIm[c]
                for (i in 0 until n) {
                    val den = 1.0 + beta * otf[i]
                    workRe[i] = (oRe[i] + beta * workRe[i]) / den
                    workIm[i] = (oIm[i] + beta * workIm[i]) / den
                }
                fft2d(workRe, workIm, w, h, true, rowRe, rowIm, colRe, colIm)
                val sc = s[c]
                for (i in 0 until n) {
                    sc[i] = workRe[i].toFloat()
                }
            }

            iter += 1
            onProgress(min(1f, iter.toFloat() / totalIters.toFloat()))
            beta *= 2.0
        }

        checkCancel()
        val out = FloatArray(rgb.size)
        for (y in 0 until height) {
            val srcRow = y * w
            val dstRow = y * width
            for (x in 0 until width) {
                val src = srcRow + x
                val dst = (dstRow + x) * 3
                out[dst] = s[0][src].coerceIn(0f, 1f)
                out[dst + 1] = s[1][src].coerceIn(0f, 1f)
                out[dst + 2] = s[2][src].coerceIn(0f, 1f)
            }
        }
        return out
    }

    /** Bounded-memory tiled L0 solver so large mobile images avoid OOM. */
    fun smoothLarge(
        rgb: FloatArray,
        width: Int,
        height: Int,
        lambda: Float,
        core: Int = 384,
        halo: Int = 64,
        checkCancel: () -> Unit = {},
        onProgress: (Float, Int, Int) -> Unit = { _, _, _ -> },
    ): FloatArray {
        if (lambda == 0f) return rgb.copyOf()
        val directPixels = nextPow2(width).toLong() * nextPow2(height).toLong()
        if (directPixels <= MAX_DIRECT_FFT_PIXELS.toLong()) {
            return smooth(rgb, width, height, lambda, checkCancel) { frac ->
                onProgress(frac, 1, 1)
            }
        }
        val out = FloatArray(rgb.size)
        val cols = (width + core - 1) / core
        val rows = (height + core - 1) / core
        val total = cols * rows
        var tileIndex = 0
        var y = 0
        while (y < height) {
            var x = 0
            while (x < width) {
                checkCancel()
                val a = max(0, x - halo)
                val b = max(0, y - halo)
                val r = min(width, x + core + halo)
                val d = min(height, y + core + halo)
                val tw = r - a
                val th = d - b
                val tile = FloatArray(tw * th * 3)
                for (j in 0 until th) {
                    val srcPos = ((b + j) * width + a) * 3
                    System.arraycopy(rgb, srcPos, tile, j * tw * 3, tw * 3)
                }
                val currentTile = tileIndex
                val filtered = smooth(tile, tw, th, lambda, checkCancel) { frac ->
                    onProgress((currentTile + frac) / total.toFloat(), currentTile + 1, total)
                }
                val yEnd = min(height, y + core)
                val xEnd = min(width, x + core)
                val copyLen = (xEnd - x) * 3
                for (j in y until yEnd) {
                    val srcPos = ((j - b) * tw + (x - a)) * 3
                    val dstPos = (j * width + x) * 3
                    System.arraycopy(filtered, srcPos, out, dstPos, copyLen)
                }
                tileIndex += 1
                x += core
            }
            y += core
        }
        return out
    }
}
