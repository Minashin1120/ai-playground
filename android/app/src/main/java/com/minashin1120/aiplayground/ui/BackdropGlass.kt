package com.minashin1120.aiplayground.ui

import android.annotation.SuppressLint
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.LinearGradient
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.RenderEffect
import android.graphics.RenderNode
import android.graphics.Shader
import android.os.Build
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.compose.foundation.background
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.minashin1120.aiplayground.isBackdropBlurSupported
import kotlin.math.roundToInt

private const val BACKDROP_GLASS_TAG = "BackdropGlass"

/** True only when the OS is Android 17 QPR2 (SDK 37.2)+ and the user opted into backdrop blur. */
internal val LocalBackdropBlurEnabled = staticCompositionLocalOf { false }

private data class BackdropGlassKey(
    val width: Int,
    val height: Int,
    val blurPx: Float,
    val saturation: Float,
    val tintArgb: Int,
    val cornerRadiusPx: Float,
    val highlightAlpha: Float,
)

private class BackdropGlassNodeHolder {
    private var node: RenderNode? = null
    private var lastKey: BackdropGlassKey? = null
    private val outline = Outline()
    private val sheenPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var effectFailedLogged = false

    @SuppressLint("NewApi")
    fun draw(
        canvas: android.graphics.Canvas,
        width: Int,
        height: Int,
        blurPx: Float,
        saturation: Float,
        tintArgb: Int,
        cornerRadiusPx: Float,
        highlightAlpha: Float,
    ): Boolean {
        if (width <= 0 || height <= 0) return false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val key = BackdropGlassKey(width, height, blurPx, saturation, tintArgb, cornerRadiusPx, highlightAlpha)
        val renderNode = node ?: RenderNode("BackdropGlass").also { node = it }
        if (key != lastKey || !renderNode.hasDisplayList()) {
            val applied = updateNode(renderNode, key)
            if (!applied) return false
            lastKey = key
        }
        canvas.drawRenderNode(renderNode)
        return true
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private fun updateNode(renderNode: RenderNode, key: BackdropGlassKey): Boolean {
        renderNode.setPosition(0, 0, key.width, key.height)
        val clampedRadius = key.cornerRadiusPx.coerceIn(0f, minOf(key.width, key.height) / 2f)
        if (clampedRadius > 0f) {
            outline.setRoundRect(0, 0, key.width, key.height, clampedRadius)
        } else {
            outline.setRect(0, 0, key.width, key.height)
        }
        outline.alpha = 1f
        renderNode.setOutline(outline)
        renderNode.setClipToOutline(true)
        val effect = buildBackdropEffect(key.blurPx, key.saturation)
        if (!applyBackdropRenderEffect(renderNode, effect)) {
            if (!effectFailedLogged) {
                effectFailedLogged = true
                Log.w(BACKDROP_GLASS_TAG, "setBackdropRenderEffect unavailable or failed; using tinted fallback")
            }
            return false
        }
        val recording = renderNode.beginRecording(key.width, key.height)
        try {
            // Draw the frosted tint inside the RenderNode so HWUI always composites the node and
            // applies the tint after blurring the backdrop.
            recording.drawColor(key.tintArgb)
            if (key.highlightAlpha > 0f) {
                val topColor = android.graphics.Color.argb(
                    (key.highlightAlpha.coerceIn(0f, 1f) * 255f).roundToInt(),
                    255,
                    255,
                    255,
                )
                sheenPaint.shader = LinearGradient(
                    0f,
                    0f,
                    0f,
                    key.height.toFloat(),
                    topColor,
                    android.graphics.Color.TRANSPARENT,
                    Shader.TileMode.CLAMP,
                )
                recording.drawRect(0f, 0f, key.width.toFloat(), key.height.toFloat(), sheenPaint)
            }
        } finally {
            renderNode.endRecording()
        }
        return true
    }

    fun release() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            node?.discardDisplayList()
        }
        node = null
        lastKey = null
    }
}

@SuppressLint("NewApi")
private fun buildBackdropEffect(blurPx: Float, saturation: Float): RenderEffect {
    val safeBlur = blurPx.coerceAtLeast(1f)
    val blur = RenderEffect.createBlurEffect(safeBlur, safeBlur, Shader.TileMode.CLAMP)
    if (kotlin.math.abs(saturation - 1f) < 0.01f) return blur
    val matrix = ColorMatrix().apply { setSaturation(saturation) }
    val colorFilter = RenderEffect.createColorFilterEffect(ColorMatrixColorFilter(matrix))
    return RenderEffect.createChainEffect(colorFilter, blur)
}

@SuppressLint("NewApi")
private fun applyBackdropRenderEffect(renderNode: RenderNode, effect: RenderEffect?): Boolean {
    if (!isBackdropBlurSupported()) return false
    return runCatching {
        renderNode.setBackdropRenderEffect(effect)
        true
    }.getOrElse { error ->
        Log.w(BACKDROP_GLASS_TAG, "setBackdropRenderEffect failed: ${error.javaClass.simpleName}")
        false
    }
}

/**
 * Applies Android 17 QPR2 (SDK 37.2) frosted-glass backdrop blur behind this surface when the user
 * opted in and the running OS supports it. Falls back to [fallbackColor] (or [fallbackBrush])
 * otherwise and on software canvases (such as Robolectric screenshots).
 */
internal fun Modifier.backdropGlass(
    fallbackColor: Color,
    glassTint: Color,
    shape: Shape = RectangleShape,
    cornerRadius: Dp = 0.dp,
    blurRadius: Dp = 24.dp,
    saturation: Float = 1.35f,
    highlightAlpha: Float = 0.08f,
    fallbackBrush: Brush? = null,
    useClipFallback: Boolean = true,
): Modifier = composed {
    val enabled = LocalBackdropBlurEnabled.current && isBackdropBlurSupported()
    if (!enabled) {
        val base = if (useClipFallback) this.clip(shape) else this
        return@composed if (fallbackBrush != null) base.background(fallbackBrush, shape)
        else base.background(fallbackColor, shape)
    }
    val holder = remember { BackdropGlassNodeHolder() }
    DisposableEffect(holder) {
        onDispose { holder.release() }
    }
    val tintArgb = glassTint.toArgb()
    this.drawWithCache {
        val blurPx = blurRadius.toPx()
        val radiusPx = cornerRadius.toPx()
        val fallbackRadius = CornerRadius(radiusPx, radiusPx)
        onDrawBehind {
            val nativeCanvas = drawContext.canvas.nativeCanvas
            val drawn = if (nativeCanvas.isHardwareAccelerated) {
                holder.draw(
                    canvas = nativeCanvas,
                    width = size.width.roundToInt(),
                    height = size.height.roundToInt(),
                    blurPx = blurPx,
                    saturation = saturation,
                    tintArgb = tintArgb,
                    cornerRadiusPx = radiusPx,
                    highlightAlpha = highlightAlpha,
                )
            } else {
                false
            }
            if (!drawn) {
                if (radiusPx > 0f) {
                    drawRoundRect(color = glassTint, cornerRadius = fallbackRadius)
                } else {
                    drawRect(color = glassTint)
                }
            }
        }
    }
}
