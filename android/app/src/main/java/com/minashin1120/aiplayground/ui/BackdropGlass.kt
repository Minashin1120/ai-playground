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
import android.view.Window
import android.view.WindowManager
import androidx.annotation.RequiresApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
                val sheenHeight = (key.height * 0.55f).coerceAtLeast(1f)
                sheenPaint.shader = LinearGradient(
                    0f,
                    0f,
                    0f,
                    sheenHeight,
                    topColor,
                    android.graphics.Color.TRANSPARENT,
                    Shader.TileMode.CLAMP,
                )
                recording.drawRect(0f, 0f, key.width.toFloat(), sheenHeight, sheenPaint)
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

/**
 * Stronger cross-window blur radius for modal windows when frosted-glass backdrop blur is enabled,
 * leaving [baseBlur] untouched when disabled or when a modal requests no blur (`0.dp`).
 */
internal fun backdropGlassModalBlur(baseBlur: Dp, enabled: Boolean): Dp {
    if (!enabled || baseBlur <= 0.dp) return baseBlur
    return maxOf(baseBlur, 22.dp)
}

/**
 * Lightens modal scrims slightly when frosted-glass backdrop blur is enabled so the blurred app
 * content remains clearly visible behind frosted modal panels.
 */
internal fun backdropGlassScrimColor(baseColor: Color, enabled: Boolean, isLight: Boolean): Color {
    if (!enabled) return baseColor
    val scale = if (isLight) 0.60f else 0.62f
    val targetAlpha = (baseColor.alpha * scale).coerceIn(0.14f, 0.56f)
    return baseColor.copy(alpha = targetAlpha)
}

/** Applies Android 12+ cross-window blur-behind to a dialog or bottom-sheet window safely. */
internal fun applyWindowBackdropBlur(window: Window?, blurPx: Int) {
    if (window == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
    val clamped = blurPx.coerceAtLeast(0)
    runCatching {
        if (clamped > 0) window.addFlags(WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
        window.attributes = window.attributes.apply { blurBehindRadius = clamped }
    }
}

/**
 * Standard frosted-glass chrome surface (bars, banners, popovers, controls, floating pills).
 * Falls back verbatim to [fallbackColor] / [fallbackBrush] when backdrop blur is disabled.
 */
internal fun Modifier.backdropGlassSurface(
    web: WebPalette,
    fallbackColor: Color,
    glassTint: Color? = null,
    shape: Shape = RectangleShape,
    cornerRadius: Dp = 0.dp,
    blurRadius: Dp = 20.dp,
    saturation: Float = if (web.isLight) 1.25f else 1.45f,
    highlightAlpha: Float = if (web.isLight) 0.16f else 0.10f,
    fallbackBrush: Brush? = null,
    useClipFallback: Boolean = true,
): Modifier {
    val resolvedTint = glassTint ?: if (web.isLight) {
        Color.White.copy(alpha = 0.60f)
    } else {
        Color(10, 16, 32).copy(alpha = 0.56f)
    }
    return backdropGlass(
        fallbackColor = fallbackColor,
        glassTint = resolvedTint,
        shape = shape,
        cornerRadius = cornerRadius,
        blurRadius = blurRadius,
        saturation = saturation,
        highlightAlpha = highlightAlpha,
        fallbackBrush = fallbackBrush,
        useClipFallback = useClipFallback,
    )
}

/**
 * Modal panel border color: preserves [fallbackBorder] (Web's hairline border) even when
 * frosted-glass backdrop blur is enabled so the panel edge does not gain an extra gray frame.
 */
internal fun backdropGlassModalPanelBorderColor(fallbackBorder: Color): Color = fallbackBorder

/**
 * Frosted-glass modal/sheet panel surface. When backdrop blur is enabled, renders a translucent
 * tinted glass surface while keeping [fallbackBorder] unchanged so cross-window blur and
 * underlying layers show through cleanly; otherwise renders [fallbackBrush] / [fallbackColor]
 * and [fallbackBorder] unchanged.
 */
internal fun Modifier.backdropGlassModalPanel(
    web: WebPalette,
    shape: Shape,
    cornerRadius: Dp,
    fallbackColor: Color,
    fallbackBorder: Color,
    fallbackBrush: Brush? = null,
    glassTint: Color? = null,
    blurRadius: Dp = 26.dp,
): Modifier {
    val tint = glassTint ?: if (web.isLight) {
        Color.White.copy(alpha = 0.76f)
    } else {
        Color(10, 15, 30).copy(alpha = 0.72f)
    }
    return this
        .backdropGlass(
            fallbackColor = fallbackColor,
            glassTint = tint,
            shape = shape,
            cornerRadius = cornerRadius,
            blurRadius = blurRadius,
            saturation = if (web.isLight) 1.25f else 1.45f,
            highlightAlpha = if (web.isLight) 0.20f else 0.11f,
            fallbackBrush = fallbackBrush,
        )
        .clip(shape)
        .border(1.dp, backdropGlassModalPanelBorderColor(fallbackBorder), shape)
}
