package com.minashin1120.aiplayground.ui

import android.graphics.Bitmap
import android.graphics.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.caverock.androidsvg.SVG
import com.minashin1120.aiplayground.R

private const val SVG_VIEWER_MAX_ZOOM = 8f
private const val SVG_VIEWER_DOUBLE_TAP_ZOOM = 2.5f
private const val SVG_VIEWER_MAX_BITMAP_PX = 4096

/**
 * Full-screen zoomable viewer for inline `<svg>` / fenced `svg` / `mathsvg` drawings.
 * Inside Math Steps, [repairHandler] exposes the single-diagram repair button in the toolbar.
 */
@Composable
internal fun SvgViewerDialog(
    markup: String,
    diagramIndex: Int,
    repairHandler: MathSvgRepairHandler?,
    onDismiss: () -> Unit,
) {
    val svg = remember(markup) {
        if (markup.length > 300_000) null else runCatching { SVG.getFromString(markup) }.getOrNull()
    }
    var scale by remember(markup) { mutableFloatStateOf(1f) }
    var offset by remember(markup) { mutableStateOf(Offset.Zero) }
    var viewport by remember { mutableStateOf(IntSize.Zero) }
    var repairing by remember(markup) { mutableStateOf(false) }
    var repairError by remember(markup) { mutableStateOf<String?>(null) }
    var webViewFailed by remember(markup) { mutableStateOf(false) }
    val animated = remember(markup) { svgHasAnimation(markup) && svgAnimationSafe(markup) }
    val animate = LocalSvgAnimation.current && !LocalReduceMotion.current

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
        ),
    ) {
        Box(
            Modifier
                .fillMaxSize()
                .background(Color(2, 6, 16).copy(alpha = 0.96f))
                .pointerInput(Unit) { detectTapGestures { onDismiss() } }
                .safeDrawingPadding(),
        ) {
            BoxWithConstraints(
                Modifier
                    .fillMaxSize()
                    .padding(horizontal = 12.dp, vertical = 72.dp)
                    .onSizeChanged { viewport = it }
                    .pointerInput(markup) {
                        detectTapGestures(
                            onTap = { if (scale <= 1.01f) onDismiss() },
                            onDoubleTap = { tap ->
                                if (scale > 1.01f) {
                                    scale = 1f
                                    offset = Offset.Zero
                                } else {
                                    val center = Offset(viewport.width / 2f, viewport.height / 2f)
                                    val ratio = SVG_VIEWER_DOUBLE_TAP_ZOOM
                                    val raw = (center - tap) * (ratio - 1f)
                                    scale = ratio
                                    offset = clampSvgViewerOffset(raw, ratio, viewport)
                                }
                            },
                        )
                    }
                    .pointerInput(markup) {
                        awaitEachGesture {
                            awaitFirstDown(requireUnconsumed = false)
                            while (true) {
                                val event = awaitPointerEvent()
                                if (event.changes.none { it.pressed }) break
                                val zoom = event.calculateZoom()
                                val pan = event.calculatePan()
                                val pressedCount = event.changes.count { it.pressed }
                                if (pressedCount < 2 && scale <= 1.01f && zoom == 1f) continue
                                val oldScale = scale
                                val nextScale = (oldScale * zoom).coerceIn(1f, SVG_VIEWER_MAX_ZOOM)
                                val ratio = nextScale / oldScale
                                val center = Offset(viewport.width / 2f, viewport.height / 2f)
                                val focal = event.calculateCentroid() - center
                                val nextOffset = offset + pan + (focal - offset) * (1f - ratio)
                                scale = nextScale
                                offset = if (nextScale <= 1.01f) Offset.Zero
                                else clampSvgViewerOffset(nextOffset, nextScale, viewport)
                                event.changes.forEach { if (it.positionChanged()) it.consume() }
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                val maxW = constraints.maxWidth.coerceAtLeast(1)
                val maxH = constraints.maxHeight.coerceAtLeast(1)
                val density = LocalDensity.current.density
                val docSize = remember(svg) {
                    if (svg == null) null else runCatching {
                        val box = svg.documentViewBox
                        val w = svg.documentWidth.takeIf { it > 0f } ?: box?.width() ?: 300f
                        val h = svg.documentHeight.takeIf { it > 0f } ?: box?.height() ?: 150f
                        w.coerceAtLeast(1f) to h.coerceAtLeast(1f)
                    }.getOrNull()
                }
                val cardPaddingPx = (16f * density).coerceAtLeast(1f)
                val fitW = (maxW - cardPaddingPx * 2f).coerceAtLeast(1f)
                val fitH = (maxH - cardPaddingPx * 2f).coerceAtLeast(1f)
                val stageSize = remember(docSize, fitW, fitH) {
                    if (docSize == null) null else {
                        val (dw, dh) = docSize
                        val fitScale = minOf(fitW / dw, fitH / dh)
                        val w = (dw * fitScale).toInt().coerceIn(1, SVG_VIEWER_MAX_BITMAP_PX)
                        val h = (dh * fitScale).toInt().coerceIn(1, SVG_VIEWER_MAX_BITMAP_PX)
                        IntSize(w, h)
                    }
                }
                val cardShape = RoundedCornerShape(12.dp)
                Box(
                    Modifier
                        .graphicsLayer {
                            scaleX = scale
                            scaleY = scale
                            translationX = offset.x
                            translationY = offset.y
                        }
                        .clip(cardShape)
                        .background(Color(0xFFF8FAFC))
                        .border(1.dp, Color.White.copy(alpha = 0.2f), cardShape)
                        .pointerInput(Unit) { detectTapGestures { } }
                        .padding(12.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    if (animated && animate && stageSize != null && !webViewFailed) {
                        AnimatedSvg(markup, stageSize.width, stageSize.height, onError = { webViewFailed = true })
                    } else {
                        val bitmap = remember(svg, stageSize) {
                            if (svg == null || stageSize == null) return@remember null
                            runCatching {
                                // Render at up to 2x fit resolution so pinch-zoom stays crisp.
                                val renderScale = minOf(
                                    2f,
                                    SVG_VIEWER_MAX_BITMAP_PX.toFloat() / maxOf(stageSize.width, stageSize.height).coerceAtLeast(1),
                                )
                                val bw = (stageSize.width * renderScale).toInt().coerceIn(1, SVG_VIEWER_MAX_BITMAP_PX)
                                val bh = (stageSize.height * renderScale).toInt().coerceIn(1, SVG_VIEWER_MAX_BITMAP_PX)
                                svg.setDocumentWidth(bw.toFloat())
                                svg.setDocumentHeight(bh.toFloat())
                                Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).also {
                                    svg.renderToCanvas(Canvas(it))
                                }
                            }.getOrNull()
                        }
                        if (bitmap != null && stageSize != null) {
                            val dispW = with(LocalDensity.current) { stageSize.width.toDp() }
                            val dispH = with(LocalDensity.current) { stageSize.height.toDp() }
                            Image(
                                bitmap = bitmap.asImageBitmap(),
                                contentDescription = "拡大図",
                                contentScale = ContentScale.Fit,
                                modifier = Modifier.size(dispW, dispH),
                            )
                        } else {
                            Text(
                                "SVGを描画できませんでした",
                                fontSize = 13.sp,
                                color = Color(0xFF475569),
                                textAlign = TextAlign.Center,
                                modifier = Modifier.padding(horizontal = 24.dp, vertical = 18.dp),
                            )
                        }
                    }
                }
            }

            Column(
                Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 18.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val web = LocalWebPalette.current
                repairError?.let { err ->
                    Text(
                        err,
                        fontSize = 12.sp,
                        color = Color(0xFFFCA5A5),
                        textAlign = TextAlign.Center,
                        modifier = Modifier
                            .backdropGlassSurface(
                                web = web,
                                fallbackColor = Color(15, 23, 42).copy(alpha = 0.85f),
                                glassTint = Color(15, 23, 42).copy(alpha = 0.56f),
                                shape = RoundedCornerShape(10.dp),
                                cornerRadius = 10.dp,
                                blurRadius = 18.dp,
                            )
                            .clip(RoundedCornerShape(10.dp))
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                    )
                }
                Row(
                    Modifier
                        .backdropGlassSurface(
                            web = web,
                            fallbackColor = Color(13, 21, 40).copy(alpha = 0.72f),
                            glassTint = Color(13, 21, 40).copy(alpha = 0.48f),
                            shape = RoundedCornerShape(999.dp),
                            cornerRadius = 999.dp,
                            blurRadius = 20.dp,
                            saturation = 1.55f,
                            highlightAlpha = 0.16f,
                        )
                        .clip(RoundedCornerShape(999.dp))
                        .border(1.dp, Color.White.copy(alpha = 0.18f), RoundedCornerShape(999.dp))
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    if (repairHandler != null) {
                        Row(
                            Modifier
                                .clip(RoundedCornerShape(999.dp))
                                .background(if (repairing) Color(0xFFF8FAFC).copy(alpha = 0.72f) else Color(0xFFF8FAFC))
                                .clickable(enabled = !repairing, role = Role.Button) {
                                    repairing = true
                                    repairError = null
                                    repairHandler.onRepair(diagramIndex) { ok, err ->
                                        repairing = false
                                        if (ok) onDismiss()
                                        else repairError = err ?: "図を修正できませんでした"
                                    }
                                }
                                .padding(horizontal = 14.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            FaIcon(R.drawable.fa_solid_screwdriver_wrench, null, size = 13.dp, tint = Color(0xFF0F172A))
                            Text(
                                if (repairing) "図を修正しています…" else "この図を修正",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = Color(0xFF0F172A),
                            )
                        }
                    }
                    Box(
                        Modifier
                            .size(40.dp)
                            .clip(CircleShape)
                            .clickable(role = Role.Button, onClick = onDismiss)
                            .semantics { contentDescription = "閉じる" },
                        contentAlignment = Alignment.Center,
                    ) {
                        FaIcon(R.drawable.fa_solid_times, null, size = 16.dp, tint = Color(0xFFF1F5F9))
                    }
                }
            }
        }
    }
}

private fun clampSvgViewerOffset(offset: Offset, scale: Float, viewport: IntSize): Offset {
    val maxX = viewport.width * (scale - 1f) / 2f
    val maxY = viewport.height * (scale - 1f) / 2f
    return Offset(offset.x.coerceIn(-maxX, maxX), offset.y.coerceIn(-maxY, maxY))
}
