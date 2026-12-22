package com.minashin1120.aiplayground.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Canvas as AndroidCanvas
import android.graphics.Paint as AndroidPaint
import android.graphics.Rect as AndroidRect
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.asAndroidPath
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.util.ArrayDeque
import kotlin.math.max
import kotlin.math.min

/** One undoable edit, replayed onto the marker layer (Web `saveMarkerHistory` snapshots). */
internal sealed interface MarkerOp {
    data class StrokeOp(val points: List<MarkerPoint>, val width: Float, val color: Color) : MarkerOp
    data class FillOp(val spans: IntArray) : MarkerOp
    data class MosaicOp(val rect: MarkerRect, val block: Int) : MarkerOp
    data class RotateOp(val turns: Int) : MarkerOp
    data object ClearOp : MarkerOp
}

/** Web `ctx.quadraticCurveTo` smoothing through the stroke points. */
private fun strokePath(points: List<MarkerPoint>): Path = Path().apply {
    if (points.isEmpty()) return@apply
    moveTo(points[0].x, points[0].y)
    when {
        points.size == 1 -> Unit
        points.size == 2 -> lineTo(points[1].x, points[1].y)
        else -> {
            for (i in 1 until points.size - 2) {
                val p = points[i]
                val n = points[i + 1]
                quadraticTo(p.x, p.y, (p.x + n.x) / 2, (p.y + n.y) / 2)
            }
            val secondLast = points[points.size - 2]
            val last = points.last()
            quadraticTo(secondLast.x, secondLast.y, last.x, last.y)
        }
    }
}

private fun colorOf(hex: String, alpha: Float): Color =
    Color(android.graphics.Color.parseColor(normalizeMarkerHex(hex))).copy(alpha = alpha.coerceIn(0.001f, 1f))

/** Draws [op] onto the marker layer; a mosaic samples the image with the layer on top (Web `getMosaicSourceImageData`). */
private fun drawOp(layer: Bitmap, base: Bitmap, op: MarkerOp) {
    val canvas = AndroidCanvas(layer)
    when (op) {
        is MarkerOp.StrokeOp -> {
            val paint = AndroidPaint(AndroidPaint.ANTI_ALIAS_FLAG).apply {
                color = android.graphics.Color.argb((op.color.alpha * 255).toInt(), (op.color.red * 255).toInt(),
                    (op.color.green * 255).toInt(), (op.color.blue * 255).toInt())
                strokeWidth = op.width
                strokeCap = AndroidPaint.Cap.ROUND
                strokeJoin = AndroidPaint.Join.ROUND
            }
            if (op.points.size == 1) {
                paint.style = AndroidPaint.Style.FILL
                canvas.drawCircle(op.points[0].x, op.points[0].y, op.width / 2, paint)
            } else {
                paint.style = AndroidPaint.Style.STROKE
                canvas.drawPath(strokePath(op.points).asAndroidPath(), paint)
            }
        }
        is MarkerOp.MosaicOp -> {
            val source = base.copy(Bitmap.Config.ARGB_8888, true)
            AndroidCanvas(source).drawBitmap(layer, 0f, 0f, null)
            val paint = AndroidPaint()
            mosaicCells(op.rect, op.block, layer.width, layer.height).forEach { (x, y, w, h) ->
                val cx = (x + w / 2).coerceIn(0, layer.width - 1)
                val cy = (y + h / 2).coerceIn(0, layer.height - 1)
                paint.color = source.getPixel(cx, cy) or (0xFF shl 24)
                canvas.drawRect(x.toFloat(), y.toFloat(), (x + w).toFloat(), (y + h).toFloat(), paint)
            }
            source.recycle()
        }
        is MarkerOp.FillOp -> {
            val paint = AndroidPaint().apply { color = android.graphics.Color.WHITE }
            var i = 0
            while (i + 2 < op.spans.size) {
                val y = op.spans[i]
                canvas.drawRect(op.spans[i + 1].toFloat(), y.toFloat(), op.spans[i + 2].toFloat(), (y + 1).toFloat(), paint)
                i += 3
            }
        }
        is MarkerOp.RotateOp -> Unit // The whole composite is rotated, including the crop and marker layer.
        MarkerOp.ClearOp -> canvas.drawColor(android.graphics.Color.TRANSPARENT, android.graphics.PorterDuff.Mode.CLEAR)
    }
}

/**
 * Web `#marker-modal` (`openMarkerModalForRow` / `saveMarkerToRow`): marker, mosaic and crop on an upload
 * row's image with two-finger zoom. "保存して反映" hands back the edited PNG at the image's own size.
 */
@Composable
internal fun ImageMarkerEditor(
    attachment: Attachment,
    loader: FileBytesLoader?,
    maskMode: Boolean = false,
    onDismiss: () -> Unit,
    onSave: (png: ByteArray, attachOriginal: Boolean) -> Unit,
    onError: (String) -> Unit,
) {
    val web = LocalWebPalette.current
    val density = LocalDensity.current.density
    var image by remember { mutableStateOf<Bitmap?>(null) }
    var originalSize by remember { mutableStateOf(0 to 0) }
    LaunchedEffect(attachment.reference) {
        val bytes = runCatching { loader?.invoke(attachment.reference, false, 40L * 1024 * 1024) }.getOrNull()
        val decoded = bytes?.let { data -> withContext(Dispatchers.Default) { decodeForEditing(data) } }
        if (decoded == null) { onError("画像が読み込めませんでした"); onDismiss() } else {
            image = decoded.bitmap
            originalSize = decoded.width to decoded.height
        }
    }
    var mode by remember { mutableStateOf(MarkerMode.DRAW) }
    var autoFill by remember(attachment.reference, maskMode) { mutableStateOf(false) }
    var autoFillTolerance by remember { mutableFloatStateOf(32f) }
    var brushSize by remember { mutableFloatStateOf(16f) }
    var colorHex by remember { mutableStateOf(MARKER_DEFAULT_COLOR) }
    var opacityPct by remember { mutableDoubleStateOf(60.0) }
    var attachOriginal by remember { mutableStateOf(attachment.attachOriginal) }
    var pickingColor by remember { mutableStateOf(false) }
    var saving by remember { mutableStateOf(false) }
    var filling by remember { mutableStateOf(false) }
    val editorScope = rememberCoroutineScope()
    val history = remember { mutableStateListOf<MarkerOp>() }
    // Web keeps 40 snapshots: edits older than the last 39 can no longer be undone.
    var undoFloor by remember { mutableIntStateOf(0) }
    val push: (MarkerOp) -> Unit = { op ->
        history += op
        undoFloor = max(undoFloor, history.size - (MARKER_HISTORY_LIMIT - 1))
    }
    var cropRect by remember { mutableStateOf<MarkerRect?>(null) }
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    val resetView = { scale = 1f; offset = Offset.Zero }
    val rotation = markerQuarterTurns(history.filterIsInstance<MarkerOp.RotateOp>().sumOf { it.turns })
    var canvasSize by remember { mutableStateOf<Pair<Int, Int>?>(null) }

    val phone = LocalConfiguration.current.screenWidthDp < 768
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (maskMode) "マスク作成" else "画像編集") },
        text = {
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        val source = image
        val stageShape = RoundedCornerShape(14.dp)
        val screenH = LocalConfiguration.current.screenHeightDp.dp
        BoxWithConstraints(
            Modifier.fillMaxWidth().padding(bottom = 16.dp).clip(stageShape).background(if (web.isLight) Color(0xFFF1F5F9) else Color(0xFF080D1D))
                .border(1.dp, web.line, stageShape).padding(if (phone) 8.dp else 10.dp)
                .then(if (mode == MarkerMode.CROP) Modifier.systemGestureExclusion() else Modifier),
            contentAlignment = Alignment.Center,
        ) {
            val areaW = constraints.maxWidth.toFloat()
            val areaMaxH = screenH.value * density * (if (phone) 0.52f else 0.58f)
            if (source == null) {
                Box(Modifier.fillMaxWidth().height(200.dp), contentAlignment = Alignment.Center) {
                    Text("読み込み中...", fontSize = 12.sp, color = Tw.gray400)
                }
                return@BoxWithConstraints
            }
            // Keep edit coordinates stable while rotating; gestures are mapped back into this canvas.
            val (canvasW, canvasH) = remember(source) {
                val fit = min(min(1f, areaW / (source.width * density)), areaMaxH / (source.height * density)) * density
                max(1, (source.width * fit).toInt()) to max(1, (source.height * fit).toInt())
            }
            val rotatedW = (if (rotation % 2 == 0) canvasW else canvasH).toFloat()
            val rotatedH = (if (rotation % 2 == 0) canvasH else canvasW).toFloat()
            val viewFit = min(1f, min(areaW / rotatedW, areaMaxH / rotatedH))
            val renderScale = scale * viewFit
            val rotationOrigin = rotateMarkerPoint(MarkerPoint(0f, 0f), canvasW.toFloat(), canvasH.toFloat(), rotation)
            val base = remember(source, canvasW, canvasH) { Bitmap.createScaledBitmap(source, canvasW, canvasH, true) }
            val layer = remember(canvasW, canvasH) { Bitmap.createBitmap(canvasW, canvasH, Bitmap.Config.ARGB_8888) }
            SideEffect { canvasSize = canvasW to canvasH }
            var layerVersion by remember { mutableIntStateOf(0) }
            // Replays the edits since the last 消去 whenever the history changes (undo included).
            LaunchedEffect(history.size, history.lastOrNull(), layer) {
                layer.eraseColor(android.graphics.Color.TRANSPARENT)
                val start = history.indexOfLast { it == MarkerOp.ClearOp } + 1
                history.drop(start).forEach { drawOp(layer, base, it) }
                layerVersion += 1
            }
            LaunchedEffect(mode, canvasW, canvasH) {
                val rect = cropRect
                if (mode == MarkerMode.CROP && (rect == null || rect.w <= 1 || rect.h <= 1)) cropRect = MarkerRect(0f, 0f, canvasW.toFloat(), canvasH.toFloat())
            }
            val livePoints = remember { mutableStateListOf<MarkerPoint>() }
            var liveMosaic by remember { mutableStateOf<MarkerRect?>(null) }
            val stageW = areaW
            val stageH = rotatedH * viewFit
            val originX = (stageW - rotatedW * viewFit) / 2
            fun toCanvas(p: Offset) = rotateMarkerPoint(
                MarkerPoint((p.x - originX - offset.x) / (scale * viewFit), (p.y - offset.y) / (scale * viewFit)),
                rotatedW, rotatedH, -rotation,
            )
            fun clampOffset(next: Offset): Offset {
                val (x, y) = clampMarkerOffset(scale, next.x, next.y, stageW, stageH, rotatedW * viewFit, rotatedH * viewFit)
                return Offset(x, y)
            }
            val brushPx = brushSize * density
            Box(
                Modifier.fillMaxWidth().height(with(LocalDensity.current) { stageH.toDp() })
                    .pointerInput(mode, maskMode, autoFill, autoFillTolerance, filling, brushPx, colorHex, opacityPct, canvasW, canvasH, rotation, viewFit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            if (saving || filling) return@awaitEachGesture
                            var pinching = false
                            var cropMode = "move"
                            var cropStart: MarkerRect? = null
                            val start = toCanvas(down.position)
                            val startInsideImage = start.x >= 0f && start.y >= 0f && start.x < canvasW && start.y < canvasH
                            val activeSingleDrag = mode == MarkerMode.CROP || startInsideImage
                            var autoPoint: MarkerPoint? = null
                            var last = start
                            if (mode == MarkerMode.CROP) {
                                val rect = cropRect ?: MarkerRect(0f, 0f, canvasW.toFloat(), canvasH.toFloat())
                                cropStart = rect
                                val cropHandlePx = (MARKER_HANDLE_RADIUS * density) / max(0.001f, scale * viewFit)
                                cropMode = cropHitTest(start, rect, cropHandlePx)
                                ActivityLog.log("change", "control" to "marker-crop", "marker" to true)
                            } else if (startInsideImage) when (mode) {
                                MarkerMode.DRAW -> {
                                    livePoints.clear()
                                    if (maskMode && autoFill) autoPoint = start else appendStrokePoint(livePoints, start, brushPx)
                                }
                                MarkerMode.MOSAIC -> liveMosaic = mosaicRectAt(start, brushPx)
                                MarkerMode.CROP -> Unit
                            }
                            down.consume()
                            while (true) {
                                val event = awaitPointerEvent()
                                val pressed = event.changes.filter { it.pressed }
                                if (pressed.isEmpty()) break
                                if (pressed.size >= 2) {
                                    if (!pinching) { pinching = true; livePoints.clear(); liveMosaic = null }
                                    scale = (scale * event.calculateZoom()).coerceIn(1f, MARKER_MAX_SCALE)
                                    offset = clampOffset(offset + event.calculatePan())
                                } else if (!pinching && activeSingleDrag) {
                                    val p = toCanvas(pressed[0].position)
                                    last = p
                                    when (mode) {
                                        MarkerMode.DRAW -> if (!(maskMode && autoFill)) appendStrokePoint(livePoints, p, brushPx)
                                        MarkerMode.MOSAIC -> liveMosaic = normalizeMosaicRect(start, p)
                                        MarkerMode.CROP -> cropStart?.let { rect ->
                                            cropRect = dragCropRect(cropMode, rect, start, p, canvasW.toFloat(), canvasH.toFloat(),
                                                MARKER_MIN_CROP_SIZE * density)
                                        }
                                    }
                                }
                                event.changes.forEach { it.consume() }
                            }
                            if (!pinching && startInsideImage) when (mode) {
                                MarkerMode.DRAW -> if (maskMode && autoFill && autoPoint != null) {
                                    val point = checkNotNull(autoPoint)
                                    editorScope.launch {
                                        filling = true
                                        try {
                                            val spans = withContext(Dispatchers.Default) {
                                                findSimilarColorSpans(base, point.x.toInt(), point.y.toInt(), autoFillTolerance.toInt())
                                            }
                                            if (spans == null) onError("範囲が複雑です。許容差を下げてください")
                                            else if (spans.isNotEmpty()) push(MarkerOp.FillOp(spans))
                                        } finally {
                                            filling = false
                                        }
                                    }
                                } else if (livePoints.isNotEmpty()) {
                                    val strokeColor = if (maskMode) Color.White else colorOf(colorHex, (opacityPct / 100).toFloat())
                                    push(MarkerOp.StrokeOp(livePoints.toList(), brushPx, strokeColor))
                                }
                                MarkerMode.MOSAIC -> {
                                    var rect = normalizeMosaicRect(start, last)
                                    if (rect.w < 2 || rect.h < 2) rect = mosaicRectAt(start, brushPx)
                                    push(MarkerOp.MosaicOp(rect, mosaicBlockSize(brushPx)))
                                }
                                MarkerMode.CROP -> Unit
                            }
                            livePoints.clear()
                            liveMosaic = null
                        }
                    },
            ) {
                Box(
                    Modifier.offset { androidx.compose.ui.unit.IntOffset(originX.toInt(), 0) }
                        .wrapContentSize(Alignment.TopStart, unbounded = true)
                        .size(with(LocalDensity.current) { canvasW.toDp() }, with(LocalDensity.current) { canvasH.toDp() })
                        .graphicsLayer {
                            transformOrigin = TransformOrigin(0f, 0f)
                            scaleX = renderScale; scaleY = renderScale
                            rotationZ = rotation * 90f
                            translationX = offset.x + rotationOrigin.x * renderScale
                            translationY = offset.y + rotationOrigin.y * renderScale
                        },
                ) {
                    Image(base.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
                    Canvas(Modifier.fillMaxSize()) {
                        layerVersion.let { drawImage(layer.asImageBitmap()) }
                        if (livePoints.isNotEmpty()) {
                            val color = if (maskMode) Color.White else colorOf(colorHex, (opacityPct / 100).toFloat())
                            if (livePoints.size == 1) drawCircle(color, brushPx / 2, Offset(livePoints[0].x, livePoints[0].y))
                            else drawPath(strokePath(livePoints), color, style = Stroke(brushPx, cap = StrokeCap.Round, join = StrokeJoin.Round))
                        }
                        val visible = history.drop(history.indexOfLast { it == MarkerOp.ClearOp } + 1)
                        drawMarkerOverlay(mode, cropRect, visible.filterIsInstance<MarkerOp.MosaicOp>().map { it.rect }, liveMosaic, renderScale)
                    }
                }
            }
        }
        MarkerToolbar(
            mode = mode, onMode = { if (!maskMode) mode = it }, maskMode = maskMode,
            autoFill = autoFill, onAutoFill = { autoFill = it }, tolerance = autoFillTolerance,
            onTolerance = { autoFillTolerance = it },
            size = brushSize, onSize = { brushSize = it },
            colorHex = colorHex, onColor = { colorHex = normalizeMarkerHex(it) }, onPickColor = { pickingColor = true },
            opacityPct = opacityPct, onOpacity = { opacityPct = clampMarkerOpacityPct(it) },
            attachOriginal = attachOriginal, onAttachOriginal = { attachOriginal = it },
            onResetView = resetView,
            onResetCrop = { canvasSize?.let { (w, h) -> cropRect = MarkerRect(0f, 0f, w.toFloat(), h.toFloat()) } },
            onUndo = {
                if (!saving && !filling && history.size > undoFloor) {
                    if (history.removeAt(history.lastIndex) is MarkerOp.RotateOp) resetView()
                }
            },
            onRotate = { turns ->
                if (!saving && !filling && image != null) {
                    push(MarkerOp.RotateOp(turns))
                    resetView()
                    ActivityLog.log("change", "control" to "marker-modal", "marker" to true)
                }
            },
            onClear = { if (!saving && !filling) push(MarkerOp.ClearOp) },
            saving = saving || filling,
            onSave = save@{
                val original = image ?: return@save
                val edited = canvasSize ?: return@save
                if (saving || filling) return@save
                saving = true
                val ops = history.toList()
                if (maskMode && ops.drop(ops.indexOfLast { it == MarkerOp.ClearOp } + 1).none { it is MarkerOp.StrokeOp || it is MarkerOp.FillOp }) {
                    onError("削除する範囲を白く塗ってください")
                    saving = false
                    return@save
                }
                val crop = cropRect
                ActivityLog.log("state", "marker" to true, "phase" to "start")
                onSaveRequest(original, ops, crop, edited, maskMode, originalSize) { png ->
                    ActivityLog.log("state", "marker" to true, "phase" to if (png == null) "error" else "done")
                    saving = false
                    if (png == null) onError(if (maskMode) "マスク画像の生成に失敗しました" else "編集画像の生成に失敗しました") else onSave(png, attachOriginal)
                }
            },
        )
        }
        },
        confirmButton = {},
        showFooter = false,
        icon = if (maskMode) R.drawable.fa_solid_mask else R.drawable.fa_solid_highlighter,
        subtitle = if (maskMode) "マスクとして削除する範囲を指定" else "マーカー・モザイク・トリミング",
        tone = WebModalTone.Warn,
        fillHeight = true,
        panelMaxWidth = 760.dp,
    )
    ModalHost(pickingColor) {
        ColorPickerDialog(colorHex, onDismiss = { pickingColor = false }) { picked ->
            colorHex = normalizeMarkerHex(picked)
            pickingColor = false
        }
    }
}

private fun onSaveRequest(
    original: Bitmap, ops: List<MarkerOp>, crop: MarkerRect?, canvasSize: Pair<Int, Int>, maskMode: Boolean,
    outputSize: Pair<Int, Int>, done: (ByteArray?) -> Unit,
) {
    // Rendering runs on a plain thread so the dialog stays responsive while a large image is encoded.
    Thread {
        val result = runCatching {
            if (maskMode) renderMask(ops, canvasSize, outputSize)
            else renderEdited(original, ops, crop, canvasSize)
        }.getOrNull()
        android.os.Handler(android.os.Looper.getMainLooper()).post { done(result) }
    }.start()
}

private fun findSimilarColorSpans(bitmap: Bitmap, seedX: Int, seedY: Int, tolerance: Int): IntArray? {
    val width = bitmap.width
    val height = bitmap.height
    if (seedX !in 0 until width || seedY !in 0 until height) return IntArray(0)
    val pixels = IntArray(width * height)
    bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
    val seed = pixels[seedY * width + seedX]
    if ((seed ushr 24) < 16) return IntArray(0)
    val red = (seed shr 16) and 0xFF
    val green = (seed shr 8) and 0xFF
    val blue = seed and 0xFF
    val limit = tolerance.coerceIn(0, 100)
    fun matches(index: Int): Boolean {
        val color = pixels[index]
        if ((color ushr 24) < 16) return false
        return maxOf(kotlin.math.abs(((color shr 16) and 0xFF) - red),
            kotlin.math.abs(((color shr 8) and 0xFF) - green), kotlin.math.abs((color and 0xFF) - blue)) <= limit
    }
    val visited = ByteArray(width * height)
    val pending = ArrayDeque<Int>()
    val maxSpans = 100_000
    val spans = IntArray(maxSpans * 3)
    var spanCount = 0
    val seedIndex = seedY * width + seedX
    visited[seedIndex] = 1
    pending.addLast(seedIndex)
    while (pending.isNotEmpty()) {
        val index = pending.removeLast()
        if (visited[index].toInt() == 2 || !matches(index)) continue
        val y = index / width
        var left = index % width
        var right = left
        while (left > 0 && visited[y * width + left - 1].toInt() != 2 && matches(y * width + left - 1)) left--
        while (right + 1 < width && visited[y * width + right + 1].toInt() != 2 && matches(y * width + right + 1)) right++
        for (x in left..right) visited[y * width + x] = 2
        if (spanCount >= maxSpans) return null
        val spanOffset = spanCount * 3
        spans[spanOffset] = y
        spans[spanOffset + 1] = left
        spans[spanOffset + 2] = right + 1
        spanCount++
        for (nextY in intArrayOf(y - 1, y + 1)) {
            if (nextY !in 0 until height) continue
            var x = left
            while (x <= right) {
                val nextIndex = nextY * width + x
                if (visited[nextIndex].toInt() == 0 && matches(nextIndex)) {
                    visited[nextIndex] = 1
                    pending.addLast(nextIndex)
                    while (x + 1 <= right && visited[nextY * width + x + 1].toInt() == 0 && matches(nextY * width + x + 1)) {
                        x++
                        visited[nextY * width + x] = 1
                    }
                }
                x++
            }
        }
    }
    return spans.copyOf(spanCount * 3)
}

private fun renderMask(ops: List<MarkerOp>, canvasSize: Pair<Int, Int>, outputSize: Pair<Int, Int>): ByteArray {
    require(outputSize.first > 0 && outputSize.second > 0)
    val layer = Bitmap.createBitmap(canvasSize.first, canvasSize.second, Bitmap.Config.ARGB_8888)
    var output: Bitmap? = null
    try {
        layer.eraseColor(android.graphics.Color.TRANSPARENT)
        val start = ops.indexOfLast { it == MarkerOp.ClearOp } + 1
        ops.drop(start).forEach { op -> if (op is MarkerOp.StrokeOp || op is MarkerOp.FillOp) drawOp(layer, layer, op) }
        output = Bitmap.createBitmap(outputSize.first, outputSize.second, Bitmap.Config.ARGB_8888)
        val rendered = checkNotNull(output)
        rendered.eraseColor(android.graphics.Color.BLACK)
        AndroidCanvas(rendered).drawBitmap(layer, null, AndroidRect(0, 0, rendered.width, rendered.height), AndroidPaint(AndroidPaint.FILTER_BITMAP_FLAG))
        return ByteArrayOutputStream().use { stream ->
            check(rendered.compress(Bitmap.CompressFormat.PNG, 100, stream))
            stream.toByteArray()
        }
    } finally {
        output?.recycle()
        layer.recycle()
    }
}

/**
 * Web `saveMarkerToRow`: the image at its own size with the marker layer scaled over it, then the crop.
 * The layer is rebuilt at the size it was edited at from the recorded edits.
 */
internal fun renderEdited(original: Bitmap, ops: List<MarkerOp>, crop: MarkerRect?, canvasSize: Pair<Int, Int>): ByteArray {
    val rotation = markerQuarterTurns(ops.filterIsInstance<MarkerOp.RotateOp>().sumOf { it.turns })
    val (cw, ch) = canvasSize
    val base = Bitmap.createScaledBitmap(original, cw, ch, true)
    val layer = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888)
    var out: Bitmap? = null
    try {
        val start = ops.indexOfLast { it == MarkerOp.ClearOp } + 1
        ops.drop(start).forEach { drawOp(layer, base, it) }
        var rendered = original.copy(Bitmap.Config.ARGB_8888, true)
        out = rendered
        val paint = AndroidPaint(AndroidPaint.FILTER_BITMAP_FLAG)
        AndroidCanvas(rendered).drawBitmap(layer, null, AndroidRect(0, 0, rendered.width, rendered.height), paint)
        if (crop != null && !isFullCrop(crop, cw.toFloat(), ch.toFloat())) {
            val (cx, cy, w, h) = cropToImage(crop, cw.toFloat(), ch.toFloat(), rendered.width, rendered.height)
            val cropped = Bitmap.createBitmap(rendered, cx, cy, w, h)
            if (cropped !== rendered) rendered.recycle()
            rendered = cropped
            out = rendered
        }
        if (rotation != 0) {
            val rotated = Bitmap.createBitmap(rendered, 0, 0, rendered.width, rendered.height,
                Matrix().apply { postRotate(rotation * 90f) }, false)
            if (rotated !== rendered) rendered.recycle()
            rendered = rotated
            out = rendered
        }
        return ByteArrayOutputStream().use { stream ->
            check(rendered.compress(Bitmap.CompressFormat.PNG, 100, stream))
            stream.toByteArray()
        }
    } finally {
        out?.recycle()
        layer.recycle()
        if (base !== original) base.recycle()
    }
}

/** Decodes at most 4096px on the long side so a large photo cannot exhaust memory. */
private data class DecodedMarkerImage(val bitmap: Bitmap, val width: Int, val height: Int)

private fun decodeForEditing(bytes: ByteArray): DecodedMarkerImage? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
    var sample = 1
    while (max(bounds.outWidth, bounds.outHeight) / sample > 4096) sample *= 2
    val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, BitmapFactory.Options().apply { inSampleSize = sample }) ?: return null
    return DecodedMarkerImage(bitmap, bounds.outWidth, bounds.outHeight)
}

/** Web `renderCropOverlay`: the dimmed outside of the crop, its frame, and the mosaic areas in mosaic mode. */
private fun DrawScope.drawMarkerOverlay(mode: MarkerMode, crop: MarkerRect?, mosaics: List<MarkerRect>, preview: MarkerRect?, renderScale: Float = 1f) {
    fun frame(rect: MarkerRect, stroke: Color, fill: Color? = null, dashed: Boolean = false) {
        val topLeft = Offset(max(0f, rect.x), max(0f, rect.y))
        val area = Size(max(1f, rect.w), max(1f, rect.h))
        if (fill != null) drawRect(fill, topLeft, area)
        drawRect(stroke, topLeft, area, style = Stroke(2.dp.toPx(),
            pathEffect = if (dashed) PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())) else null))
    }
    if (crop != null && (mode == MarkerMode.CROP || !isFullCrop(crop, size.width, size.height))) {
        val dim = Color.Black.copy(alpha = 0.35f)
        drawRect(dim, Offset.Zero, Size(size.width, crop.y))
        drawRect(dim, Offset(0f, crop.bottom), Size(size.width, size.height - crop.bottom))
        drawRect(dim, Offset(0f, crop.y), Size(crop.x, crop.h))
        drawRect(dim, Offset(crop.right, crop.y), Size(size.width - crop.right, crop.h))
        val handleColor = Color(250, 204, 21)
        frame(crop, handleColor.copy(alpha = if (mode == MarkerMode.CROP) 0.9f else 0.4f))
        if (mode == MarkerMode.CROP) {
            val s = max(0.001f, renderScale)
            val left = max(0f, crop.x)
            val top = max(0f, crop.y)
            val right = min(size.width, crop.right)
            val bottom = min(size.height, crop.bottom)
            val w = max(1f, right - left)
            val h = max(1f, bottom - top)
            val outlineColor = Color.Black.copy(alpha = 0.65f)
            val outlineW = 1.5.dp.toPx() / s
            val cornerRadius = 5.5.dp.toPx() / s
            val edgeRadius = 4.dp.toPx() / s
            val cx = (left + right) / 2f
            val cy = (top + bottom) / 2f
            fun drawKnob(center: Offset, radius: Float) {
                drawCircle(handleColor, radius, center)
                drawCircle(outlineColor, radius, center, style = Stroke(outlineW))
            }
            // Four corner knobs
            drawKnob(Offset(left, top), cornerRadius)
            drawKnob(Offset(right, top), cornerRadius)
            drawKnob(Offset(left, bottom), cornerRadius)
            drawKnob(Offset(right, bottom), cornerRadius)
            // Four edge midpoint knobs when the crop box is large enough not to overlap corners
            if (w > cornerRadius * 6f) {
                drawKnob(Offset(cx, top), edgeRadius)
                drawKnob(Offset(cx, bottom), edgeRadius)
            }
            if (h > cornerRadius * 6f) {
                drawKnob(Offset(left, cy), edgeRadius)
                drawKnob(Offset(right, cy), edgeRadius)
            }
        }
    }
    if (mode != MarkerMode.MOSAIC) return
    mosaics.forEach { frame(it, Color(250, 204, 21).copy(alpha = 0.9f), Color(250, 204, 21).copy(alpha = 0.10f)) }
    preview?.let { frame(it, Color(56, 189, 248).copy(alpha = 0.95f), Color(56, 189, 248).copy(alpha = 0.14f), dashed = true) }
}

/** `#marker-toolbar`. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun MarkerToolbar(
    mode: MarkerMode, onMode: (MarkerMode) -> Unit,
    maskMode: Boolean,
    autoFill: Boolean, onAutoFill: (Boolean) -> Unit, tolerance: Float, onTolerance: (Float) -> Unit,
    size: Float, onSize: (Float) -> Unit,
    colorHex: String, onColor: (String) -> Unit, onPickColor: () -> Unit,
    opacityPct: Double, onOpacity: (Double) -> Unit,
    attachOriginal: Boolean, onAttachOriginal: (Boolean) -> Unit,
    onResetView: () -> Unit, onResetCrop: () -> Unit, onUndo: () -> Unit, onClear: () -> Unit, onRotate: (Int) -> Unit,
    saving: Boolean, onSave: () -> Unit,
) {
    val web = LocalWebPalette.current
    val yellow = Color(0xFFFACC15)
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        if (!maskMode) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(MarkerMode.DRAW to "マーカー", MarkerMode.MOSAIC to "モザイク", MarkerMode.CROP to "トリミング").forEach { (tool, label) ->
                val active = tool == mode
                val shape = RoundedCornerShape(4.dp)
                Text(label, fontSize = 11.sp, color = if (active) Color(0xFFFDE68A) else web.twText(Color(0xFFE5E7EB)),
                    modifier = Modifier.clip(shape)
                        .background(if (active) Color(250, 204, 21).copy(alpha = 0.2f) else web.twBg(Color(55, 65, 81), 0.85f))
                        .border(1.dp, if (active) Color(250, 204, 21).copy(alpha = 0.5f) else Color(107, 114, 128).copy(alpha = 0.5f), shape)
                        .clickable(role = Role.Button) { onMode(tool) }.padding(horizontal = 12.dp, vertical = 4.dp))
            }
        }
        if (maskMode) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(false to "ブラシ", true to "自動塗り").forEach { (selected, label) ->
                val active = autoFill == selected
                val shape = RoundedCornerShape(4.dp)
                Text(label, fontSize = 11.sp, color = if (active) Color(0xFFFDE68A) else web.twText(Color(0xFFE5E7EB)),
                    modifier = Modifier.clip(shape)
                        .background(if (active) Color(250, 204, 21).copy(alpha = 0.2f) else web.twBg(Color(55, 65, 81), 0.85f))
                        .border(1.dp, if (active) Color(250, 204, 21).copy(alpha = 0.5f) else Color(107, 114, 128).copy(alpha = 0.5f), shape)
                        .clickable(role = Role.Button) { onAutoFill(selected) }.padding(horizontal = 12.dp, vertical = 4.dp))
            }
        }
        if (!maskMode || !autoFill) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("太さ", fontSize = 12.sp, color = Tw.gray400)
            YellowSlider(size, 1f..40f, 1f, Modifier.width(128.dp)) { onSize(it) }
        }
        if (maskMode && autoFill) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("許容差", fontSize = 12.sp, color = Tw.gray400)
            YellowSlider(tolerance, 0f..100f, 1f, Modifier.width(128.dp), onTolerance)
            Text(tolerance.toInt().toString(), fontSize = 12.sp, color = web.twText(Tw.slate300), modifier = Modifier.widthIn(min = 24.dp))
        }
        if (!maskMode) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("色", fontSize = 12.sp, color = Tw.gray400)
            MARKER_COLORS.forEach { (hex, title) ->
                val active = normalizeMarkerHex(hex) == colorHex
                Box(
                    Modifier.padding(2.dp).size(18.dp).clip(CircleShape)
                        .background(Color(android.graphics.Color.parseColor(hex)))
                        .border(2.dp, Color.White.copy(alpha = if (active) 0.9f else 0.3f), CircleShape)
                        .clickable(role = Role.Button, onClickLabel = title) { onColor(hex) },
                )
            }
        }
        if (!maskMode) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("任意", fontSize = 12.sp, color = Tw.gray400)
            val shape = RoundedCornerShape(6.dp)
            Box(Modifier.size(24.dp, 20.dp).clip(shape).background(Color(android.graphics.Color.parseColor(colorHex)))
                .border(1.dp, Color(148, 163, 184).copy(alpha = 0.6f), shape).clickable(role = Role.Button, onClickLabel = "マーカー色", onClick = onPickColor))
        }
        if (!maskMode) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("透明度", fontSize = 12.sp, color = Tw.gray400)
            YellowSlider(opacityPct.toFloat(), 0.1f..100f, 0.1f, Modifier.width(90.dp)) { onOpacity(it.toDouble()) }
            OpacityNumber(opacityPct, onOpacity)
            Text("${formatMarkerOpacityPct(opacityPct)}%", fontSize = 12.sp, color = web.twText(Tw.slate300), modifier = Modifier.widthIn(min = 34.dp))
        }
        if (!maskMode) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.clickable(role = Role.Checkbox) { onAttachOriginal(!attachOriginal) }) {
            WebCheckbox(attachOriginal, onAttachOriginal, accent = yellow, size = 12.dp)
            Text("元画像も添付", fontSize = 10.sp, color = Tw.gray400)
        }
        Text(if (maskMode && autoFill) "タップした色に近い、つながった範囲を塗ります"
            else if (maskMode) "白く塗った領域を削除 / 二本指で拡大" else MARKER_TOOL_HINTS[mode].orEmpty(), fontSize = 10.sp, color = Tw.gray500)
        // Web `ml-auto flex`: wraps on narrow phones so "保存して反映" is never squeezed out of view.
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            itemVerticalAlignment = Alignment.CenterVertically,
        ) {
            MarkerActionButton("位置/倍率リセット", onClick = onResetView)
            if (mode == MarkerMode.CROP) MarkerActionButton("トリミングリセット", onClick = onResetCrop)
            if (!maskMode) MarkerActionButton("左に90°回転", enabled = !saving) { onRotate(-1) }
            if (!maskMode) MarkerActionButton("右に90°回転", enabled = !saving) { onRotate(1) }
            MarkerActionButton("戻す", enabled = !saving, onClick = onUndo)
            MarkerActionButton("消去", onClick = onClear)
            val shape = RoundedCornerShape(4.dp)
            Text(if (maskMode) "マスクを作成" else "保存して反映", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Color.Black,
                modifier = Modifier.clip(shape).background(Color(0xFFEAB308)).clickable(enabled = !saving, role = Role.Button, onClick = onSave)
                    .padding(horizontal = 16.dp, vertical = 4.dp))
        }
    }
}

@Composable
private fun MarkerActionButton(label: String, enabled: Boolean = true, onClick: () -> Unit) {
    val shape = RoundedCornerShape(4.dp)
    Text(label, fontSize = 12.sp, color = Color.White,
        modifier = Modifier.clip(shape).background(Tw.gray700).clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 4.dp))
}

/** `#marker-toolbar input[type=range] { accent-color: #facc15 }`. */
@Composable
private fun YellowSlider(value: Float, range: ClosedFloatingPointRange<Float>, step: Float, modifier: Modifier, onChange: (Float) -> Unit) {
    val yellow = Color(0xFFFACC15)
    Slider(
        value.coerceIn(range), { onChange((Math.round(it / step) * step).coerceIn(range)) }, valueRange = range,
        colors = SliderDefaults.colors(thumbColor = yellow, activeTrackColor = yellow, inactiveTrackColor = LocalWebPalette.current.twBg(Tw.gray600)),
        modifier = modifier.height(24.dp),
    )
}

/** `#marker-opacity-number` (0.1–100, step 0.1); applied when the text is a number. */
@Composable
private fun OpacityNumber(value: Double, onChange: (Double) -> Unit) {
    val web = LocalWebPalette.current
    var text by remember { mutableStateOf(formatMarkerOpacityPct(value)) }
    LaunchedEffect(value) { if (text.toDoubleOrNull() != value) text = formatMarkerOpacityPct(value) }
    val shape = RoundedCornerShape(4.dp)
    BasicTextField(
        text, { next -> text = next; next.toDoubleOrNull()?.let(onChange) },
        singleLine = true,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
        textStyle = TextStyle(fontSize = 12.sp, color = web.text),
        cursorBrush = SolidColor(web.text),
        modifier = Modifier.width(56.dp).clip(shape).background(web.twBg(Tw.gray900, 0.6f))
            .border(1.dp, web.twBorder(Tw.gray600), shape).padding(horizontal = 6.dp, vertical = 3.dp),
    )
}

/** A Web Tailwind modal panel (`bg-gray-800 rounded-lg p-6 m-4`, `p-3 m-2` on phones). */
@Composable
internal fun TwModalFrame(onDismiss: () -> Unit, maxPanelWidth: androidx.compose.ui.unit.Dp, content: @Composable ColumnScope.(Boolean) -> Unit) {
    val web = LocalWebPalette.current
    WebOverlayModal(onDismiss, grayOverlay(), 4.dp) { phone ->
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
            verticalArrangement = if (phone) Arrangement.Top else Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            val shape = RoundedCornerShape(8.dp)
            Column(
                Modifier.padding(if (phone) 8.dp else 16.dp).widthIn(max = maxPanelWidth).fillMaxWidth().modalPanelTaps().clip(shape)
                    .background(web.twBg(Tw.gray800)).border(1.dp, web.twBorder(Tw.gray700), shape).padding(if (phone) 12.dp else 24.dp),
            ) { content(phone) }
        }
    }
}
