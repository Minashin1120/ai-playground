package com.minashin1120.aiplayground.ui

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.LruCache
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CornerBasedShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.min
import com.minashin1120.aiplayground.data.Diagnostics
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.withContext

/** Loads same-origin attachment bytes with the Android Bearer token, or null on failure. */
typealias FileBytesLoader = suspend (reference: String, thumbnail: Boolean, limit: Long) -> ByteArray?

/**
 * Upper bound on the pixels of one decoded preview (ARGB_8888 needs four bytes per pixel).
 * The image viewer decodes at the source resolution so zooming keeps the real detail; the budget only
 * trims images that cannot fit in the heap. It never goes below the old "max 4096 px wide" ceiling.
 */
internal val PREVIEW_DECODE_PIXEL_BUDGET: Long = maxOf(
    16_000_000L,
    (Runtime.getRuntime().maxMemory() / 16L).coerceAtMost(40_000_000L),
)

/** The host resolves device/upload aliases and separates account and server caches. */
internal val LocalImageCacheKey = androidx.compose.runtime.staticCompositionLocalOf<(String) -> String> { { it } }

internal object ProtectedImageCache {
    private val cache = object : LruCache<String, Bitmap>(24 * 1024 * 1024) {
        override fun sizeOf(key: String, value: Bitmap): Int = value.byteCount
    }

    fun get(key: String): Bitmap? = cache.get(key)
    fun put(key: String, value: Bitmap) { cache.put(key, value) }
}

/** Per-corner radii (in screen pixels) of the on-screen image frame so the viewer can morph corners smoothly. */
internal data class ImageOriginCorners(
    val topLeft: Float = 0f,
    val topRight: Float = 0f,
    val bottomRight: Float = 0f,
    val bottomLeft: Float = 0f,
) {
    val hasAny: Boolean
        get() = topLeft > 0.5f || topRight > 0.5f || bottomRight > 0.5f || bottomLeft > 0.5f
}

/** Tracks on-screen bounds of displayed images so the image viewer expands from and returns to their location. */
internal object ImageOriginRegistry {
    internal data class Origin(
        val bounds: Rect,
        val instanceId: Any? = null,
        val crop: Boolean = false,
        val corners: ImageOriginCorners = ImageOriginCorners(),
        val imageSize: IntSize? = null,
    )

    private val originByRef = HashMap<String, Origin>()
    private var lastTappedRef: String? = null
    private var lastTappedOrigin: Origin? = null
    private var lastTappedAtMs: Long = 0L

    private var hiddenReference by mutableStateOf<String?>(null)
    private var hiddenInstanceId by mutableStateOf<Any?>(null)

    fun update(
        reference: String,
        boundsInScreen: Rect,
        instanceId: Any? = null,
        crop: Boolean = false,
        corners: ImageOriginCorners = ImageOriginCorners(),
        imageSize: IntSize? = null,
    ) {
        if (reference.isBlank() || boundsInScreen.width < 4f || boundsInScreen.height < 4f) return
        val resolvedSize = imageSize?.takeIf { it.width > 0 && it.height > 0 }
            ?: originByRef[reference]?.imageSize
        originByRef[reference] = Origin(boundsInScreen, instanceId, crop, corners, resolvedSize)
    }

    fun recordTap(
        reference: String,
        boundsInScreen: Rect,
        instanceId: Any? = null,
        crop: Boolean = false,
        corners: ImageOriginCorners = ImageOriginCorners(),
        imageSize: IntSize? = null,
    ) {
        if (reference.isBlank() || boundsInScreen.width < 4f || boundsInScreen.height < 4f) return
        val resolvedSize = imageSize?.takeIf { it.width > 0 && it.height > 0 }
            ?: originByRef[reference]?.imageSize
        val origin = Origin(boundsInScreen, instanceId, crop, corners, resolvedSize)
        originByRef[reference] = origin
        lastTappedRef = reference
        lastTappedOrigin = origin
        lastTappedAtMs = SystemClock.elapsedRealtime()
    }

    fun resolveOriginForOpen(reference: String): Origin? {
        val now = SystemClock.elapsedRealtime()
        if (lastTappedRef == reference && lastTappedOrigin != null && now - lastTappedAtMs <= 1500L) {
            return lastTappedOrigin
        }
        return originByRef[reference]
    }

    fun resolveForOpen(reference: String): Rect? = resolveOriginForOpen(reference)?.bounds

    fun resolveInstanceId(reference: String): Any? = originByRef[reference]?.instanceId

    fun resolveOriginForClose(reference: String, initialReference: String, initialOrigin: Origin?): Origin? {
        if (reference == initialReference && initialOrigin != null) return initialOrigin
        return originByRef[reference] ?: if (reference == initialReference) initialOrigin else null
    }

    fun resolveForClose(reference: String, initialReference: String, initialBounds: Rect?): Rect? {
        if (reference == initialReference && initialBounds != null) return initialBounds
        return originByRef[reference]?.bounds ?: if (reference == initialReference) initialBounds else null
    }

    fun setHidden(reference: String?, instanceId: Any? = null) {
        val normalized = reference?.takeIf { it.isNotBlank() }
        hiddenReference = normalized
        hiddenInstanceId = if (normalized != null) instanceId else null
    }

    fun clearHidden(reference: String? = null) {
        if (reference == null || hiddenReference == reference) {
            hiddenReference = null
            hiddenInstanceId = null
        }
    }

    fun isHidden(reference: String, instanceId: Any): Boolean {
        val hiddenRef = hiddenReference ?: return false
        if (hiddenRef != reference) return false
        val hiddenId = hiddenInstanceId
        return hiddenId == null || hiddenId == instanceId
    }
}

/**
 * Decodes [bytes] with an optional width cap. [maxWidth] <= 0 keeps the source resolution (the image
 * viewer uses this so an enlarged image is never a downscaled copy); every decode stays inside
 * [PREVIEW_DECODE_PIXEL_BUDGET] and is retried at half the size if the allocation fails.
 */
private fun decodeScaled(bytes: ByteArray, maxWidth: Int, logTag: String? = null): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    if (bounds.outWidth > 0 && bounds.outHeight > 0) {
        val sample = previewDecodeSample(bounds.outWidth, bounds.outHeight, maxWidth)
        var current = sample
        while (current <= 64) {
            val options = BitmapFactory.Options().apply { inSampleSize = current }
            val bitmap = try {
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
            } catch (e: OutOfMemoryError) {
                null
            } catch (e: Exception) {
                null
            }
            if (bitmap != null) {
                if (logTag != null) {
                    Diagnostics.log(logTag, "src_w" to bounds.outWidth, "src_h" to bounds.outHeight,
                        "w" to bitmap.width, "h" to bitmap.height, "sample" to current)
                }
                return bitmap
            }
            // A single bitmap can exceed even the budget on a small heap: halve it and try again.
            if (current >= 64) return null
            current *= 2
        }
        return null
    }
    return decodeSvgBitmap(bytes, if (maxWidth > 0) maxWidth else 2048)
}

/**
 * Picks the `inSampleSize` for the decoded bitmap: the width cap first, then the pixel budget that keeps
 * one preview inside the heap. [maxWidth] <= 0 keeps the source resolution (the image viewer).
 */
internal fun previewDecodeSample(
    width: Int,
    height: Int,
    maxWidth: Int,
    budgetPixels: Long = PREVIEW_DECODE_PIXEL_BUDGET,
): Int {
    var sample = 1
    if (maxWidth > 0) {
        while (width / sample > maxWidth * 2) sample *= 2
    }
    while (sample < 64 && decodedPixels(width, height, sample) > budgetPixels) sample *= 2
    return sample
}

private fun decodedPixels(width: Int, height: Int, sample: Int): Long {
    val scaledWidth = (width / sample).coerceAtLeast(1).toLong()
    val scaledHeight = (height / sample).coerceAtLeast(1).toLong()
    return scaledWidth * scaledHeight
}

internal fun isSvgImageBytes(bytes: ByteArray): Boolean {
    if (bytes.isEmpty() || bytes.size > 1024 * 1024) return false
    val prefix = String(bytes, 0, bytes.size.coerceAtMost(256), Charsets.UTF_8).trimStart()
    return prefix.startsWith("<svg", ignoreCase = true) ||
        prefix.startsWith("<?xml", ignoreCase = true) ||
        prefix.startsWith("<!DOCTYPE svg", ignoreCase = true)
}

private fun decodeSvgBitmap(bytes: ByteArray, maxWidth: Int): Bitmap? {
    if (!isSvgImageBytes(bytes)) return null
    return runCatching {
        val svg = com.caverock.androidsvg.SVG.getFromInputStream(bytes.inputStream())
        val viewBox = svg.documentViewBox
        val rawW = svg.documentWidth.takeIf { it > 0f } ?: viewBox?.width()?.takeIf { it > 0f } ?: 300f
        val rawH = svg.documentHeight.takeIf { it > 0f } ?: viewBox?.height()?.takeIf { it > 0f } ?: 150f
        if (viewBox == null) svg.setDocumentViewBox(0f, 0f, rawW, rawH)
        val targetW = maxWidth.coerceIn(1, 2048)
        val targetH = ((targetW.toFloat() / rawW) * rawH).toInt().coerceIn(1, 2048)
        svg.documentWidth = targetW.toFloat()
        svg.documentHeight = targetH.toFloat()
        Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888).also { bitmap ->
            svg.renderToCanvas(android.graphics.Canvas(bitmap))
        }
    }.getOrNull()
}

/**
 * Shows a protected image preview. Only same-origin references reach the loader, so
 * the Bearer token is never attached to a provider or third-party URL.
 */
@Composable
fun ProtectedImage(
    reference: String,
    loader: FileBytesLoader?,
    onOpen: ((String) -> Unit)? = null,
    modifier: Modifier = Modifier,
    thumbnail: Boolean = true,
    compact: Boolean = true,
    maxDecodeWidth: Int = 1280,
    /**
     * Decodes at the source resolution (bounded by [PREVIEW_DECODE_PIXEL_BUDGET]) instead of
     * [maxDecodeWidth]. The image viewer uses this so the enlarged picture keeps the real detail.
     */
    fullResolution: Boolean = false,
    limitBytes: Long = 8L * 1024 * 1024,
    /** Sampling quality when the image is shrunk to its frame (the viewer uses [FilterQuality.High]). */
    filterQuality: FilterQuality = FilterQuality.Low,
    contentDescription: String? = null,
    shape: androidx.compose.ui.graphics.Shape = RoundedCornerShape(12.dp),
    contentScale: ContentScale = ContentScale.Fit,
    background: Color? = null,
    /** Pixel size of the decoded image once it is available (the viewer uses it to find the drawn area). */
    onImageSize: ((IntSize) -> Unit)? = null,
    /** The image could not be loaded (the viewer stops ignoring taps for its loading state). */
    onLoadFailed: (() -> Unit)? = null,
    /**
     * Sizes the frame to the image's aspect ratio (Web `.chat-image` with `height: auto`) within [fitMaxWidth]
     * and [fitMaxHeight], so no letterbox is left around the image and only the image itself opens the viewer.
     */
    fitToImage: Boolean = false,
    fitMaxWidth: Dp = Dp.Infinity,
    fitMaxHeight: Dp = Dp.Infinity,
    /** Where the fitted frame sits in the available width (Web `object-fit: contain` centers it). */
    fitAlignment: Alignment = Alignment.TopStart,
    /** Whether this image registers its screen bounds as an origin for image viewer open/close animations. */
    registerOrigin: Boolean = true,
) {
    val identity = LocalImageCacheKey.current(reference)
    val decodeWidth = if (fullResolution) 0 else maxDecodeWidth
    val key = "$identity|${if (thumbnail) "t" else "f"}|$decodeWidth"
    val fallbackBitmap = remember(identity, thumbnail) {
        if (!thumbnail) ProtectedImageCache.get("$identity|t|1280") else null
    }
    var bitmap by remember(key) { mutableStateOf(ProtectedImageCache.get(key)) }
    LaunchedEffect(bitmap) { bitmap?.let { onImageSize?.invoke(IntSize(it.width, it.height)) } }
    var failed by remember(key) { mutableStateOf(false) }
    val loadFailed = rememberUpdatedState(onLoadFailed)
    val view = LocalView.current
    val density = LocalDensity.current
    val layoutDirection = LocalLayoutDirection.current
    val originId = remember { Any() }
    val originBounds = remember(reference) { OriginBoundsHolder() }
    LaunchedEffect(key) {
        if (bitmap != null) return@LaunchedEffect
        if (loader == null) {
            failed = true
            loadFailed.value?.invoke()
            return@LaunchedEffect
        }
        val bytes = try { loader(reference, thumbnail, limitBytes) }
            catch (e: CancellationException) { throw e }
            catch (e: Exception) { null }
        val decoded = bytes?.let { data ->
            withContext(Dispatchers.Default) {
                decodeScaled(data, decodeWidth, logTag = if (fullResolution) "image.viewer.decode" else null)
            }
        }
        if (decoded != null) {
            ProtectedImageCache.put(key, decoded)
            bitmap = decoded
        } else {
            failed = true
            loadFailed.value?.invoke()
        }
    }
    val isCrop = contentScale == ContentScale.Crop
    // The viewer decodes the original size; a failed load there must show the error instead of passing
    // the small thumbnail off as the picture (a blurred stand-in is the bug this path fixes).
    val frameFallback = if (fullResolution && failed) null else fallbackBitmap
    val currentImageSize = (bitmap ?: fallbackBitmap)
        ?.takeIf { it.width > 0 && it.height > 0 }
        ?.let { IntSize(it.width, it.height) }
    val latestImageSize by rememberUpdatedState(currentImageSize)
    LaunchedEffect(registerOrigin, reference, currentImageSize) {
        if (!registerOrigin) return@LaunchedEffect
        val bounds = originBounds.bounds ?: return@LaunchedEffect
        if (currentImageSize != null) {
            ImageOriginRegistry.update(reference, bounds, originId, isCrop, originBounds.corners, currentImageSize)
        }
    }
    val trackOrigin = if (registerOrigin) {
        Modifier.onGloballyPositioned { coords ->
            val win = coords.boundsInWindow()
            if (win.width >= 4f && win.height >= 4f) {
                val loc = originBounds.rootLocation
                view.rootView.getLocationOnScreen(loc)
                val screenRect = win.translate(loc[0].toFloat(), loc[1].toFloat())
                val corners = if (shape is CornerBasedShape) {
                    val sz = Size(win.width, win.height)
                    val ts = shape.topStart.toPx(sz, density).coerceAtLeast(0f)
                    val te = shape.topEnd.toPx(sz, density).coerceAtLeast(0f)
                    val be = shape.bottomEnd.toPx(sz, density).coerceAtLeast(0f)
                    val bs = shape.bottomStart.toPx(sz, density).coerceAtLeast(0f)
                    if (layoutDirection == LayoutDirection.Ltr) {
                        ImageOriginCorners(ts, te, be, bs)
                    } else {
                        ImageOriginCorners(te, ts, bs, be)
                    }
                } else {
                    ImageOriginCorners()
                }
                originBounds.bounds = screenRect
                originBounds.corners = corners
                ImageOriginRegistry.update(reference, screenRect, originId, isCrop, corners, latestImageSize)
            }
        }
    } else Modifier
    val hideModifier = if (registerOrigin) {
        Modifier.graphicsLayer { alpha = if (ImageOriginRegistry.isHidden(reference, originId)) 0f else 1f }
    } else Modifier
    val click = if (onOpen != null) {
        Modifier.clickable {
            originBounds.bounds?.let {
                ImageOriginRegistry.recordTap(reference, it, originId, isCrop, originBounds.corners, currentImageSize)
            }
            onOpen(reference)
        }
    } else Modifier
    if (fitToImage) {
        BoxWithConstraints(modifier, contentAlignment = fitAlignment) {
            val width = min(maxWidth, fitMaxWidth).takeIf { it != Dp.Infinity } ?: 320.dp
            // Web leaves the height to the image; the finite cap only keeps extreme panoramas within layout limits.
            val height = min(min(maxHeight, fitMaxHeight), MAX_FITTED_HEIGHT)
            val image = bitmap
            val frame = if (image != null && image.width > 0 && image.height > 0) {
                val (w, h) = fittedImageSize(image.width, image.height, width, height)
                Modifier.size(w, h)
            } else {
                Modifier.width(width).heightIn(min = 120.dp)
            }
            ImageFrame(
                frame.clip(shape).then(trackOrigin).then(hideModifier).then(click), shape, background, image, frameFallback, failed, contentDescription,
                inner = Modifier.fillMaxSize(), imageModifier = Modifier.fillMaxSize(), contentScale = ContentScale.Fit,
                loadingModifier = Modifier.fillMaxWidth().height(120.dp), filterQuality = filterQuality,
            )
        }
    } else {
        ImageFrame(
            modifier.clip(shape).then(trackOrigin).then(hideModifier).then(click), shape, background, bitmap, frameFallback, failed, contentDescription,
            inner = if (compact) Modifier.fillMaxWidth().heightIn(min = 120.dp, max = 320.dp) else Modifier.fillMaxSize(),
            imageModifier = if (compact) Modifier.fillMaxWidth() else Modifier.fillMaxSize(),
            contentScale = contentScale,
            loadingModifier = if (compact) Modifier.fillMaxWidth().height(120.dp) else Modifier.fillMaxSize(),
            filterQuality = filterQuality,
        )
    }
}

private val MAX_FITTED_HEIGHT = 4000.dp

/** Largest size with the image's aspect ratio that fits in [maxWidth] × [maxHeight] (the width is filled first). */
internal fun fittedImageSize(imageWidth: Int, imageHeight: Int, maxWidth: Dp, maxHeight: Dp): Pair<Dp, Dp> {
    val aspect = imageWidth.toFloat() / imageHeight
    var width = maxWidth
    var height = width / aspect
    if (height > maxHeight) {
        height = maxHeight
        width = height * aspect
    }
    return width to height
}

@Composable
private fun ImageFrame(
    modifier: Modifier,
    shape: androidx.compose.ui.graphics.Shape,
    background: Color?,
    image: Bitmap?,
    fallbackImage: Bitmap?,
    failed: Boolean,
    contentDescription: String?,
    inner: Modifier,
    imageModifier: Modifier,
    contentScale: ContentScale,
    loadingModifier: Modifier,
    filterQuality: FilterQuality,
) {
    Surface(
        shape = shape,
        color = background ?: MaterialTheme.colorScheme.surfaceVariant,
        modifier = modifier,
    ) {
        Box(inner, contentAlignment = Alignment.Center) {
            val shownBitmap = image ?: fallbackImage
            val phase = when {
                shownBitmap != null -> ImageLoadPhase.Loaded
                failed -> ImageLoadPhase.Failed
                else -> ImageLoadPhase.Loading
            }
            // Web `libShimmer` → `thumb-pop`: a soft sweep while loading, then a cross-fade to the image.
            Crossfade(phase, animationSpec = motionTween(LocalReduceMotion.current), label = "protected image") { shown ->
                when (shown) {
                    ImageLoadPhase.Loaded -> shownBitmap?.let {
                        val imageBitmap = remember(it) { it.asImageBitmap() }
                        Image(imageBitmap, contentDescription, modifier = imageModifier, contentScale = contentScale,
                            filterQuality = filterQuality)
                    }
                    ImageLoadPhase.Failed -> Text(
                        "画像を読み込めませんでした", style = MaterialTheme.typography.labelSmall,
                        modifier = Modifier.padding(16.dp),
                    )
                    ImageLoadPhase.Loading -> LoadingShimmer(loadingModifier)
                }
            }
        }
    }
}

private class OriginBoundsHolder {
    var bounds: Rect? = null
    var corners: ImageOriginCorners = ImageOriginCorners()
    val rootLocation = IntArray(2)
}

private enum class ImageLoadPhase { Loading, Loaded, Failed }

/** Diagonal highlight sweeping across the placeholder; static under reduced motion. */
@Composable
private fun LoadingShimmer(modifier: Modifier) {
    val reduce = LocalReduceMotion.current
    val base = MaterialTheme.colorScheme.surfaceVariant
    val highlight = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.08f)
    val transition = rememberInfiniteTransition(label = "image shimmer")
    val sweep by transition.animateFloat(
        initialValue = -1f,
        targetValue = 2f,
        animationSpec = infiniteRepeatable(tween(1_300, easing = LinearEasing)),
        label = "image shimmer sweep",
    )
    Canvas(modifier) {
        drawRect(base)
        if (!reduce) {
            val center = size.width * sweep
            drawRect(
                Brush.linearGradient(
                    colors = listOf(Color.Transparent, highlight, Color.Transparent),
                    start = Offset(center - size.width * 0.4f, 0f),
                    end = Offset(center + size.width * 0.4f, size.height),
                ),
            )
        }
    }
}

/** Decodes an image byte array downsampled so its longest side stays within [maxSide] pixels. */
internal fun decodeSampledPreviewBitmap(
    bytes: ByteArray,
    maxSide: Int,
): androidx.compose.ui.graphics.ImageBitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    val longest = maxOf(bounds.outWidth, bounds.outHeight)
    var sample = 1
    while (longest > 0 && longest / sample > maxSide) {
        sample *= 2
    }
    val opts = BitmapFactory.Options().apply { inSampleSize = sample }
    return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)?.asImageBitmap()
}
