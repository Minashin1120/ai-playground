package com.minashin1120.aiplayground.ui

import com.minashin1120.aiplayground.data.AttachmentKind
import com.minashin1120.aiplayground.data.attachmentKind
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.unit.IntSize
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class FileViewerTest {
    @Test fun titlesPreferDisplayNameThenPath() {
        assertEquals("note.txt", fileViewerTitle("1/abc.txt", "note.txt"))
        assertEquals("photo.png", fileViewerTitle("/files/9/photo.png", "  "))
        assertEquals("ファイル", fileViewerTitle("", ""))
    }

    @Test fun previewKindsMatchWebViewer() {
        assertEquals(AttachmentKind.IMAGE, attachmentKind("shot.WEBP"))
        assertEquals(AttachmentKind.TEXT, attachmentKind("readme.md"))
        assertEquals(AttachmentKind.PDF, attachmentKind("doc.pdf"))
        assertEquals(AttachmentKind.AUDIO, attachmentKind("voice.m4a"))
        assertEquals(AttachmentKind.VIDEO, attachmentKind("clip.webm"))
        assertEquals(AttachmentKind.FILE, attachmentKind("pack.docx"))
        assertEquals(AttachmentKind.FILE, attachmentKind("archive.zip"))
        assertEquals(AttachmentKind.IMAGE, fileViewerKind(FileViewRequest("1/abc", "写真", "png", "image/")))
        assertEquals(AttachmentKind.PDF, fileViewerKind(FileViewRequest("1/report", "報告書", "pdf")))
    }

    @Test fun textPreviewAcceptsUtf8AndRejectsBinary() {
        assertEquals("hello", decodePreviewText("hello".toByteArray()))
        val bom = byteArrayOf(0xEF.toByte(), 0xBB.toByte(), 0xBF.toByte()) + "あ".toByteArray(Charsets.UTF_8)
        assertEquals("あ", decodePreviewText(bom))
        assertEquals("", decodePreviewText(ByteArray(0)))
        assertNull(decodePreviewText(byteArrayOf(0, 1, 2, 3, 0, 4)))
        assertTrue(decodePreviewText("{ \"ok\": true }".toByteArray())!!.startsWith("{"))
    }

    @Test fun backdropTapsAreThoseOutsideTheFittedImage() {
        val viewport = IntSize(1000, 2000)
        // A 2:1 landscape image fits the width: 1000×500 centered, from y=750 to y=1250.
        val image = IntSize(400, 200)
        assertTrue(isOnFittedImage(Offset(500f, 1000f), viewport, image, 1f, Offset.Zero))
        assertFalse(isOnFittedImage(Offset(500f, 300f), viewport, image, 1f, Offset.Zero))
        assertFalse(isOnFittedImage(Offset(500f, 1300f), viewport, image, 1f, Offset.Zero))
        // Zoomed 2× the image reaches y=500..1500; moved down 400 it covers y=900..1900.
        assertTrue(isOnFittedImage(Offset(500f, 600f), viewport, image, 2f, Offset.Zero))
        assertFalse(isOnFittedImage(Offset(500f, 600f), viewport, image, 2f, Offset(0f, 400f)))
        // Until the image has loaded the whole viewer is backdrop, as Web's empty viewer.
        assertFalse(isOnFittedImage(Offset(500f, 1000f), viewport, null, 1f, Offset.Zero))
    }

    @Test fun tapsDoNotCloseTheViewerWhileTheImageLoads() {
        val viewport = IntSize(1000, 2000)
        val image = IntSize(400, 200)
        // The full image can take seconds: a tap before it arrives must not dismiss the empty viewer.
        assertFalse(viewerTapCloses(Offset(500f, 300f), viewport, null, 1f, Offset.Zero, ready = false, failed = false))
        assertFalse(viewerTapCloses(Offset(500f, 300f), viewport, image, 1f, Offset.Zero, ready = false, failed = false))
        // Once loaded, the backdrop still closes and the image itself does not.
        assertTrue(viewerTapCloses(Offset(500f, 300f), viewport, image, 1f, Offset.Zero, ready = true, failed = false))
        assertFalse(viewerTapCloses(Offset(500f, 1000f), viewport, image, 1f, Offset.Zero, ready = true, failed = false))
        // A failed load must not trap the user in the viewer.
        assertTrue(viewerTapCloses(Offset(500f, 300f), viewport, null, 1f, Offset.Zero, ready = false, failed = true))
    }

    @Test fun transitionAlignsViewerImageWithOnScreenOrigin() {
        val stage = IntSize(1000, 2000)
        // A 2:1 image fits to 1000×500 centered at (500, 1000).
        // Thumbnail is 200×100 at top-left (100, 200) -> center (200, 250).
        val source = Rect(left = 100f, top = 200f, right = 300f, bottom = 300f)
        val tr = computeImageViewerTransition(source, stage, IntSize(800, 400))
        assertTrue(tr != null)
        assertEquals(-300f, tr!!.translationX, 0.01f)
        assertEquals(-750f, tr.translationY, 0.01f)
        assertEquals(0.2f, tr.scale, 0.001f)
        // Before the full image size arrives, the source rect aspect ratio still yields a valid transition.
        val wideSource = Rect(left = 150f, top = 500f, right = 950f, bottom = 780f)
        val trPending = computeImageViewerTransition(wideSource, stage, null)
        assertTrue(trPending != null)
        assertEquals(0.8f, trPending!!.scale, 0.001f)
    }

    @Test fun croppedTransitionMatchesSourceFrameAndClipsOverflow() {
        val stage = IntSize(1000, 2000)
        // A 2:3 portrait image fits to 1000×1500 centered at (500, 1000).
        // A square grid cell is 300×300 at (500, 200)..(800, 500) -> center (650, 350).
        val cell = Rect(left = 500f, top = 200f, right = 800f, bottom = 500f)
        val tr = computeImageViewerTransition(cell, stage, IntSize(1000, 1500), sourceCropped = true)
        assertTrue(tr != null)
        // ContentScale.Crop fills width (300/1000 = 0.3) instead of height (300/1500 = 0.2).
        assertEquals(0.3f, tr!!.scale, 0.001f)
        assertEquals(150f, tr.translationX, 0.01f)
        assertEquals(-650f, tr.translationY, 0.01f)
        val closedClip = tr.clipRectAt(0f)
        assertTrue(closedClip != null)
        assertEquals(300f, closedClip!!.width * tr.scale, 0.5f)
        assertEquals(300f, closedClip.height * tr.scale, 0.5f)
        val openClip = tr.clipRectAt(1f)
        assertTrue(openClip != null)
        assertEquals(1000f, openClip!!.width, 0.5f)
        assertEquals(1500f, openClip.height, 0.5f)
    }

    @Test fun cornerRadiiMorphSmoothlyToMatchSourceCorners() {
        val stage = IntSize(1000, 2000)
        val cell = Rect(left = 500f, top = 200f, right = 800f, bottom = 500f)
        val corners = ImageOriginCorners(topLeft = 0f, topRight = 42f, bottomRight = 42f, bottomLeft = 0f)
        val tr = computeImageViewerTransition(cell, stage, IntSize(1000, 1500), sourceCropped = true, sourceCorners = corners)
        assertTrue(tr != null)
        val closedRound = tr!!.clipRoundRectAt(0f)
        assertTrue(closedRound != null)
        // Local corner radius * scale == screen corner radius (42px on right corners, 0 on left).
        assertEquals(0f, closedRound!!.topLeftCornerRadius.x * tr.scale, 0.5f)
        assertEquals(42f, closedRound.topRightCornerRadius.x * tr.scale, 0.5f)
        assertEquals(42f, closedRound.bottomRightCornerRadius.x * tr.scale, 0.5f)
        assertEquals(0f, closedRound.bottomLeftCornerRadius.x * tr.scale, 0.5f)
        val openRound = tr.clipRoundRectAt(1f)
        assertTrue(openRound != null)
        assertEquals(0f, openRound!!.topRightCornerRadius.x, 0.01f)
    }

    @Test fun originRegistryPreservesImageSizeForCroppedPromptBarThumbnails() {
        val ref = "1/prompt-thumb-portrait.png"
        val cell = Rect(left = 160f, top = 1500f, right = 304f, bottom = 1644f)
        val corners = ImageOriginCorners(24f, 24f, 24f, 24f)
        val instance = Any()
        ImageOriginRegistry.update(ref, cell, instance, crop = true, corners = corners, imageSize = IntSize(855, 1920))
        // Subsequent layout updates before a bitmap reference changes must keep the known image size.
        ImageOriginRegistry.update(ref, cell, instance, crop = true, corners = corners, imageSize = null)
        val resolved = ImageOriginRegistry.resolveOriginForClose(ref, "other", null)
        assertNotNull(resolved)
        assertEquals(IntSize(855, 1920), resolved!!.imageSize)

        val stage = IntSize(1080, 1800)
        val tr = computeImageViewerTransition(
            cell,
            stage,
            resolved.imageSize,
            sourceCropped = resolved.crop,
            sourceCorners = resolved.corners,
        )
        assertNotNull(tr)
        assertEquals(1800f, tr!!.targetHeight, 0.5f)
        assertTrue(tr.targetWidth < tr.targetHeight)
        assertEquals(0f, tr.clipInsetX, 0.5f)
        assertTrue(tr.clipInsetY > 400f)

        val closedClip = tr.clipRectAt(0f)!!
        assertEquals(144f, closedClip.width * tr.scale, 0.5f)
        assertEquals(144f, closedClip.height * tr.scale, 0.5f)
        val midClip = tr.clipRectAt(0.5f)!!
        assertTrue(midClip.height > midClip.width)
        val openClip = tr.clipRectAt(1f)!!
        assertEquals(tr.targetWidth, openClip.width, 0.5f)
        assertEquals(tr.targetHeight, openClip.height, 0.5f)
    }

    @Test fun transitionFallsBackToNullWhenOriginIsOffScreenOrInvalid() {
        val stage = IntSize(1000, 2000)
        assertNull(computeImageViewerTransition(null, stage, IntSize(400, 200)))
        assertNull(computeImageViewerTransition(Rect(-200f, 100f, -10f, 200f), stage, IntSize(400, 200)))
        assertNull(computeImageViewerTransition(Rect(100f, 100f, 102f, 102f), stage, IntSize(400, 200)))
        assertNull(computeImageViewerTransition(Rect(100f, 100f, 300f, 200f), IntSize.Zero, IntSize(400, 200)))
    }

    @Test fun predictiveBackMovesViewerPartwayClosed() {
        assertEquals(1f, imageViewerPredictiveBackProgress(0f), 0.0001f)
        assertEquals(0.775f, imageViewerPredictiveBackProgress(0.5f), 0.0001f)
        assertEquals(0.55f, imageViewerPredictiveBackProgress(1f), 0.0001f)
        assertEquals(1f, imageViewerPredictiveBackProgress(-0.25f), 0.0001f)
        assertEquals(0.55f, imageViewerPredictiveBackProgress(1.5f), 0.0001f)
    }

    @Test fun closeDurationScalesWithRemainingProgress() {
        assertEquals(260, imageViewerCloseDurationMs(1f))
        assertEquals(143, imageViewerCloseDurationMs(0.55f))
        assertEquals(120, imageViewerCloseDurationMs(0.1f))
        assertEquals(260, imageViewerCloseDurationMs(1.4f))
    }

    @Test fun verticalSwipeDismissMetricsScaleAndFadeSymmetrically() {
        val rest = computeImageViewerSwipeDismissMetrics(0f, 1000f)
        assertEquals(0f, rest.progress, 0.0001f)
        assertEquals(1f, rest.scale, 0.0001f)
        assertEquals(1f, rest.backdropAlpha, 0.0001f)
        assertEquals(1f, rest.chromeAlpha, 0.0001f)

        val down = computeImageViewerSwipeDismissMetrics(225f, 1000f)
        val up = computeImageViewerSwipeDismissMetrics(-225f, 1000f)
        assertEquals(0.5f, down.progress, 0.001f)
        assertEquals(down, up)
        assertEquals(0.92f, down.scale, 0.001f)
        assertEquals(0.64f, down.backdropAlpha, 0.001f)
        assertEquals(0f, down.chromeAlpha, 0.001f)

        val maxed = computeImageViewerSwipeDismissMetrics(900f, 1000f)
        assertEquals(1f, maxed.progress, 0.0001f)
        assertEquals(0.84f, maxed.scale, 0.001f)
        assertEquals(0.28f, maxed.backdropAlpha, 0.001f)
    }

    @Test fun verticalSwipeDismissAcceptsUpOrDownDistanceAndFlick() {
        // Distance threshold for stageHeight=1000 is clamp(160, 72, 140) == 140.
        assertFalse(shouldImageViewerSwipeDismiss(100f, 0.1f, 1000f))
        assertFalse(shouldImageViewerSwipeDismiss(-100f, -0.1f, 1000f))
        assertTrue(shouldImageViewerSwipeDismiss(140f, 0f, 1000f))
        assertTrue(shouldImageViewerSwipeDismiss(-140f, 0f, 1000f))
        // Fast flick in the same direction closes past 24px.
        assertTrue(shouldImageViewerSwipeDismiss(36f, 0.7f, 1000f))
        assertTrue(shouldImageViewerSwipeDismiss(-36f, -0.7f, 1000f))
        // Opposite velocity or tiny movement does not dismiss.
        assertFalse(shouldImageViewerSwipeDismiss(36f, -0.8f, 1000f))
        assertFalse(shouldImageViewerSwipeDismiss(16f, 0.9f, 1000f))
    }

    @Test fun hiddenOriginMatchesReferenceAndInstance() {
        val first = Any()
        val second = Any()
        try {
            ImageOriginRegistry.clearHidden()
            assertFalse(ImageOriginRegistry.isHidden("1/a.png", first))

            ImageOriginRegistry.setHidden("1/a.png", first)
            assertTrue(ImageOriginRegistry.isHidden("1/a.png", first))
            assertFalse(ImageOriginRegistry.isHidden("1/a.png", second))
            assertFalse(ImageOriginRegistry.isHidden("1/b.png", first))

            ImageOriginRegistry.setHidden("1/a.png", null)
            assertTrue(ImageOriginRegistry.isHidden("1/a.png", first))
            assertTrue(ImageOriginRegistry.isHidden("1/a.png", second))

            ImageOriginRegistry.clearHidden("1/b.png")
            assertTrue(ImageOriginRegistry.isHidden("1/a.png", first))
            ImageOriginRegistry.clearHidden("1/a.png")
            assertFalse(ImageOriginRegistry.isHidden("1/a.png", first))
        } finally {
            ImageOriginRegistry.clearHidden()
        }
    }

    @Test fun filePreviewContentTransformRespectsReducedMotion() {
        val reduced = filePreviewContentTransform(reduce = true)
        assertSame(EnterTransition.None, reduced.targetContentEnter)
        assertSame(ExitTransition.None, reduced.initialContentExit)
        assertNotNull(reduced.sizeTransform)

        val animated = filePreviewContentTransform(reduce = false)
        assertNotSame(EnterTransition.None, animated.targetContentEnter)
        assertNotSame(ExitTransition.None, animated.initialContentExit)
        assertNotNull(animated.sizeTransform)
    }

    @Test fun doubleTapZoomsAroundTapPointAndResetsWhenZoomed() {
        val viewport = IntSize(1000, 2000)
        // At 1×, double-tapping zooms in to 2.5× centered around the tapped point (top-left quadrant).
        val zoomedIn = computeDoubleTapZoomTransform(
            currentScale = 1f,
            currentOffset = Offset.Zero,
            tapPosition = Offset(300f, 700f),
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(2.5f, zoomedIn.scale, 0.001f)
        assertEquals(300f, zoomedIn.offset.x, 0.01f)
        assertEquals(450f, zoomedIn.offset.y, 0.01f)

        // When already zoomed (from double-tap, pinch, or quick-zoom), double-tapping resets to 1×.
        val reset = computeDoubleTapZoomTransform(
            currentScale = 2.5f,
            currentOffset = zoomedIn.offset,
            tapPosition = Offset(500f, 1000f),
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(1f, reset.scale, 0.001f)
        assertEquals(Offset.Zero, reset.offset)

        val resetFromQuickZoom = computeDoubleTapZoomTransform(
            currentScale = 1.6f,
            currentOffset = Offset(120f, -80f),
            tapPosition = Offset(400f, 900f),
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(1f, resetFromQuickZoom.scale, 0.001f)
        assertEquals(Offset.Zero, resetFromQuickZoom.offset)
    }

    @Test fun quickZoomScalesContinuouslyWithVerticalDragAndClamps() {
        val viewport = IntSize(1000, 2000)
        // Downward drag zooms in around the anchor without jumping at 0 drag.
        val start = computeQuickZoomTransform(
            startScale = 1f,
            startOffset = Offset.Zero,
            anchorPosition = Offset(600f, 1100f),
            dragDyPx = 0f,
            density = 2f,
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(1f, start.scale, 0.001f)
        assertEquals(Offset.Zero, start.offset)

        val zoomedIn = computeQuickZoomTransform(
            startScale = 1f,
            startOffset = Offset.Zero,
            anchorPosition = Offset(600f, 1100f),
            dragDyPx = 120f, // 60dp -> exp(0.9) ~= 2.46×
            density = 2f,
            viewport = viewport,
            maxZoom = 6f,
        )
        assertTrue(zoomedIn.scale > 2.4f && zoomedIn.scale < 2.55f)
        assertTrue(zoomedIn.offset.x < 0f)
        assertTrue(zoomedIn.offset.y < 0f)

        // Upward drag from zoomed state zooms out smoothly down to 1×.
        val zoomedOut = computeQuickZoomTransform(
            startScale = 3f,
            startOffset = Offset(100f, -100f),
            anchorPosition = Offset(500f, 1000f),
            dragDyPx = -400f,
            density = 2f,
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(1f, zoomedOut.scale, 0.001f)
        assertEquals(Offset.Zero, zoomedOut.offset)

        // Extreme downward drag respects maxZoom.
        val capped = computeQuickZoomTransform(
            startScale = 1f,
            startOffset = Offset.Zero,
            anchorPosition = Offset(500f, 1000f),
            dragDyPx = 2000f,
            density = 2f,
            viewport = viewport,
            maxZoom = 6f,
        )
        assertEquals(6f, capped.scale, 0.001f)
    }
}
