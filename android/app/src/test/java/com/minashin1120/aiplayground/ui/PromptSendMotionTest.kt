package com.minashin1120.aiplayground.ui

import androidx.compose.ui.geometry.Rect
import org.junit.Assert.*
import org.junit.Test

class PromptSendMotionTest {
    @Test fun reducedMotionAndPausedReaderDoNotCreateAFlight() {
        val motion = PromptSendMotion()
        motion.source = Rect(0f, 400f, 300f, 450f)
        motion.begin("local-a", reduce = true)
        assertNull(motion.id)
        motion.following = false
        motion.begin("local-b", reduce = false)
        assertNull(motion.id)
    }

    @Test fun cancellationDropsDrawingAndCoordinates() {
        val motion = PromptSendMotion()
        motion.source = Rect(0f, 400f, 300f, 450f)
        motion.begin("local-a", reduce = false)
        assertEquals("local-a", motion.id)
        assertEquals(motion.source, motion.origin)
        motion.target = Rect(100f, 100f, 300f, 150f)
        motion.ready = true
        motion.finish()
        assertNull(motion.id)
        assertNull(motion.layer)
        assertNull(motion.target)
        assertFalse(motion.ready)
    }

    @Test fun bubbleHandoffDoesNotCrossfadeTwoTranslucentCopies() {
        assertFalse(promptSendShowsBubble(0f))
        assertFalse(promptSendShowsBubble(0.8f))
        assertFalse(promptSendShowsBubble(0.99f))
        assertTrue(promptSendShowsBubble(1f))
    }

    @Test fun tallBubbleArrivesInsideTheConversationViewport() {
        val origin = Rect(20f, 600f, 300f, 750f)
        val viewport = Rect(0f, 50f, 320f, 590f)
        val start = promptSendClip(origin, viewport, 0f)
        assertTrue(start.contains(origin.topLeft))
        assertEquals(750f, start.bottom)
        assertEquals(viewport, promptSendClip(origin, viewport, 1f))
        assertEquals(670f, promptSendClip(origin, viewport, 0.5f).bottom)
    }

    @Test fun viewportExcludesFloatingHeaderAndComposerOverlays() {
        val raw = Rect(0f, 0f, 411f, 923f)
        val visible = promptSendViewport(raw, topOverlayPx = 140f, bottomOverlayPx = 96f)
        assertEquals(Rect(0f, 140f, 411f, 827f), visible)

        // When overlays cover the whole list (e.g. very narrow split/IME window), top <= bottom holds.
        val collapsed = promptSendViewport(Rect(0f, 0f, 411f, 200f), topOverlayPx = 180f, bottomOverlayPx = 96f)
        assertEquals(180f, collapsed.top, 0f)
        assertEquals(180f, collapsed.bottom, 0f)
        assertTrue(collapsed.isEmpty)
    }

    @Test fun clipTopNeverExpandsAboveHeaderEvenWhenOriginReachesHeader() {
        val viewport = Rect(0f, 140f, 411f, 460f)
        val highOrigin = Rect(16f, 110f, 395f, 490f)
        for (p in listOf(0f, 0.25f, 0.5f, 0.75f, 1f)) {
            val clip = promptSendClip(highOrigin, viewport, p)
            assertEquals("clip.top must stay at header bottom for p=$p", 140f, clip.top, 0f)
            assertTrue(clip.bottom >= clip.top)
        }
    }

    @Test fun targetBelowPromptBarStillAnimatesAndStaysVisibleInClip() {
        val viewport = Rect(0f, 140f, 411f, 500f)
        val origin = Rect(16f, 500f, 395f, 560f)
        val belowTarget = Rect(120f, 620f, 395f, 700f)
        assertTrue(promptSendCanAnimate(belowTarget, viewport))
        for (p in listOf(0f, 0.5f, 1f)) {
            val clip = promptSendClip(origin, viewport, p, belowTarget)
            assertEquals(140f, clip.top, 0f)
            assertTrue("clip.bottom must include target below prompt bar for p=$p", clip.bottom >= belowTarget.bottom)
        }

        // A target scrolled completely above the header still does not animate.
        val aboveHeaderTarget = Rect(120f, 20f, 395f, 100f)
        assertFalse(promptSendCanAnimate(aboveHeaderTarget, viewport))
    }
}
