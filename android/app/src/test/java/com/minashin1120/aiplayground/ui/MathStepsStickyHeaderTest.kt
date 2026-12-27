package com.minashin1120.aiplayground.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class MathStepsStickyHeaderTest {
    @Test fun visibleItemTopSubtractsFloatingFrostedOverlay() {
        // Without frosted backdrop blur: contentPadding.top = 12px, topOverlayPx = 0.
        assertEquals(
            12,
            visibleItemTopFromVisibleViewport(itemOffset = 0, viewportStartOffset = -12, topOverlayPx = 0),
        )
        assertEquals(
            -88,
            visibleItemTopFromVisibleViewport(itemOffset = -100, viewportStartOffset = -12, topOverlayPx = 0),
        )

        // With frosted backdrop blur: contentPadding.top = 12px + 240px = 252px, topOverlayPx = 240.
        // The visible-viewport-relative offset must match the non-blur case exactly.
        assertEquals(
            12,
            visibleItemTopFromVisibleViewport(itemOffset = 0, viewportStartOffset = -252, topOverlayPx = 240),
        )
        assertEquals(
            -88,
            visibleItemTopFromVisibleViewport(itemOffset = -100, viewportStartOffset = -252, topOverlayPx = 240),
        )
    }

    @Test fun stickyHeaderFollowsScrollBelowFloatingFrostedOverlay() {
        val containerOffsetInItemPx = 40f
        val containerHeightPx = 900
        val headerHeightPx = 120

        // Item at initial top position below the floating header: sticky header stays at 0 shift.
        val initialTop = visibleItemTopFromVisibleViewport(itemOffset = 0, viewportStartOffset = -252, topOverlayPx = 240)
        assertEquals(
            0,
            mathStepsStickyHeaderShiftPx(initialTop, containerOffsetInItemPx, containerHeightPx, headerHeightPx),
        )

        // Scrolled 200px down: math container top is at 12 + 40 - 200 = -148px from visible viewport top.
        // Sticky header shifts down by 148px to stay pinned right below the frosted chrome.
        val scrolledTop = visibleItemTopFromVisibleViewport(itemOffset = -200, viewportStartOffset = -252, topOverlayPx = 240)
        assertEquals(
            148,
            mathStepsStickyHeaderShiftPx(scrolledTop, containerOffsetInItemPx, containerHeightPx, headerHeightPx),
        )

        // Scrolled past the bottom of the math container: shift clamps to containerHeight - headerHeight.
        val pastEndTop = visibleItemTopFromVisibleViewport(itemOffset = -1200, viewportStartOffset = -252, topOverlayPx = 240)
        assertEquals(
            780,
            mathStepsStickyHeaderShiftPx(pastEndTop, containerOffsetInItemPx, containerHeightPx, headerHeightPx),
        )
    }
}
