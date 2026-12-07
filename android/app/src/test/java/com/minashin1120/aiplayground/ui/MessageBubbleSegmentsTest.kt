package com.minashin1120.aiplayground.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MessageBubbleSegmentsTest {
    @Test
    fun shortAnswerIsNotSegmented() {
        val blocks = listOf(
            MarkdownBlock.Paragraph("Hello world"),
            MarkdownBlock.Paragraph("Short follow-up."),
        )
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = false, hasFooterExtras = true)
        assertTrue("expected short answer not to segment, got ${segments.size}", segments.isEmpty())
    }

    @Test
    fun longAnswerSplitsIntoTopMiddleBottomAndDedicatedFooter() {
        val blocks = (1..9).map { idx ->
            MarkdownBlock.Paragraph("Section $idx: " + "a".repeat(700))
        }
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = true, hasFooterExtras = true)
        assertTrue("expected at least 3 segments, got ${segments.size}", segments.size >= 3)
        assertEquals("expected first segment role Top", SegmentRole.Top, segments.first().role)
        assertTrue("expected first segment to include header", segments.first().includeHeader)
        assertFalse("expected first segment not to include footer", segments.first().includeFooter)

        assertEquals("expected last segment role Bottom", SegmentRole.Bottom, segments.last().role)
        assertEquals("expected dedicated footer keySuffix", "footer", segments.last().keySuffix)
        assertTrue("expected last segment to include footer", segments.last().includeFooter)
        assertTrue("expected dedicated footer segment to have no blocks, got ${segments.last().blocks.size}", segments.last().blocks.isEmpty())

        val middleSegments = segments.drop(1).dropLast(1)
        assertTrue(
            "expected all middle segments to have Middle role without header/footer, got $middleSegments",
            middleSegments.all { it.role == SegmentRole.Middle && !it.includeHeader && !it.includeFooter },
        )
        assertEquals("expected all blocks preserved across segments", blocks, segments.flatMap { it.blocks })
    }

    @Test
    fun smallTrailingChunkKeepsFooterInLastSegment() {
        val blocks = (1..10).map { idx ->
            MarkdownBlock.Paragraph("Section $idx: " + "a".repeat(700))
        }
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = true, hasFooterExtras = true)
        assertEquals("expected 4 segments when trailing chunk weight is <= 1200, got ${segments.size}", 4, segments.size)
        assertEquals("expected last segment to keep chunk keySuffix '3'", "3", segments.last().keySuffix)
        assertEquals("expected last segment role Bottom", SegmentRole.Bottom, segments.last().role)
        assertTrue("expected last segment to include footer", segments.last().includeFooter)
        assertEquals("expected last segment to hold only trailing block", listOf(blocks.last()), segments.last().blocks)
        assertEquals("expected all blocks preserved across segments", blocks, segments.flatMap { it.blocks })
    }

    @Test
    fun manyImagesTriggerSegmentationEvenWithShortProse() {
        val blocks = (1..8).map { idx ->
            MarkdownBlock.Image("/files/img$idx.png", "Image $idx")
        }
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = false, hasFooterExtras = true)
        assertTrue("expected at least 2 segments for many images, got ${segments.size}", segments.size >= 2)
        assertEquals("expected first segment role Top", SegmentRole.Top, segments.first().role)
        assertEquals("expected last segment role Bottom", SegmentRole.Bottom, segments.last().role)
        assertTrue("expected last segment to include footer", segments.last().includeFooter)
    }

    @Test
    fun markdownBlockContainsTextFindsNestedQuoteText() {
        val quote = MarkdownBlock.Quote(listOf(MarkdownBlock.Paragraph("Target phrase inside quote")))
        assertTrue("expected quote text to match needle", markdownBlockContainsText(quote, "Target phrase"))
        assertFalse("expected missing needle not to match", markdownBlockContainsText(quote, "Missing text"))
    }
}
