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
        assertTrue(buildMessageBubbleSegments(blocks, hasHeaderExtras = false, hasFooterExtras = true).isEmpty())
    }

    @Test
    fun longAnswerSplitsIntoTopMiddleBottomAndDedicatedFooter() {
        val blocks = (1..10).map { idx ->
            MarkdownBlock.Paragraph("Section $idx: " + "a".repeat(700))
        }
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = true, hasFooterExtras = true)
        assertTrue(segments.size >= 3)
        assertEquals(SegmentRole.Top, segments.first().role)
        assertTrue(segments.first().includeHeader)
        assertFalse(segments.first().includeFooter)

        assertEquals(SegmentRole.Bottom, segments.last().role)
        assertEquals("footer", segments.last().keySuffix)
        assertTrue(segments.last().includeFooter)
        assertTrue(segments.last().blocks.isEmpty())

        val middleSegments = segments.drop(1).dropLast(1)
        assertTrue(middleSegments.all { it.role == SegmentRole.Middle && !it.includeHeader && !it.includeFooter })
        assertEquals(blocks, segments.flatMap { it.blocks })
    }

    @Test
    fun manyImagesTriggerSegmentationEvenWithShortProse() {
        val blocks = (1..8).map { idx ->
            MarkdownBlock.Image("/files/img$idx.png", "Image $idx")
        }
        val segments = buildMessageBubbleSegments(blocks, hasHeaderExtras = false, hasFooterExtras = true)
        assertTrue(segments.size >= 2)
        assertEquals(SegmentRole.Top, segments.first().role)
        assertEquals(SegmentRole.Bottom, segments.last().role)
        assertTrue(segments.last().includeFooter)
    }

    @Test
    fun markdownBlockContainsTextFindsNestedQuoteText() {
        val quote = MarkdownBlock.Quote(listOf(MarkdownBlock.Paragraph("Target phrase inside quote")))
        assertTrue(markdownBlockContainsText(quote, "Target phrase"))
        assertFalse(markdownBlockContainsText(quote, "Missing text"))
    }
}
