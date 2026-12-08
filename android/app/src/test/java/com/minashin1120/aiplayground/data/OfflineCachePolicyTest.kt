package com.minashin1120.aiplayground.data

import org.junit.Assert.assertEquals
import org.junit.Test

class OfflineCachePolicyTest {
    @Test fun unknownHistoryCacheModeUsesSafeViewedDefault() {
        assertEquals(HistoryCacheMode.VIEWED, HistoryCacheMode.from(null))
        assertEquals(HistoryCacheMode.VIEWED, HistoryCacheMode.from("unknown"))
    }

    @Test fun persistedHistoryCacheModesRoundTrip() {
        assertEquals(HistoryCacheMode.VIEWED, HistoryCacheMode.from(HistoryCacheMode.VIEWED.value))
        assertEquals(HistoryCacheMode.FULL, HistoryCacheMode.from(HistoryCacheMode.FULL.value))
    }

    @Test fun cachedHistoryPayloadKeepsAttachmentsAndBranches() {
        val payload = org.json.JSONObject("""
            {"messages":[{"id":1,"role":"user","content":"質問","image_url":"[\"1/a.png\"]","parent_id":null},
            {"id":2,"role":"assistant","content":"回答","thought_data":"考察","image_url":"[]","parent_id":1}]}
        """.trimIndent())
        val messages = parseMessages(payload)
        assertEquals(listOf("1/a.png"), messages[0].files)
        assertEquals("考察", messages[1].thought)
        assertEquals(1, messages[1].parentId)
    }

    @Test fun sortCachedThreadsOrdersBookmarkedAndNewestUpdatedFirst() {
        val threads = listOf(
            ThreadItem(id = "legacy", title = "Legacy", model = "gpt-5", updatedAt = ""),
            ThreadItem(id = "old", title = "Old", model = "gpt-5", updatedAt = "2026-10-01T00:00:00Z"),
            ThreadItem(id = "new-whole", title = "New whole", model = "gpt-5", updatedAt = "2026-12-08T10:00:00Z"),
            ThreadItem(id = "new-frac", title = "New frac", model = "gpt-5", updatedAt = "2026-12-08T10:00:00.500000Z"),
            ThreadItem(id = "pin-old", title = "Pinned old", model = "gpt-5", isBookmarked = true, updatedAt = "2026-09-01T00:00:00Z"),
            ThreadItem(id = "pin-new", title = "Pinned new", model = "gpt-5", isBookmarked = true, updatedAt = "2026-12-01T00:00:00Z"),
        )
        assertEquals(
            listOf("pin-new", "pin-old", "new-frac", "new-whole", "old", "legacy"),
            sortCachedThreads(threads).map { it.id },
        )
    }

    @Test fun mergeCachedThreadsPlacesFreshPageOneAheadOfOlderCacheEntries() {
        val existing = listOf(
            ThreadItem(id = "ancient-1", title = "Ancient 1", model = "gpt-5", updatedAt = ""),
            ThreadItem(id = "ancient-2", title = "Ancient 2", model = "gpt-5", updatedAt = "2026-08-01T00:00:00Z"),
            ThreadItem(id = "revived", title = "Old title", model = "gpt-5", updatedAt = "2026-08-02T00:00:00Z"),
        )
        val pageOne = listOf(
            ThreadItem(id = "latest", title = "Latest", model = "gpt-6", updatedAt = "2026-12-08T12:00:00Z"),
            ThreadItem(id = "revived", title = "Updated title", model = "gpt-6", updatedAt = "2026-12-08T11:00:00Z"),
        )
        val merged = mergeCachedThreads(existing, pageOne, prepend = true)
        assertEquals(listOf("latest", "revived", "ancient-2", "ancient-1"), merged.map { it.id })
        assertEquals("Updated title", merged[1].title)
    }

    @Test fun mergeCachedThreadsPrependsPageOneWhenTimestampsAreMissing() {
        val existing = listOf(
            ThreadItem(id = "old-a", title = "Old A", model = "gpt-5", updatedAt = ""),
            ThreadItem(id = "old-b", title = "Old B", model = "gpt-5", updatedAt = ""),
        )
        val pageOne = listOf(
            ThreadItem(id = "new-a", title = "New A", model = "gpt-6", updatedAt = ""),
            ThreadItem(id = "old-b", title = "Old B bumped", model = "gpt-6", updatedAt = ""),
        )
        val merged = mergeCachedThreads(existing, pageOne, prepend = true)
        assertEquals(listOf("new-a", "old-b", "old-a"), merged.map { it.id })
    }
}
