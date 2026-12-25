package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.ComposeFoundationFlags
import androidx.compose.foundation.ExperimentalFoundationApi
import com.minashin1120.aiplayground.PlaygroundApplication
import com.minashin1120.aiplayground.data.MATH_STEPS_EXPLAIN_SELECTION_PROMPT
import com.minashin1120.aiplayground.data.MATH_STEPS_WHY_SELECTION_PROMPT
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@OptIn(ExperimentalFoundationApi::class)
class QuoteSelectionTest {
    /** The "Quote" item lives in [LocalTextToolbar][androidx.compose.ui.platform.LocalTextToolbar], which the new context menu bypasses. */
    @Test fun applicationKeepsTheTextToolbarThatOffersQuote() {
        assertTrue(RuntimeEnvironment.getApplication() is PlaygroundApplication)
        assertFalse(ComposeFoundationFlags.isNewContextMenuEnabled)
    }

    /** The `handle_changes` of `ui.press`: only changes while no finger is down on the conversation. */
    @Test fun selectionChangesBetweenPressesCountAsHandleDrags() {
        SelectionSignals.takeHandleChanges()
        SelectionSignals.pressStarted()
        SelectionSignals.changed()
        SelectionSignals.pressEnded()
        SelectionSignals.changed()
        SelectionSignals.changed()
        assertEquals(2, SelectionSignals.takeHandleChanges())
        assertEquals(0, SelectionSignals.takeHandleChanges())
    }

    @Test fun mathStepsExplainSelectionPromptMatchesWeb() {
        assertEquals("この部分がわかりません。わかりやすく説明してください。", MATH_STEPS_EXPLAIN_SELECTION_PROMPT)
    }

    @Test fun mathStepsWhySelectionPromptMatchesWeb() {
        assertEquals("なぜそうなるのか、なぜそれが出てくるのか、理由を中心にわかりやすく説明してください。", MATH_STEPS_WHY_SELECTION_PROMPT)
    }
}
