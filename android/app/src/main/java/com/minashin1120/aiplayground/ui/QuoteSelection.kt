package com.minashin1120.aiplayground.ui

import android.content.ClipData
import android.os.Build
import android.view.ActionMode
import android.view.Menu
import android.view.MenuItem
import android.view.View
import android.view.inspector.WindowInspector
import androidx.annotation.RequiresApi
import androidx.compose.foundation.ComposeFoundationFlags
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.hapticfeedback.HapticFeedback
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.Clipboard
import androidx.compose.ui.platform.ClipboardManager
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalTextToolbar
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.TextToolbar
import androidx.compose.ui.platform.TextToolbarStatus
import androidx.compose.ui.text.AnnotatedString

/*
 * Web `#quote-popover`: selecting text in the conversation offers "Quote", which puts the selection in
 * the composer quote bar. Compose does not expose the selected text, so the Quote item asks the
 * selection to copy itself and the clipboard wrappers below hand that one copy to [onQuote] instead of
 * the system clipboard.
 */

/**
 * Compose Foundation 1.9 turned on its new text context menu by default, and SelectionContainer then
 * builds its own toolbar instead of asking [LocalTextToolbar], so "Quote" never appeared. Keep the
 * [TextToolbar] path; call once before any content is composed.
 */
@OptIn(ExperimentalFoundationApi::class)
internal fun useQuoteSelectionToolbar() {
    ComposeFoundationFlags.isNewContextMenuEnabled = false
}

/**
 * Counts what the conversation's text selections did, for the `ui.press` entry of ログの収集を強化: Compose
 * plays [HapticFeedbackType.TextHandleMove] whenever a touch selection changes, and shows the toolbar after it.
 * A change while no finger is down on the conversation can only come from dragging a selection handle, whose
 * popup window takes that touch.
 */
internal object SelectionSignals {
    @Volatile private var changes = 0
    @Volatile private var menus = 0
    @Volatile private var pressing = false
    @Volatile private var handleChanges = 0

    fun snapshot(): Pair<Int, Int> = changes to menus
    fun changed() {
        changes++
        if (!pressing) handleChanges++
    }
    fun menuShown() { menus++ }
    fun pressStarted() { pressing = true }
    fun pressEnded() { pressing = false }
    /** Handle-drag changes since the last call. */
    fun takeHandleChanges(): Int = handleChanges.also { handleChanges = 0 }
}

/**
 * The app's shown windows in screen dp, as "class x,y wxh" (Compose popups such as the selection handles are
 * `PopupLayout`, the floating toolbar is `PopupDecorView`), so a log shows whether the handles appeared and where.
 */
internal fun visibleWindows(density: Float): List<String> =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && density > 0f) runCatching { shownWindows(density) }.getOrDefault(emptyList())
    else emptyList()

@RequiresApi(Build.VERSION_CODES.Q)
private fun shownWindows(density: Float): List<String> =
    WindowInspector.getGlobalWindowViews().filter { it.isShown }.map { view ->
        val at = IntArray(2)
        view.getLocationOnScreen(at)
        fun dp(px: Int) = (px / density).toInt()
        "${view.javaClass.simpleName} ${dp(at[0])},${dp(at[1])} ${dp(view.width)}x${dp(view.height)}"
    }

private class SelectionHaptics(private val base: HapticFeedback, private val trace: InteractionTrace) : HapticFeedback {
    override fun performHapticFeedback(hapticFeedbackType: HapticFeedbackType) {
        if (hapticFeedbackType == HapticFeedbackType.TextHandleMove) { SelectionSignals.changed(); trace.selectionChanges++ }
        base.performHapticFeedback(hapticFeedbackType)
    }
}

private enum class QuoteCaptureMode { None, Quote, MathExplain, MathWhy }

private class QuoteCapture {
    var mode = QuoteCaptureMode.None
}

private class QuoteClipboardManager(
    private val base: ClipboardManager,
    private val capture: QuoteCapture,
    private val onQuote: (String) -> Unit,
    private val onMathExplain: ((String) -> Unit)? = null,
    private val onMathWhy: ((String) -> Unit)? = null,
) : ClipboardManager by base {
    override fun setText(annotatedString: AnnotatedString) {
        when (capture.mode) {
            QuoteCaptureMode.Quote -> {
                capture.mode = QuoteCaptureMode.None
                onQuote(annotatedString.text)
            }
            QuoteCaptureMode.MathExplain -> {
                capture.mode = QuoteCaptureMode.None
                onMathExplain?.invoke(annotatedString.text)
            }
            QuoteCaptureMode.MathWhy -> {
                capture.mode = QuoteCaptureMode.None
                onMathWhy?.invoke(annotatedString.text)
            }
            QuoteCaptureMode.None -> base.setText(annotatedString)
        }
    }
}

private class QuoteClipboard(
    private val base: Clipboard,
    private val capture: QuoteCapture,
    private val onQuote: (String) -> Unit,
    private val onMathExplain: ((String) -> Unit)? = null,
    private val onMathWhy: ((String) -> Unit)? = null,
) : Clipboard by base {
    override suspend fun setClipEntry(clipEntry: ClipEntry?) {
        val currentMode = capture.mode
        if (currentMode != QuoteCaptureMode.None) {
            capture.mode = QuoteCaptureMode.None
            val text = clipEntry?.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.text?.toString().orEmpty()
            when (currentMode) {
                QuoteCaptureMode.Quote -> onQuote(text)
                QuoteCaptureMode.MathExplain -> onMathExplain?.invoke(text)
                QuoteCaptureMode.MathWhy -> onMathWhy?.invoke(text)
                QuoteCaptureMode.None -> Unit
            }
        } else base.setClipEntry(clipEntry)
    }
}

/** Floating selection toolbar with the platform Copy / Select all plus "Quote" (and "わからない" / "なぜ" in math steps). */
private class QuoteTextToolbar(
    private val view: View,
    private val capture: QuoteCapture,
    private val trace: InteractionTrace,
    private val hasMathExplain: () -> Boolean = { false },
    private val hasMathWhy: () -> Boolean = { false },
) : TextToolbar {
    private var actionMode: ActionMode? = null
    private var lastRequestLogMs: Long? = null
    private var contentRect = Rect.Zero
    private var onCopy: (() -> Unit)? = null
    private var onSelectAll: (() -> Unit)? = null

    override var status: TextToolbarStatus = TextToolbarStatus.Hidden
        private set

    private val callback = object : ActionMode.Callback2() {
        override fun onCreateActionMode(mode: ActionMode, menu: Menu): Boolean {
            populate(menu)
            trace.toolbarCreates++
            trace.log("created", "done", "window_focused" to view.hasWindowFocus(), "attached" to view.isAttachedToWindow)
            return true
        }

        override fun onPrepareActionMode(mode: ActionMode, menu: Menu): Boolean {
            menu.clear()
            populate(menu)
            return true
        }

        override fun onActionItemClicked(mode: ActionMode, item: MenuItem): Boolean {
            val action = when (item.itemId) {
                ID_QUOTE -> "quote"
                ID_MATH_EXPLAIN -> "math_explain"
                ID_MATH_WHY -> "math_why"
                ID_COPY -> "copy"
                ID_SELECT_ALL -> "select_all"
                else -> null
            }
            if (action != null) trace.log("action", "start", "ui_action" to action)
            when (item.itemId) {
                // The copy may reach the clipboard asynchronously; the wrappers disarm when they take it.
                ID_QUOTE -> { capture.mode = QuoteCaptureMode.Quote; onCopy?.invoke() }
                ID_MATH_EXPLAIN -> { capture.mode = QuoteCaptureMode.MathExplain; onCopy?.invoke() }
                ID_MATH_WHY -> { capture.mode = QuoteCaptureMode.MathWhy; onCopy?.invoke() }
                ID_COPY -> onCopy?.invoke()
                ID_SELECT_ALL -> onSelectAll?.invoke()
                else -> return false
            }
            if (item.itemId != ID_SELECT_ALL) mode.finish()
            trace.log("action", "done", "ui_action" to action)
            return true
        }

        override fun onDestroyActionMode(mode: ActionMode) {
            trace.toolbarDestroys++
            trace.actionModeActive = false
            trace.log("destroyed")
            actionMode = null
            status = TextToolbarStatus.Hidden
        }

        override fun onGetContentRect(mode: ActionMode, view: View, outRect: android.graphics.Rect) {
            outRect.set(contentRect.left.toInt(), contentRect.top.toInt(), contentRect.right.toInt(), contentRect.bottom.toInt())
        }
    }

    private fun populate(menu: Menu) {
        if (onCopy != null) {
            menu.add(0, ID_QUOTE, 0, "Quote").setShowAsAction(MenuItem.SHOW_AS_ACTION_ALWAYS)
            if (hasMathExplain()) {
                menu.add(0, ID_MATH_EXPLAIN, 1, "わからない").setShowAsAction(MenuItem.SHOW_AS_ACTION_ALWAYS)
            }
            if (hasMathWhy()) {
                menu.add(0, ID_MATH_WHY, 2, "なぜ").setShowAsAction(MenuItem.SHOW_AS_ACTION_ALWAYS)
            }
            menu.add(0, ID_COPY, 3, android.R.string.copy).setShowAsAction(MenuItem.SHOW_AS_ACTION_ALWAYS)
        }
        if (onSelectAll != null) menu.add(0, ID_SELECT_ALL, 4, android.R.string.selectAll).setShowAsAction(MenuItem.SHOW_AS_ACTION_IF_ROOM)
    }

    override fun showMenu(
        rect: Rect,
        onCopyRequested: (() -> Unit)?,
        onPasteRequested: (() -> Unit)?,
        onCutRequested: (() -> Unit)?,
        onSelectAllRequested: (() -> Unit)?,
    ) {
        contentRect = rect
        capture.mode = QuoteCaptureMode.None
        SelectionSignals.menuShown()
        onCopy = onCopyRequested
        onSelectAll = onSelectAllRequested
        trace.toolbarRequests++
        val mode = actionMode
        // Compose may reposition the same menu every frame. Aggregate those requests in
        // the counters; throttle repeated platform refusals to once per second.
        val now = android.os.SystemClock.uptimeMillis()
        val recordRequest = mode == null && (lastRequestLogMs == null || now - lastRequestLogMs!! >= 1_000)
        if (recordRequest) {
            lastRequestLogMs = now
            trace.log("request", "start", "window_focused" to view.hasWindowFocus(), "attached" to view.isAttachedToWindow,
                "selection_width" to rect.width.toInt(), "selection_height" to rect.height.toInt())
        }
        if (mode == null) {
            status = TextToolbarStatus.Shown
            actionMode = view.startActionMode(callback, ActionMode.TYPE_FLOATING)
        } else {
            mode.invalidate()
            mode.invalidateContentRect()
        }
        trace.actionModeActive = actionMode != null
        if (recordRequest) trace.log("shown", if (trace.actionModeActive) "done" else "error",
            "accepted" to trace.actionModeActive, "window_focused" to view.hasWindowFocus())
    }

    override fun hide() {
        trace.toolbarHides++
        trace.actionModeActive = false
        trace.log("hidden")
        status = TextToolbarStatus.Hidden
        actionMode?.finish()
        actionMode = null
    }

    private companion object {
        const val ID_QUOTE = 1
        const val ID_COPY = 2
        const val ID_SELECT_ALL = 3
        const val ID_MATH_EXPLAIN = 4
        const val ID_MATH_WHY = 5
    }
}

/** Gives every text selection inside [content] the Web "Quote" action (and "わからない" / "なぜ" for math steps bubbles). */
@Suppress("DEPRECATION")
@Composable
internal fun ProvideQuoteSelection(
    onQuote: (String) -> Unit,
    onMathExplain: ((String) -> Unit)? = null,
    onMathWhy: ((String) -> Unit)? = null,
    content: @Composable () -> Unit,
) {
    val view = LocalView.current
    val latest = rememberUpdatedState(onQuote)
    val latestMathExplain = rememberUpdatedState(onMathExplain)
    val latestMathWhy = rememberUpdatedState(onMathWhy)
    val capture = remember { QuoteCapture() }
    val trace = rememberInteractionTrace("message")
    val toolbar = remember(view, trace) {
        QuoteTextToolbar(view, capture, trace, { latestMathExplain.value != null }, { latestMathWhy.value != null })
    }
    val baseManager = LocalClipboardManager.current
    val baseClipboard = LocalClipboard.current
    val baseHaptics = LocalHapticFeedback.current
    val haptics = remember(baseHaptics, trace) { SelectionHaptics(baseHaptics, trace) }
    val manager = remember(baseManager) {
        QuoteClipboardManager(
            baseManager,
            capture,
            onQuote = { text -> latest.value(text.trim()) },
            onMathExplain = { text -> latestMathExplain.value?.invoke(text.trim()) },
            onMathWhy = { text -> latestMathWhy.value?.invoke(text.trim()) },
        )
    }
    val clipboard = remember(baseClipboard) {
        QuoteClipboard(
            baseClipboard,
            capture,
            onQuote = { text -> latest.value(text.trim()) },
            onMathExplain = { text -> latestMathExplain.value?.invoke(text.trim()) },
            onMathWhy = { text -> latestMathWhy.value?.invoke(text.trim()) },
        )
    }
    CompositionLocalProvider(
        LocalInteractionTrace provides trace,
        LocalTextToolbar provides toolbar,
        LocalClipboardManager provides manager,
        LocalClipboard provides clipboard,
        LocalHapticFeedback provides haptics,
        content = content,
    )
}

private class MathCopyClipboardManager(private val base: ClipboardManager) : ClipboardManager by base {
    override fun setText(annotatedString: AnnotatedString) {
        val text = MathCopyText.restore(annotatedString.text)
        base.setText(if (text == annotatedString.text) annotatedString else AnnotatedString(text))
    }
}

private class MathCopyClipboard(private val base: Clipboard) : Clipboard by base {
    override suspend fun setClipEntry(clipEntry: ClipEntry?) {
        val data = clipEntry?.clipData
        val text = data?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.text?.toString()
        val restored = text?.let(MathCopyText::restore)
        if (data == null || restored == null || restored == text) base.setClipEntry(clipEntry)
        else base.setClipEntry(ClipEntry(ClipData.newPlainText(data.description?.label ?: "text", restored)))
    }
}

/** Copying or quoting a selection gives the formula approximations back in place of their [MathCopyText] tokens. */
@Suppress("DEPRECATION")
@Composable
internal fun ProvideMathCopy(content: @Composable () -> Unit) {
    val baseManager = LocalClipboardManager.current
    val baseClipboard = LocalClipboard.current
    val manager = remember(baseManager) { MathCopyClipboardManager(baseManager) }
    val clipboard = remember(baseClipboard) { MathCopyClipboard(baseClipboard) }
    CompositionLocalProvider(LocalClipboardManager provides manager, LocalClipboard provides clipboard, content = content)
}
