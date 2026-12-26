package com.minashin1120.aiplayground.ui

import android.os.Build
import android.util.Log
import android.view.Window
import android.view.WindowManager
import androidx.annotation.DrawableRes
import androidx.core.view.WindowCompat
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.min
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import kotlin.math.roundToInt

/**
 * Web modal (`.modal-overlay` + `.settings-modal-panel`): a blurred, tinted overlay and a rounded
 * gradient panel with the icon/title/subtitle header, a scrolling body and a right-aligned footer.
 * Phones (< 768dp) inset the panel by 8dp with 18dp corners; wider screens center it up to
 * [panelMaxWidth] with 22dp corners.
 */
@Composable
internal fun PlaygroundDialog(
    onDismissRequest: () -> Unit,
    title: @Composable () -> Unit,
    text: @Composable () -> Unit,
    confirmButton: @Composable () -> Unit,
    dismissButton: @Composable (() -> Unit)? = null,
    @DrawableRes icon: Int? = null,
    subtitle: String? = null,
    panelMaxWidth: Dp = 920.dp,
    fillHeight: Boolean = false,
    /** False when the body lays out its own full-width bars (settings toolbar and tabs). */
    padBody: Boolean = true,
    /** False for modals without the キャンセル／保存 bar (model picker). */
    showFooter: Boolean = true,
    /** Web `.modal-overlay`: a tap outside the panel closes it. False where Web's panel covers the overlay. */
    dismissOnOutsideTap: Boolean = true,
    /** Optional controls placed before the close button (e.g. Lyria's save-to-chat action). */
    headerActions: (@Composable androidx.compose.foundation.layout.RowScope.() -> Unit)? = null,
    /** Semantic color for the header icon (`app-modal-title-icon--*`). */
    tone: WebModalTone = WebModalTone.Theme,
    /** Footer button alignment (Lyria centers its transport controls). */
    footerArrangement: androidx.compose.foundation.layout.Arrangement.Horizontal =
        androidx.compose.foundation.layout.Arrangement.spacedBy(10.dp, androidx.compose.ui.Alignment.End),
) {
    Dialog(
        onDismissRequest,
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
    ) {
        WebModalWindow()
        Box(Modifier.fillMaxSize().modalBackdropDismiss(dismissOnOutsideTap, onDismissRequest)) {
        WebModalScrim()
        BoxWithConstraints(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            val phone = maxWidth < PlaygroundDimens.breakpoint
            val panelModifier = if (phone) {
                Modifier.safeDrawingPadding().padding(8.dp).fillMaxWidth()
                    .then(if (fillHeight) Modifier.fillMaxHeight() else Modifier)
            } else {
                val height = min(maxHeight * 0.9f, 880.dp)
                Modifier.safeDrawingPadding().padding(16.dp).widthIn(max = panelMaxWidth).fillMaxWidth()
                    .then(if (fillHeight) Modifier.height(height) else Modifier.heightIn(max = height))
            }
            ModalPanelMotion(fullScreen = phone, onDismissRequest = onDismissRequest) {
                WebModalPanel(panelModifier.modalPanelTaps(), phone) {
                    WebModalHeader(title = title, onClose = onDismissRequest, phone = phone, icon = icon, subtitle = subtitle, actions = headerActions, tone = tone)
                    Box(
                        Modifier.weight(1f, fill = fillHeight).fillMaxWidth()
                            .then(if (padBody) Modifier.padding(start = if (phone) 12.dp else 18.dp, end = if (phone) 12.dp else 18.dp,
                                top = if (phone) 12.dp else 16.dp, bottom = if (phone) 14.dp else 18.dp) else Modifier),
                    ) { text() }
                    if (showFooter) WebModalFooter(phone, horizontalArrangement = footerArrangement) {
                        dismissButton?.invoke()
                        confirmButton()
                    }
                }
            }
        }
        }
    }
}

/** `.settings-modal-panel` surface: vertical gradient, hairline border, rounded corners. */
@Composable
internal fun WebModalPanel(modifier: Modifier, phone: Boolean, content: @Composable ColumnScope.() -> Unit) {
    val web = LocalWebPalette.current
    val corner = if (phone) 18.dp else 22.dp
    val shape = RoundedCornerShape(corner)
    val background = if (web.isLight) {
        Brush.verticalGradient(listOf(Color.White, Color(0xFFF7F9FC)))
    } else {
        Brush.verticalGradient(listOf(Color(10, 14, 28).copy(alpha = 0.98f), Color(6, 9, 18).copy(alpha = 0.99f)))
    }
    val fallbackBorder = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.10f) else Color.White.copy(alpha = 0.08f)
    Column(
        modifier.backdropGlassModalPanel(
            web = web,
            shape = shape,
            cornerRadius = corner,
            fallbackColor = if (web.isLight) Color.White else Color(10, 14, 28),
            fallbackBorder = fallbackBorder,
            fallbackBrush = background,
        ),
        content = content,
    )
}

/** Web overlay tint (`rgba(3,7,16,.72)`, light `rgba(15,23,42,.35)` unless [color] is given) fading with the modal. */
@Composable
internal fun WebModalScrim(color: Color? = null) {
    val web = LocalWebPalette.current
    val backdropBlur = LocalBackdropBlurEnabled.current
    val visible = LocalModalVisible.current
    val reduce = LocalReduceMotion.current
    val alpha = remember { Animatable(0f) }
    LaunchedEffect(visible) {
        alpha.animateTo(if (visible) 1f else 0f, motionTween(reduce, modalScrimDurationMs(visible), PlaygroundMotion.WebStandard))
    }
    val baseTint = color ?: if (web.isLight) Color(15, 23, 42).copy(alpha = 0.35f) else Color(3, 7, 16).copy(alpha = 0.72f)
    val tint = backdropGlassScrimColor(baseTint, backdropBlur, web.isLight)
    Box(Modifier.fillMaxSize().background(tint.copy(alpha = tint.alpha * alpha.value)))
}

/**
 * Replaces the platform dialog dim with the Web overlay and, where the device supports cross-window
 * blur (Android 12+), blurs what is behind like `backdrop-filter: blur(10px)`. Web fades that blur
 * with the overlay's opacity, so the radius follows the scrim in and out; a blur left at full strength
 * would vanish in a single frame when the window is removed after the close animation.
 */
@Composable
internal fun WebModalWindow(blur: Dp = 10.dp) {
    NoticeWindowHost()
    val view = LocalView.current
    val effectiveBlur = backdropGlassModalBlur(blur, LocalBackdropBlurEnabled.current)
    val blurPx = with(LocalDensity.current) { effectiveBlur.roundToPx() }
    val visible = LocalModalVisible.current
    val reduce = LocalReduceMotion.current
    DisposableEffect(view) {
        val window = (view.parent as? DialogWindowProvider)?.window
        window?.setDimAmount(0f)
        window?.setWindowAnimations(0)
        // Compose's Dialog window is MATCH_PARENT x WRAP_CONTENT when
        // usePlatformDefaultWidth=false. With AnimatedVisibility as the first
        // content, the height can be fixed to the first (zero-height) measure on
        // a cold/emulated device, leaving a full-height panel collapsed. Pin the
        // dialog window to the screen so every Web modal lays out at full size.
        window?.setLayout(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
        )
        if (window != null) {
            configureModalWindowEdgeToEdge(window)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                runCatching { window.addFlags(WindowManager.LayoutParams.FLAG_BLUR_BEHIND) }
            }
        }
        onDispose { }
    }
    LaunchedEffect(view, visible, blurPx) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return@LaunchedEffect
        val window = (view.parent as? DialogWindowProvider)?.window ?: return@LaunchedEffect
        var applied = -1
        fun setRadius(radius: Int) {
            if (radius == applied) return
            applied = radius
            runCatching { window.attributes = window.attributes.apply { blurBehindRadius = radius } }
        }
        val start = window.attributes.blurBehindRadius
        val target = if (visible) blurPx else 0
        if (reduce || start == target) setRadius(target)
        else animate(0f, 1f, animationSpec = tween(modalScrimDurationMs(visible), easing = PlaygroundMotion.WebStandard)) { fraction, _ ->
            setRadius(modalBlurRadius(start, target, fraction))
        }
    }
}

/**
 * Extends a modal dialog window behind the status bar, navigation bar, and display cutout with
 * transparent system bars and no system contrast scrim so [WebModalScrim] spans edge to edge
 * without leaving a gray band along the modal border.
 */
@Suppress("DEPRECATION")
internal fun configureModalWindowEdgeToEdge(window: Window) {
    runCatching {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.VANILLA_ICE_CREAM) {
            window.statusBarColor = android.graphics.Color.TRANSPARENT
            window.navigationBarColor = android.graphics.Color.TRANSPARENT
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isStatusBarContrastEnforced = false
            window.isNavigationBarContrastEnforced = false
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val cutoutMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            } else {
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
            window.attributes = window.attributes.apply { layoutInDisplayCutoutMode = cutoutMode }
        }
    }.onFailure { error ->
        Log.w("WebModalWindow", "configureModalWindowEdgeToEdge failed: ${error.javaClass.simpleName}")
    }
}

/** Blur radius between [from] and [to] at [fraction] of the scrim fade. */
internal fun modalBlurRadius(from: Int, to: Int, fraction: Float): Int =
    (from + (to - from) * fraction.coerceIn(0f, 1f)).roundToInt()
