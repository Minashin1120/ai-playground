package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.minashin1120.aiplayground.R

/** Top-right expand / collapse button placed above `#send-btn` inside `.composer-input-shell`. */
@Composable
internal fun ExpandPromptButton(expanded: Boolean, phone: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(if (phone) 8.dp else 9.dp)
    val bg = when {
        expanded && web.isLight -> web.theme.rgb(0.14f)
        expanded -> web.theme.rgb(0.20f)
        web.isLight -> Color(15, 23, 42).copy(alpha = 0.05f)
        else -> Color(148, 163, 184).copy(alpha = 0.08f)
    }
    val border = when {
        expanded && web.isLight -> web.theme.rgb(0.38f)
        expanded -> web.theme.rgb(0.45f)
        web.isLight -> Color(15, 23, 42).copy(alpha = 0.14f)
        else -> Color(148, 163, 184).copy(alpha = 0.18f)
    }
    val tint = when {
        expanded && web.isLight -> web.theme.t700
        expanded -> web.theme200
        web.isLight -> Color(71, 85, 105)
        else -> Color(148, 163, 184)
    }
    Box(
        modifier
            .width(if (phone) 36.48.dp else 40.8.dp)
            .height(if (phone) 21.6.dp else 23.2.dp)
            .clip(shape)
            .background(bg)
            .border(1.dp, border, shape)
            .clickable(role = Role.Button, onClick = onClick)
            .semantics { contentDescription = if (expanded) "入力欄を元に戻す" else "入力欄を拡大" },
        contentAlignment = Alignment.Center,
    ) {
        FaIcon(
            if (expanded) R.drawable.fa_solid_compress_alt else R.drawable.fa_solid_expand_alt,
            null,
            size = if (phone) 10.5.dp else 11.dp,
            tint = tint,
        )
    }
}

/** Near-fullscreen overlay shell for Web `body.prompt-expanded .composer-dock`. */
@Composable
internal fun ExpandedPromptDialog(
    phone: Boolean,
    onDismiss: () -> Unit,
    content: @Composable ColumnScope.(MutableInteractionSource, FocusRequester) -> Unit,
) {
    val web = LocalWebPalette.current
    val visible = LocalModalVisible.current
    val interaction = remember { MutableInteractionSource() }
    val focusRequester = remember { FocusRequester() }
    LaunchedEffect(visible) { if (visible) runCatching { focusRequester.requestFocus() } }
    val panelCorner = if (phone) 16.dp else 20.dp
    val panelShape = RoundedCornerShape(panelCorner)
    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
    ) {
        WebModalWindow(blur = 10.dp)
        Box(Modifier.fillMaxSize().modalBackdropDismiss(true, onDismiss)) {
            WebModalScrim(
                color = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.36f)
                else Color(2, 6, 23).copy(alpha = 0.62f),
            )
            ModalPanelMotion(
                fullScreen = phone,
                onDismissRequest = onDismiss,
                modifier = Modifier.fillMaxSize(),
            ) {
                Column(
                    Modifier.fillMaxSize().safeDrawingPadding().imePadding()
                        .padding(if (phone) 7.2.dp else 12.dp)
                        .backdropGlassModalPanel(
                            web = web,
                            shape = panelShape,
                            cornerRadius = panelCorner,
                            fallbackColor = if (web.isLight) Color(248, 250, 252).copy(alpha = 0.98f) else Color(10, 15, 28).copy(alpha = 0.96f),
                            fallbackBorder = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.16f) else Color(148, 163, 184).copy(alpha = 0.24f),
                        )
                        .modalPanelTaps()
                        .padding(if (phone) 8.dp else 12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    content(interaction, focusRequester)
                }
            }
        }
    }
}
