package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R

/*
 * Native file card box rendered inside assistant Markdown replies for created/edited files
 * (e.g. `📄 **ファイルを作成しました:** [name](/files/...)`). Tapping opens the in-app FileViewerDialog.
 */

internal val LocalOpenFileRequest = compositionLocalOf<((FileViewRequest) -> Unit)?> { null }

private data class FileCardVisual(
    val iconRes: Int,
    val badgeBg: Color,
    val badgeTint: Color,
    val extLabel: String,
)

private fun fileCardVisual(displayName: String, reference: String): FileCardVisual {
    val ext = displayName.substringBefore('?').substringAfterLast('.', "")
        .ifBlank { reference.substringBefore('?').substringAfterLast('.', "") }
        .lowercase()
    val label = ext.uppercase().take(8)
    return when (ext) {
        "docx", "doc" -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file_lines,
            badgeBg = Color(0xFF2563EB).copy(alpha = 0.18f),
            badgeTint = Color(0xFF60A5FA),
            extLabel = label.ifBlank { "DOCX" },
        )
        "xlsx", "xlsm", "xls", "csv", "tsv" -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file_lines,
            badgeBg = Color(0xFF16A34A).copy(alpha = 0.18f),
            badgeTint = Color(0xFF4ADE80),
            extLabel = label.ifBlank { "XLSX" },
        )
        "pptx", "ppt" -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file_lines,
            badgeBg = Color(0xFFEA580C).copy(alpha = 0.18f),
            badgeTint = Color(0xFFFB923C),
            extLabel = label.ifBlank { "PPTX" },
        )
        "pdf" -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file_pdf,
            badgeBg = Color(0xFFDC2626).copy(alpha = 0.18f),
            badgeTint = Color(0xFFF87171),
            extLabel = "PDF",
        )
        "txt", "md", "markdown", "json", "xml", "html", "htm", "mhtml", "mht", "py", "js", "ts", "kt", "java", "yaml", "yml" -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file_lines,
            badgeBg = Color(0xFF6366F1).copy(alpha = 0.18f),
            badgeTint = Color(0xFFA5B4FC),
            extLabel = label.ifBlank { "TEXT" },
        )
        else -> FileCardVisual(
            iconRes = R.drawable.fa_solid_file,
            badgeBg = Color(0xFF64748B).copy(alpha = 0.2f),
            badgeTint = Color(0xFF94A3B8),
            extLabel = label.ifBlank { "FILE" },
        )
    }
}

@Composable
internal fun FileCardBlock(
    block: MarkdownBlock.FileCard,
    onOpen: (String) -> Unit,
) {
    val web = LocalWebPalette.current
    val openRequest = LocalOpenFileRequest.current
    val visual = fileCardVisual(block.displayName, block.reference)
    val shape = RoundedCornerShape(12.dp)
    val cardBg = if (web.isLight) Color(0xFFF8FAFC) else Color(15, 23, 42).copy(alpha = 0.88f)
    val titleColor = if (web.isLight) Color(0xFF0F172A) else Color(0xFFF1F5F9)
    val subColor = if (web.isLight) Color(0xFF475569) else Color(0xFF94A3B8)

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .widthIn(max = 420.dp)
            .clip(shape)
            .background(cardBg)
            .border(1.dp, web.line, shape)
            .clickable(role = Role.Button, onClickLabel = block.displayName) {
                if (openRequest != null) {
                    openRequest(
                        FileViewRequest(
                            reference = block.reference,
                            displayName = block.displayName,
                        ),
                    )
                } else {
                    onOpen(block.reference)
                }
            }
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            modifier = Modifier
                .size(40.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(visual.badgeBg),
            contentAlignment = Alignment.Center,
        ) {
            FaIcon(visual.iconRes, null, size = 18.dp, tint = visual.badgeTint)
        }
        Column(
            modifier = Modifier.weight(1f),
            verticalArrangement = Arrangement.spacedBy(3.dp),
        ) {
            if (block.label.isNotBlank()) {
                Text(
                    text = block.label,
                    fontSize = 11.sp,
                    lineHeight = 14.sp,
                    color = subColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(
                text = block.displayName,
                fontSize = 13.5.sp,
                lineHeight = 18.sp,
                fontWeight = FontWeight.SemiBold,
                color = titleColor,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    text = visual.extLabel,
                    fontSize = 10.sp,
                    lineHeight = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = visual.badgeTint,
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(visual.badgeBg)
                        .padding(horizontal = 5.dp, vertical = 1.dp),
                )
                Text(
                    text = "タップして確認",
                    fontSize = 11.sp,
                    lineHeight = 14.sp,
                    color = subColor,
                )
            }
        }
        FaIcon(R.drawable.fa_solid_chevron_right, null, size = 12.dp, tint = subColor)
    }
}
