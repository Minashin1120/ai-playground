package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ProjectFileItem
import com.minashin1120.aiplayground.data.ProjectItem
import com.minashin1120.aiplayground.data.ThreadItem
import java.time.DayOfWeek
import java.time.Instant
import java.time.LocalDate
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit

internal fun projectVisionModelOptions(state: ChatState): List<WebOption> {
    val defaultModel = state.preferences?.defaultVisionModel?.takeIf { it.isNotBlank() } ?: "gemini-3.6-flash"
    val out = mutableListOf(WebOption("", "既定のVisionモデル ($defaultModel)"))
    val seen = HashSet<String>()
    state.account?.models.orEmpty()
        .filter { it.mode == "chat" && it.selectable }
        .forEach { m ->
            if (seen.add(m.id)) out += WebOption(m.id, m.name.ifBlank { m.id })
        }
    return out
}

/**
 * `#project-modal`: Create / Edit Project (name, description, project system prompt,
 * per-project Vision model toggle & model picker for shared image files).
 */
@Composable
internal fun ProjectEditorDialog(
    project: ProjectItem?,
    state: ChatState,
    onDismiss: () -> Unit,
    onSave: (
        name: String,
        description: String,
        instruction: String,
        useVisionForImages: Boolean,
        visionModel: String?,
        done: (Boolean) -> Unit,
    ) -> Unit,
) {
    val web = LocalWebPalette.current
    var name by remember(project?.uuid) { mutableStateOf(project?.name.orEmpty()) }
    var description by remember(project?.uuid) { mutableStateOf(project?.description.orEmpty()) }
    var instruction by remember(project?.uuid) { mutableStateOf(project?.instruction.orEmpty()) }
    var useVision by remember(project?.uuid) { mutableStateOf(project?.useVisionForImages ?: false) }
    var visionModel by remember(project?.uuid) { mutableStateOf(project?.visionModel.orEmpty()) }
    var saving by remember { mutableStateOf(false) }
    var missingName by remember { mutableStateOf(false) }
    val visionOptions = remember(state.account?.models, state.preferences?.defaultVisionModel) {
        projectVisionModelOptions(state)
    }

    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (project == null) "新しいプロジェクト" else "プロジェクトを編集") },
        text = {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                ProjectField("プロジェクト名 *") {
                    TwInput(name, { name = it.take(120) }, "例: 新規アプリ開発")
                }
                ProjectField("説明（任意）") {
                    TwInput(description, { description = it.take(1000) }, "プロジェクトの簡単な説明（任意）")
                }
                ProjectField("プロジェクトのシステムプロンプト") {
                    TwInput(
                        instruction,
                        { instruction = it.take(100_000) },
                        "このプロジェクト内のすべてのチャットに共通で適用する指示を入力してください...",
                        singleLine = false,
                        height = 148.dp,
                    )
                    Text(
                        "全体/ユーザーシステムプロンプトの後、チャット専用プロンプトの前に適用されます。",
                        fontSize = 10.sp, lineHeight = 14.sp, color = web.twText(Tw.gray500),
                        modifier = Modifier.padding(top = 4.dp),
                    )
                }
                val shape = RoundedCornerShape(8.dp)
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clip(shape)
                        .background(web.twBg(Tw.gray900).copy(alpha = 0.6f))
                        .border(1.dp, web.line, shape)
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f).padding(end = 8.dp)) {
                            Text("共有画像ファイルにVisionモデルを使う", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = web.text)
                            Text(
                                "OFF時は画像の中身を読まずメタ情報（ファイル名・サイズ）のみ渡します。ON時は指定したVisionモデルで画像を解析します。",
                                fontSize = 10.sp, lineHeight = 14.sp, color = web.twText(Tw.gray400),
                                modifier = Modifier.padding(top = 2.dp),
                            )
                        }
                        WebToggle(useVision, { useVision = it }, activeColor = Tw.emerald500)
                    }
                    if (useVision) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text("Visionモデル", fontSize = 11.sp, color = web.twText(Tw.gray400))
                            WebSelect(
                                value = visionModel,
                                options = visionOptions,
                                onSelect = { visionModel = it },
                                fillWidth = true,
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                            )
                        }
                    }
                }
            }
        },
        confirmButton = {
            WebButton(
                onClick = {
                    if (name.trim().isEmpty()) {
                        missingName = true
                    } else {
                        saving = true
                        onSave(name.trim(), description.trim(), instruction, useVision, visionModel.ifBlank { null }) {
                            saving = false
                        }
                    }
                },
                variant = WebButtonVariant.Primary,
                enabled = !saving,
            ) { Text(if (saving) "保存中..." else if (project == null) "作成" else "保存") }
        },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") } },
        icon = R.drawable.fa_solid_folder,
        subtitle = "チャットと共有ファイルをまとめる",
        tone = WebModalTone.Info,
        panelMaxWidth = 760.dp,
    )
    if (missingName) BrowserAlertDialog("プロジェクト名を入力してください。") { missingName = false }
}

/** `#project-move-thread-modal`: assign or unassign a chat to/from a project. */
@Composable
internal fun MoveThreadProjectDialog(
    thread: ThreadItem,
    projects: List<ProjectItem>,
    onDismiss: () -> Unit,
    onMove: (projectUuid: String?) -> Unit,
) {
    val web = LocalWebPalette.current
    var selectedUuid by remember(thread.id) { mutableStateOf(thread.projectId.orEmpty()) }
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("プロジェクトへ移動") },
        text = {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    thread.title.ifBlank { "No Title" },
                    fontSize = 12.sp, color = web.twText(Tw.gray400), maxLines = 1, overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(bottom = 4.dp),
                )
                MoveProjectOptionRow(
                    label = "未所属（通常のチャット一覧）",
                    subtitle = "プロジェクトから外す",
                    selected = selectedUuid.isEmpty(),
                    onClick = { selectedUuid = "" },
                )
                projects.forEach { proj ->
                    MoveProjectOptionRow(
                        label = proj.name,
                        subtitle = proj.description.ifBlank { "チャット ${proj.threadCount}件 · ファイル ${proj.fileCount}件" },
                        selected = selectedUuid == proj.uuid,
                        onClick = { selectedUuid = proj.uuid },
                    )
                }
            }
        },
        confirmButton = {
            WebButton(
                onClick = { onMove(selectedUuid.ifBlank { null }) },
                variant = WebButtonVariant.Primary,
            ) { Text("移動") }
        },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") } },
        icon = R.drawable.fa_solid_folder,
        subtitle = "所属先プロジェクトを選択",
        tone = WebModalTone.Info,
        panelMaxWidth = 520.dp,
    )
}

@Composable
private fun MoveProjectOptionRow(label: String, subtitle: String, selected: Boolean, onClick: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(10.dp)
    Row(
        Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(if (selected) web.theme.rgb(0.16f) else web.twBg(Tw.gray900).copy(alpha = 0.5f))
            .border(1.dp, if (selected) web.theme.t500 else web.line, shape)
            .clickable(role = Role.RadioButton, onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        FaIcon(R.drawable.fa_solid_folder, null, size = 14.dp, tint = if (selected) web.theme300 else web.twText(Tw.gray400))
        Column(Modifier.weight(1f)) {
            Text(label, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = web.text, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (subtitle.isNotBlank()) {
                Text(subtitle, fontSize = 11.sp, color = web.twText(Tw.gray400), maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
    }
}

/** Edit optional note/memo for a project shared file. */
@Composable
internal fun ProjectFileNoteDialog(
    file: ProjectFileItem,
    onDismiss: () -> Unit,
    onSave: (note: String) -> Unit,
) {
    var note by remember(file.id) { mutableStateOf(file.note) }
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("ファイルのメモを編集") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(file.filename, fontSize = 12.sp, color = LocalWebPalette.current.twText(Tw.gray400), maxLines = 1, overflow = TextOverflow.Ellipsis)
                TwInput(note, { note = it.take(200) }, "このファイルの用途や説明（モデルへの一覧に添えられます）", singleLine = false, height = 88.dp)
            }
        },
        confirmButton = {
            WebButton(onClick = { onSave(note.trim()) }, variant = WebButtonVariant.Primary) { Text("保存") }
        },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") } },
        icon = R.drawable.fa_solid_file_lines,
        subtitle = "モデルに伝える補助メモ（最大200文字）",
        tone = WebModalTone.Info,
        panelMaxWidth = 520.dp,
    )
}

@Composable
private fun ProjectField(label: String, content: @Composable () -> Unit) {
    val web = LocalWebPalette.current
    Column(Modifier.fillMaxWidth()) {
        Text(label, fontSize = 12.sp, lineHeight = 16.sp, color = web.twText(Tw.gray400), modifier = Modifier.padding(bottom = 4.dp))
        content()
    }
}

private data class ProjectChatDateMeta(
    val key: String,
    val label: String,
    val timeText: String,
)

private val PROJECT_CHAT_TIME_FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("HH:mm")

private fun projectChatDateMeta(isoStr: String, zone: ZoneId = ZoneId.systemDefault()): ProjectChatDateMeta {
    val raw = isoStr.trim()
    if (raw.isEmpty()) return ProjectChatDateMeta("unknown", "日付不明", "")
    val zoned = runCatching { OffsetDateTime.parse(raw).atZoneSameInstant(zone) }.getOrNull()
        ?: runCatching { Instant.parse(raw).atZone(zone) }.getOrNull()
        ?: return ProjectChatDateMeta("unknown", "日付不明", "")
    val targetDate = zoned.toLocalDate()
    val today = LocalDate.now(zone)
    val diffDays = ChronoUnit.DAYS.between(targetDate, today)
    val key = "%04d-%02d-%02d".format(targetDate.year, targetDate.monthValue, targetDate.dayOfMonth)
    val dateSlash = "%04d/%02d/%02d".format(targetDate.year, targetDate.monthValue, targetDate.dayOfMonth)
    val wd = when (targetDate.dayOfWeek) {
        DayOfWeek.SUNDAY -> "日"
        DayOfWeek.MONDAY -> "月"
        DayOfWeek.TUESDAY -> "火"
        DayOfWeek.WEDNESDAY -> "水"
        DayOfWeek.THURSDAY -> "木"
        DayOfWeek.FRIDAY -> "金"
        DayOfWeek.SATURDAY -> "土"
    }
    val label = when (diffDays) {
        0L -> "今日 ($dateSlash)"
        1L -> "昨日 ($dateSlash)"
        else -> "${targetDate.year}年${targetDate.monthValue}月${targetDate.dayOfMonth}日 ($wd)"
    }
    val timeText = zoned.format(PROJECT_CHAT_TIME_FMT)
    return ProjectChatDateMeta(key, label, timeText)
}

/**
 * `#add-project-chat-modal`: pick one or more existing chats (search + multi-select + grouped by date)
 * and add them to the current project.
 */
@Composable
internal fun AddProjectChatDialog(
    project: ProjectItem,
    candidates: List<ThreadItem>,
    query: String,
    loading: Boolean,
    hasNext: Boolean,
    onSearch: (String) -> Unit,
    onLoadMore: () -> Unit,
    onDismiss: () -> Unit,
    onAdd: (List<ThreadItem>) -> Unit,
) {
    val web = LocalWebPalette.current
    var selectedThreads by remember(project.uuid) { mutableStateOf<Map<String, ThreadItem>>(emptyMap()) }
    val selectedList = remember(selectedThreads) { selectedThreads.values.toList() }
    val groups = remember(candidates) {
        val map = LinkedHashMap<String, Pair<String, MutableList<Pair<ThreadItem, String>>>>()
        candidates.forEach { item ->
            val meta = projectChatDateMeta(item.updatedAt)
            val entry = map.getOrPut(meta.key) { meta.label to mutableListOf() }
            entry.second.add(item to meta.timeText)
        }
        map.values.toList()
    }

    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("既存チャットを追加") },
        text = {
            Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                TwInput(
                    value = query,
                    onChange = onSearch,
                    placeholder = "チャット名や内容で検索...",
                    fontSize = 13.sp,
                    padding = 9.dp,
                )
                Row(
                    Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = when {
                            selectedList.size == 1 -> "選択中: 1件（${selectedList.first().title.ifBlank { "New Chat" }}）"
                            selectedList.size > 1 -> "選択中: ${selectedList.size}件"
                            loading && candidates.isEmpty() -> "チャットを読み込み中..."
                            else -> "追加するチャットを選択してください（複数選択可）"
                        },
                        fontSize = 11.sp,
                        color = if (selectedList.isNotEmpty()) web.theme300 else web.twText(Tw.gray400),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    if (selectedList.isNotEmpty()) {
                        Text(
                            text = "選択解除",
                            fontSize = 11.sp,
                            color = web.twText(Tw.gray400),
                            modifier = Modifier
                                .clickable(role = Role.Button) { selectedThreads = emptyMap() }
                                .padding(horizontal = 6.dp, vertical = 2.dp),
                        )
                    }
                }
                Box(Modifier.weight(1f).fillMaxWidth()) {
                    when {
                        loading && candidates.isEmpty() -> {
                            ProjectThreadSkeletonList(count = 5)
                        }
                        candidates.isEmpty() -> {
                            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                Text(
                                    if (query.isNotBlank()) "検索条件に一致するチャットがありません。"
                                    else "追加できる既存のチャットがありません。",
                                    fontSize = 12.sp,
                                    color = web.twText(Tw.gray500),
                                )
                            }
                        }
                        else -> {
                            Column(
                                Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                                verticalArrangement = Arrangement.spacedBy(12.dp),
                            ) {
                                groups.forEach { (dateLabel, items) ->
                                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Row(
                                            Modifier.fillMaxWidth().padding(horizontal = 2.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                        ) {
                                            Text(
                                                dateLabel,
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.SemiBold,
                                                color = web.twText(Tw.gray400),
                                            )
                                            Text(
                                                "${items.size}件",
                                                fontSize = 10.sp,
                                                color = web.twText(Tw.gray500),
                                            )
                                        }
                                        items.forEach { (thread, timeText) ->
                                            val isSelected = selectedThreads.containsKey(thread.id)
                                            val rowShape = RoundedCornerShape(10.dp)
                                            val checkShape = RoundedCornerShape(4.dp)
                                            Row(
                                                Modifier
                                                    .fillMaxWidth()
                                                    .clip(rowShape)
                                                    .background(
                                                        if (isSelected) web.theme.rgb(0.18f)
                                                        else web.twBg(Tw.gray900).copy(alpha = 0.5f),
                                                    )
                                                    .border(
                                                        1.dp,
                                                        if (isSelected) web.theme.t500 else web.line,
                                                        rowShape,
                                                    )
                                                    .clickable(role = Role.Checkbox) {
                                                        selectedThreads = if (isSelected) {
                                                            selectedThreads - thread.id
                                                        } else {
                                                            selectedThreads + (thread.id to thread)
                                                        }
                                                    }
                                                    .padding(horizontal = 10.dp, vertical = 9.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            ) {
                                                // Multi-select checkbox indicator
                                                Box(
                                                    Modifier
                                                        .size(16.dp)
                                                        .clip(checkShape)
                                                        .background(if (isSelected) web.theme.t500 else Color.Transparent)
                                                        .border(
                                                            width = 1.5.dp,
                                                            color = if (isSelected) web.theme.t500 else web.twText(Tw.gray500),
                                                            shape = checkShape,
                                                        ),
                                                    contentAlignment = Alignment.Center,
                                                ) {
                                                    if (isSelected) {
                                                        FaIcon(R.drawable.fa_solid_check, null, size = 10.dp, tint = Color.White)
                                                    }
                                                }
                                                if (thread.isBookmarked) {
                                                    FaIcon(R.drawable.fa_solid_star, null, size = 10.dp, tint = Tw.yellow400)
                                                }
                                                Column(Modifier.weight(1f)) {
                                                    Text(
                                                        thread.title.ifBlank { "New Chat" },
                                                        fontSize = 13.sp,
                                                        fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                                                        color = web.text,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis,
                                                    )
                                                    if (thread.projectName.isNotBlank()) {
                                                        Text(
                                                            "現在の所属: ${thread.projectName}",
                                                            fontSize = 10.sp,
                                                            color = Tw.yellow400,
                                                            maxLines = 1,
                                                            overflow = TextOverflow.Ellipsis,
                                                        )
                                                    }
                                                }
                                                if (timeText.isNotBlank()) {
                                                    Text(
                                                        timeText,
                                                        fontSize = 10.sp,
                                                        color = web.twText(Tw.gray500),
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                                if (hasNext) {
                                    WebButton(
                                        onClick = onLoadMore,
                                        variant = WebButtonVariant.Ghost,
                                        enabled = !loading,
                                        modifier = Modifier.fillMaxWidth(),
                                    ) { Text(if (loading) "読み込み中..." else "さらに読み込む", fontSize = 12.sp) }
                                }
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            WebButton(
                onClick = { if (selectedList.isNotEmpty()) onAdd(selectedList) },
                variant = WebButtonVariant.Primary,
                enabled = selectedList.isNotEmpty(),
            ) { Text(if (selectedList.isNotEmpty()) "${selectedList.size}件を追加" else "追加") }
        },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") } },
        icon = R.drawable.fa_solid_comments,
        subtitle = "「${project.name}」へ追加するチャットを選択（複数選択可）",
        tone = WebModalTone.Info,
        panelMaxWidth = 560.dp,
        fillHeight = true,
    )
}
