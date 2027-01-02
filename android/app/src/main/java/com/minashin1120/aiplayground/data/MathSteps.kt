package com.minashin1120.aiplayground.data

import org.json.JSONObject

/** Prompt sent when the reader taps 「わからない」 on selected text in a Math Steps answer bubble. */
const val MATH_STEPS_EXPLAIN_SELECTION_PROMPT = "この部分がわかりません。わかりやすく説明してください。"

/** Prompt sent when the reader taps 「なぜ」 on selected text in a Math Steps answer bubble. */
const val MATH_STEPS_WHY_SELECTION_PROMPT = "なぜそうなるのか、なぜそれが出てくるのか、理由を中心にわかりやすく説明してください。"

/** Active displayed math step sent automatically with prompts while Math Steps mode is ON. */
data class MathStepContext(
    val messageId: Int?,
    val conversationKey: String,
    val stepIndex: Int,
    val totalSteps: Int,
    val title: String,
    val body: String,
) {
    val key: String get() = "${messageId ?: conversationKey}:$stepIndex"

    fun toJson(): JSONObject = JSONObject().apply {
        messageId?.let { put("message_id", it) }
        put("step_index", stepIndex)
        put("total_steps", totalSteps)
        put("title", title.take(120))
        put("body", body.take(8_000))
    }
}

/**
 * Per-user「数学ステップ解説」settings (server `math_steps_config`). Values and defaults follow the
 * shared contract: basics OFF, level easy, step size normal, diagrams auto, animation ON.
 */
data class MathStepsConfig(
    val basics: Boolean = false,
    val level: String = "easy",
    val stepSize: String = "normal",
    val diagrams: String = "auto",
    val animation: Boolean = true,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("basics", basics)
        .put("level", level)
        .put("step_size", stepSize)
        .put("diagrams", diagrams)
        .put("animation", animation)

    /** Filled values for the serverless prompt placeholders (same wording as the server). */
    fun promptValues(): Map<String, String> = mapOf(
        "math_basics" to if (basics) {
            "ON。冒頭に独立した復習ステップは作らず、新しい用語・公式・性質を初めて使って立式・変形する直前に、やさしい意味と小さな具体例つきで丁寧に説明する（引用への追加質問やノートの続きから説明するときも、独立した復習ステップは作らず、使う直前に必要な根拠だけを簡潔に添える）。"
        } else {
            "OFF。冒頭に前提の復習ステップは作らず、問題の整理から始める。公式を使うときは立式直前に公式名と実際の公式を簡潔に示してから当てはめる（引用への追加質問のときは、引用部分の説明から始める。ノートの続きから説明するときは、ノートの確認から始める）。"
        },
        "math_level" to when (level) {
            "detailed" -> "最重視で丁寧に説明する。王道手順の着眼点、使う値や条件の出どころ、なぜその変形をするかの目的・根拠、そうすると何が分かり次へどうつながるか、抽象概念の小さな具体例、1操作ごとの途中計算（移項・符号変化・因数分解の求め方など）を1つも省略せず、すべての行のあいだに言葉で理由を添える。ただし1ステップ1話題は守る。"
            "normal" -> "高校生くらいの標準的な言葉づかい。参考書の王道手順を使い、数や条件の出どころ・着眼点（なぜそうするか）・理屈（なぜそうなるか）・意味（そうすると何が分かり次にどうつながるか）・途中計算は省略せず、式変形のやり方を毎回明示する。"
            else -> "小学高学年でも追えるやさしさ。gcd・lcm などの英語流の記号は使わず日本語で書き、専門用語はその場で言い換え、なぜそうするか・なぜそうなるか・そうすると何が分かり次にどうつながるかを小さな具体的な数の例つきで丁寧に説明し、数や条件の出どころ・途中計算を1操作も省かず書く。"
        },
        "math_step_size" to when (stepSize) {
            "small" -> "小さめ（代入・移項・因数分解・符号判定など1操作ごとに細かく分ける。説明を無理に短く削らず、なぜそうするか・なぜそうなるか・そうすると何が分かるかを空行で読みやすく区切って丁寧に書き、途中式は省略しない）"
            "large" -> "大きめ（関連する短い計算はまとめてよいが、長くなりすぎないよう適度に分け、出どころ・なぜそうするか・なぜそうなるか・そうすると何が分かるか・途中式は省略しない）"
            else -> "標準（1ステップ1操作を徹底し、長くなりそうなら遠慮なくステップを分ける。説明は簡潔にしすぎず、なぜそうするか・なぜそうなるか・そうすると何が分かり次にどうつながるかが腑に落ちるまで丁寧に書き、途中式は省略しない）"
        },
        "math_diagrams" to if (diagrams == "off") "図は使わない（mathsvg を出力しない。ただし度数分布表や増減表などの表は省略しない。筆算・組立除法・すだれ算・たすき掛けの mathcalc も省略しない）" else "積極的に使う（図形・立体・グラフ・交点・接点・範囲・最大最小・面積・数直線・ヒストグラム・棒グラフ・折れ線グラフ・箱ひげ図・散布図・円グラフなど図が役立つステップでは、前のステップに図があっても必ず mathsvg で描く。筆算・組立除法・すだれ算・たすき掛けは mathsvg ではなく mathcalc で示す。個数制限なし）",
        "math_animation" to if (animation) "使ってよい" else "使わない（静止画のみ）",
    )

    companion object {
        val LEVELS = listOf("easy", "normal", "detailed")
        val STEP_SIZES = listOf("small", "normal", "large")
        val DIAGRAMS = listOf("auto", "off")

        /** Missing or unknown values fall back to the defaults instead of the raw server value. */
        fun parse(raw: Any?): MathStepsConfig {
            val json = when (raw) {
                is JSONObject -> raw
                is String -> runCatching { JSONObject(raw) }.getOrNull()
                else -> null
            } ?: return MathStepsConfig()
            return MathStepsConfig(
                basics = json.optBoolean("basics", false),
                level = json.optString("level").takeIf { it in LEVELS } ?: "easy",
                stepSize = json.optString("step_size").takeIf { it in STEP_SIZES } ?: "normal",
                diagrams = json.optString("diagrams").takeIf { it in DIAGRAMS } ?: "auto",
                animation = if (json.has("animation")) json.optBoolean("animation", true) else true,
            )
        }
    }
}

/** `math_steps_config` of the mobile preferences payload. */
fun JSONObject.mathStepsConfig(): MathStepsConfig = MathStepsConfig.parse(opt("math_steps_config"))

/**
 * Per-message step progress (server `math_steps_state`):
 * `{"current": 0, "max_reached": 0, "simplified": {"2": "..."}, "expanded": {"1": [{"title": "...", "body": "..."}]}}`.
 * `current` is 0-based into the displayed steps (expanded steps included); `max_reached` never decreases.
 * `expanded` replaces an original step with smaller easier steps.
 */
data class MathStepPart(
    val title: String = "",
    val body: String = "",
    val depth: Int = 1,
    val mode: String = "",
)

/** Compact metadata stored on a user message when a displayed Math Step was auto-attached on send. */
data class MathStepAttachment(
    val messageId: Int? = null,
    val stepIndex: Int = 0,
    val totalSteps: Int = 1,
    val title: String = "",
) {
    fun label(): String {
        val base = "表示中ステップ: ステップ ${stepIndex + 1}/${totalSteps.coerceAtLeast(1)}"
        return if (title.isNotBlank()) "$base $title" else base
    }

    fun toJson(): JSONObject = JSONObject().apply {
        messageId?.let { put("message_id", it) }
        put("step_index", stepIndex)
        put("total_steps", totalSteps)
        put("title", title.take(120))
    }

    companion object {
        fun parse(raw: Any?): MathStepAttachment? {
            val json = when (raw) {
                is JSONObject -> raw.takeIf { it !== JSONObject.NULL }
                is String -> runCatching { JSONObject(raw) }.getOrNull()
                else -> null
            } ?: return null
            val stepIndex = json.optInt("step_index", 0).coerceIn(0, MathStepsState.MAX_STEP)
            val totalSteps = maxOf(stepIndex + 1, json.optInt("total_steps", 1).coerceIn(1, MathStepsState.MAX_STEP + 1))
            val rawMid = json.opt("message_id")
            val messageId = when (rawMid) {
                is Number -> rawMid.toInt().takeIf { it > 0 }
                is String -> rawMid.toIntOrNull()?.takeIf { it > 0 }
                else -> null
            }
            val title = json.optString("title").takeUnless { it == "null" }.orEmpty().trim().take(120)
            return MathStepAttachment(messageId, stepIndex, totalSteps, title)
        }
    }
}

/** Restores a full [MathStepContext] for editing a user message that had an attached step. */
fun resolveMathStepContextForEdit(
    attachment: MathStepAttachment,
    allMessages: List<ChatMessage>,
): MathStepContext {
    val target = attachment.messageId?.let { mid -> allMessages.firstOrNull { numericId(it) == mid } }
    val views = target?.let { msg ->
        val orig = parseMathSteps(msg.content)
        if (orig.isNotEmpty()) buildMathStepViews(orig, msg.mathStepsState?.expanded.orEmpty()) else emptyList()
    }.orEmpty()
    val view = views.getOrNull(attachment.stepIndex)
    val cleanBody = if (target != null && view != null) {
        val bodyMd = if (view.expanded) view.body else (target.mathStepsState?.simplified?.get(view.sourceIndex) ?: view.body)
        mathStepsCopyText(bodyMd)
    } else ""
    val totalSteps = maxOf(attachment.stepIndex + 1, attachment.totalSteps, views.size)
    return MathStepContext(
        messageId = attachment.messageId,
        conversationKey = "edit-${attachment.messageId ?: 0}",
        stepIndex = attachment.stepIndex,
        totalSteps = totalSteps,
        title = attachment.title.ifBlank { view?.title.orEmpty() },
        body = cleanBody,
    )
}

data class MathStepsState(
    val current: Int = 0,
    val maxReached: Int = 0,
    val simplified: Map<Int, String> = emptyMap(),
    val expanded: Map<Int, List<MathStepPart>> = emptyMap(),
    val attachedStep: MathStepAttachment? = null,
    val simplifySourceId: Int? = null,
) {
    fun withCurrent(index: Int): MathStepsState =
        copy(current = index.coerceIn(0, MAX_STEP), maxReached = maxOf(maxReached, index.coerceIn(0, MAX_STEP)))

    fun withSimplified(index: Int, text: String): MathStepsState =
        copy(simplified = simplified + (index to text.take(MAX_SIMPLIFIED_CHARS)))

    fun toJson(): JSONObject = JSONObject()
        .put("current", current)
        .put("max_reached", maxReached)
        .apply {
            attachedStep?.let { put("attached_step", it.toJson()) }
            simplifySourceId?.takeIf { it > 0 }?.let { put("simplify_source_id", it) }
        }
        .put("simplified", JSONObject().apply {
            var budget = MAX_SIMPLIFIED_TOTAL
            simplified.toSortedMap().forEach { (index, text) ->
                if (budget <= 0) return@forEach
                val value = text.take(minOf(MAX_SIMPLIFIED_CHARS, budget))
                put(index.toString(), value)
                budget -= value.length
            }
        })
        .put("expanded", JSONObject().apply {
            var budget = MAX_SIMPLIFIED_TOTAL
            for ((index, parts) in expanded.toSortedMap()) {
                if (budget <= 0) break
                val rows = org.json.JSONArray()
                for (part in parts.take(MAX_EXPANDED_PER_STEP)) {
                    if (budget <= 0) break
                    val body = part.body.take(minOf(MAX_SIMPLIFIED_CHARS, budget))
                    if (body.isBlank()) continue
                    rows.put(
                        JSONObject()
                            .put("title", part.title.take(MAX_EXPANDED_TITLE))
                            .put("body", body)
                            .put("depth", part.depth.coerceIn(1, MAX_SIMPLIFY_DEPTH))
                            .apply { if (part.mode == "why") put("mode", "why") }
                    )
                    budget -= body.length
                }
                if (rows.length() > 0) put(index.toString(), rows)
            }
        })

    companion object {
        const val MAX_STEP = 120
        const val MAX_SIMPLIFIED_CHARS = 20_000
        const val MAX_SIMPLIFIED_TOTAL = 100_000
        const val MAX_EXPANDED_PER_STEP = 24
        const val MAX_EXPANDED_TITLE = 120
        const val MAX_SIMPLIFY_DEPTH = 4

        /** Parses the message payload field; null when the server has no state for this message. */
        fun parse(raw: Any?): MathStepsState? {
            val json = when (raw) {
                is JSONObject -> raw.takeIf { it !== JSONObject.NULL }
                is String -> runCatching { JSONObject(raw) }.getOrNull()
                else -> null
            } ?: return null
            val current = json.optInt("current", 0).coerceIn(0, MAX_STEP)
            val maxReached = maxOf(json.optInt("max_reached", current).coerceIn(0, MAX_STEP), current)
            var budget = MAX_SIMPLIFIED_TOTAL
            val simplified = LinkedHashMap<Int, String>()
            val rows = json.optJSONObject("simplified")
            if (rows != null) {
                rows.keys().asSequence().sortedBy { it.toIntOrNull() ?: Int.MAX_VALUE }.forEach { key ->
                    val index = key.toIntOrNull() ?: return@forEach
                    if (index < 0 || index > MAX_STEP || budget <= 0) return@forEach
                    val text = rows.optString(key)
                    if (text.isBlank() || text == "null") return@forEach
                    val value = text.take(minOf(MAX_SIMPLIFIED_CHARS, budget))
                    simplified[index] = value
                    budget -= value.length
                }
            }
            val expanded = LinkedHashMap<Int, List<MathStepPart>>()
            val expandedRows = json.optJSONObject("expanded")
            if (expandedRows != null) {
                expandedRows.keys().asSequence().sortedBy { it.toIntOrNull() ?: Int.MAX_VALUE }.forEach { key ->
                    val index = key.toIntOrNull() ?: return@forEach
                    if (index < 0 || index > MAX_STEP || budget <= 0) return@forEach
                    val list = expandedRows.optJSONArray(key) ?: return@forEach
                    val parts = ArrayList<MathStepPart>()
                    for (i in 0 until minOf(list.length(), MAX_EXPANDED_PER_STEP)) {
                        if (budget <= 0) break
                        val item = list.optJSONObject(i) ?: continue
                        val body = item.optString("body")
                        if (body.isBlank() || body == "null") continue
                        val value = body.take(minOf(MAX_SIMPLIFIED_CHARS, budget))
                        val partDepth = item.optInt("depth", 1).coerceIn(1, MAX_SIMPLIFY_DEPTH)
                        val partMode = if (item.optString("mode") == "why") "why" else ""
                        parts += MathStepPart(item.optString("title").take(MAX_EXPANDED_TITLE), value, partDepth, partMode)
                        budget -= value.length
                    }
                    if (parts.isNotEmpty()) expanded[index] = parts
                }
            }
            val attachedStep = MathStepAttachment.parse(json.opt("attached_step"))
            val rawSourceId = json.opt("simplify_source_id")
            val simplifySourceId = when (rawSourceId) {
                is Number -> rawSourceId.toInt().takeIf { it > 0 }
                is String -> rawSourceId.toIntOrNull()?.takeIf { it > 0 }
                else -> null
            }
            return MathStepsState(current, maxReached, simplified, expanded, attachedStep, simplifySourceId)
        }
    }
}

/** One navigable row: an original step, or a smaller step created by 「もっとやさしく」. */
data class MathStepView(
    val index: Int,
    val sourceIndex: Int,
    val partIndex: Int?,
    val expanded: Boolean,
    val title: String,
    val body: String,
    val partCount: Int = 0,
    val depth: Int = 0,
    val problemLabel: String = "",
    val mode: String = "",
)

private val PROBLEM_LABEL_PREFIX_RE = Regex("""^【([^】]{1,24})】\s*(.*)$""")
private val PROBLEM_LABEL_TOKEN_RE = Regex("""(?:大問|小問|問題|問|基礎問|演習|練習|例題|類題|発展|確認|チェック|\d|[（(][0-9a-zA-ZivxIVX]+[）)])""")

/** Splits a leading `【大問1（1）】` style label from a step heading (Web `splitMathStepProblemLabel`). */
fun splitMathStepProblemLabel(rawTitle: String): Pair<String, String> {
    val full = rawTitle.trim()
    val match = PROBLEM_LABEL_PREFIX_RE.matchEntire(full)
    if (match != null && PROBLEM_LABEL_TOKEN_RE.containsMatchIn(match.groupValues[1])) {
        return match.groupValues[1].trim() to match.groupValues[2].trim()
    }
    return "" to full
}

/** Flattens original steps plus saved expanded replacements (same contract as Web). */
fun buildMathStepViews(
    original: List<MathStep>,
    expanded: Map<Int, List<MathStepPart>>,
): List<MathStepView> {
    val out = ArrayList<MathStepView>()
    for (step in original) {
        val (parentLabel, parentTitle) = splitMathStepProblemLabel(step.title)
        val parts = expanded[step.index]
        if (!parts.isNullOrEmpty()) {
            parts.forEachIndexed { partIndex, part ->
                val (partLabel, partTitle) = splitMathStepProblemLabel(part.title)
                val resolvedLabel = partLabel.ifEmpty { parentLabel }
                val resolvedTitle = if (partLabel.isNotEmpty()) partTitle else part.title.ifBlank { parentTitle }
                out += MathStepView(
                    index = out.size,
                    sourceIndex = step.index,
                    partIndex = partIndex,
                    expanded = true,
                    title = resolvedTitle,
                    body = part.body,
                    partCount = parts.size,
                    depth = part.depth.coerceIn(1, MathStepsState.MAX_SIMPLIFY_DEPTH),
                    problemLabel = resolvedLabel,
                    mode = if (part.mode == "why") "why" else "",
                )
            }
        } else {
            out += MathStepView(
                index = out.size,
                sourceIndex = step.index,
                partIndex = null,
                expanded = false,
                title = parentTitle,
                body = step.body,
                partCount = 0,
                depth = 0,
                problemLabel = parentLabel,
            )
        }
    }
    return out.take(MathStepsState.MAX_STEP + 1)
}

/** Label badge shown on expanded steps (same wording as Web `mathStepsBadgeText`). */
fun mathStepBadgeText(view: MathStepView): String {
    if (!view.expanded) return ""
    val lv = if (view.depth >= 2) " Lv.${view.depth}" else ""
    val pos = if (view.partCount > 1) " ${(view.partIndex ?: 0) + 1}/${view.partCount}" else ""
    val prefix = if (view.mode == "why") "理由を追加" else "やさしい説明"
    return "$prefix$lv$pos"
}

/**
 * Computes the horizontal swipe distance threshold from the step viewport width (22%, clamped).
 */
fun mathStepSwipeDistanceThreshold(
    containerWidthPx: Float,
    minThresholdPx: Float,
    maxThresholdPx: Float,
): Float {
    if (containerWidthPx <= 0f) return minThresholdPx
    return (containerWidthPx * 0.22f).coerceIn(minThresholdPx, maxThresholdPx)
}

/**
 * Decides whether a horizontal swipe across a Math Steps body switches steps (`+1` next, `-1` prev, `0` stay).
 */
fun resolveMathStepSwipeDelta(
    dragPx: Float,
    velocityPxPerSec: Float,
    current: Int,
    lastIndex: Int,
    thresholdPx: Float,
    flickMinPx: Float,
    flickVelocityPxPerSec: Float,
): Int {
    if (lastIndex <= 0) return 0
    val absDrag = kotlin.math.abs(dragPx)
    val sameDirection = velocityPxPerSec == 0f || (velocityPxPerSec * dragPx > 0f)
    val passes = absDrag >= thresholdPx ||
        (sameDirection && absDrag >= flickMinPx && kotlin.math.abs(velocityPxPerSec) >= flickVelocityPxPerSec)
    if (!passes) return 0
    return when {
        dragPx < 0f && current < lastIndex -> 1
        dragPx > 0f && current > 0 -> -1
        else -> 0
    }
}

/** Rubber-bands a horizontal drag offset when pulling past the first or last step. */
fun clampMathStepDragOffset(
    rawDragPx: Float,
    current: Int,
    lastIndex: Int,
    maxDragPx: Float,
    boundaryMaxPx: Float,
): Float {
    val blocked = (rawDragPx < 0f && current >= lastIndex) || (rawDragPx > 0f && current <= 0)
    return if (blocked) {
        (rawDragPx * 0.22f).coerceIn(-boundaryMaxPx, boundaryMaxPx)
    } else {
        rawDragPx.coerceIn(-maxDragPx, maxDragPx)
    }
}

/** Visual role of one section inside a step body (Web `parseMathStepSections`). */
enum class MathStepSectionKind { EXPLAIN, CALC, ANSWER }

/** One labeled card inside a step body (`### 説明` / `### ノートに書く式` / `### 答え`). */
data class MathStepSection(
    val kind: MathStepSectionKind,
    val label: String,
    val body: String,
)

private val SECTION_SUBHEADING = Regex("""^\s{0,3}#{3,6}\s+(.+?)\s*#*\s*$""")
private val SECTION_ANSWER_RE = Regex("""^(?:最終的な?)?(?:答え|答えの確認|解答の確認|結論)(?:$|[\s（(：:・／/])""")
private val SECTION_CALC_RE = Regex("""^(?:ノートに書く(?:式|こと|手順|計算|証明)?|計算|途中式|式変形|式|書き直す式|証明|解答)(?:$|[\s（(：:・／/])""")
private val SECTION_EXPLAIN_RE = Regex("""^(?:説明|解説|考え方|ポイント|見取り図|方針|作戦|公式|例|具体例|確認|理由|メモ|おさらい|前提)(?:$|[\s（(：:・／/])""")

private fun classifyMathStepSectionHeading(rawHeading: String): Pair<MathStepSectionKind, String>? {
    val label = rawHeading.trim().trim('*').trimEnd(':', '：').trim()
    if (label.isEmpty()) return null
    return when {
        SECTION_ANSWER_RE.containsMatchIn(label) -> MathStepSectionKind.ANSWER to label
        SECTION_CALC_RE.containsMatchIn(label) -> MathStepSectionKind.CALC to label
        SECTION_EXPLAIN_RE.containsMatchIn(label) -> MathStepSectionKind.EXPLAIN to label
        else -> null
    }
}

/**
 * Splits a step body on `### 説明` / `### ノートに書く式` / `### 答え` headings outside fenced code.
 * Returns emptyList() when no section heading is found so older answers render as a single block.
 */
fun parseMathStepSections(markdown: String): List<MathStepSection> {
    if (markdown.isBlank()) return emptyList()
    val lines = markdown.replace("\r\n", "\n").replace('\r', '\n').split('\n')
    val sections = ArrayList<Triple<MathStepSectionKind, String, StringBuilder>>()
    val leading = StringBuilder()
    var current: Triple<MathStepSectionKind, String, StringBuilder>? = null
    var fence: String? = null
    for (line in lines) {
        val fenceMatch = FENCE_LINE.find(line)
        if (fence == null && fenceMatch != null) {
            val marker = fenceMatch.groupValues[1]
            val rest = line.substring(fenceMatch.range.last + 1)
            if (!(marker[0] == '`' && rest.contains('`'))) {
                fence = marker
                (current?.third ?: leading).append(line).append('\n')
                continue
            }
        }
        if (fence != null) {
            (current?.third ?: leading).append(line).append('\n')
            val trimmed = line.trim()
            if (trimmed.length >= fence.length && trimmed.all { it == fence!![0] }) fence = null
            continue
        }
        val sub = SECTION_SUBHEADING.matchEntire(line)
        val classified = sub?.let { classifyMathStepSectionHeading(it.groupValues[1]) }
        if (classified != null) {
            current?.let { sections += it }
            current = Triple(classified.first, classified.second, StringBuilder())
            continue
        }
        (current?.third ?: leading).append(line).append('\n')
    }
    current?.let { sections += it }
    if (sections.isEmpty()) return emptyList()
    val out = ArrayList<MathStepSection>()
    val leadBody = leading.toString().trim()
    var mergedLead = false
    for (sec in sections) {
        var body = sec.third.toString().trim()
        if (body.isEmpty()) continue
        if (leadBody.isNotEmpty() && !mergedLead) {
            if (sec.first == MathStepSectionKind.EXPLAIN) {
                body = "$leadBody\n\n$body"
                mergedLead = true
            } else {
                out += MathStepSection(MathStepSectionKind.EXPLAIN, "説明", leadBody)
                mergedLead = true
            }
        }
        out += MathStepSection(sec.first, sec.second, body)
    }
    if (leadBody.isNotEmpty() && !mergedLead) {
        out += MathStepSection(MathStepSectionKind.EXPLAIN, "説明", leadBody)
    }
    return out
}

/** One step of an answer: the heading title and the Markdown body below it. */
data class MathStep(val index: Int, val number: Int, val title: String, val body: String)

private val STEP_HEADING = Regex(
    """^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*(\d+)\s*(.*)$""",
    RegexOption.IGNORE_CASE,
)
private val FENCE_LINE = Regex("""^\s{0,3}(`{3,}|~{3,})""")

/**
 * Splits an answer on `## ステップ N` / `## Step N` headings outside fenced code, as the server and
 * the Web part do. A preamble before the first heading is merged into step 1 so a model-written
 * title/intro is not lost; when there is no heading the list is empty and normal Markdown is kept.
 */
fun parseMathSteps(text: String): List<MathStep> {
    if (text.isBlank()) return emptyList()
    val lines = text.replace("\r\n", "\n").replace('\r', '\n').split('\n')
    val steps = ArrayList<MathStep>()
    var fence: String? = null
    var headingNumber = 0
    var title = ""
    val body = StringBuilder()
    val preamble = StringBuilder()

    fun flush() {
        if (headingNumber == 0) return
        val text = body.toString().trim('\n')
        // A model may write a title/intro before the first heading; keep it in step 1.
        val merged = if (steps.isEmpty() && preamble.isNotBlank()) {
            val prefix = preamble.toString().trim()
            if (text.isBlank()) prefix else "$prefix\n\n$text"
        } else text
        steps += MathStep(steps.size, headingNumber, title, merged)
        body.setLength(0)
    }

    for (line in lines) {
        val fenceMatch = FENCE_LINE.find(line)
        if (fence == null && fenceMatch != null) {
            fence = fenceMatch.groupValues[1].take(3)
            if (headingNumber != 0) body.append(line).append('\n') else preamble.append(line).append('\n')
            continue
        }
        if (fence != null) {
            if (headingNumber != 0) body.append(line).append('\n') else preamble.append(line).append('\n')
            if (fenceMatch != null && fenceMatch.groupValues[1].startsWith(fence)) fence = null
            continue
        }
        val heading = STEP_HEADING.matchEntire(line)
        if (heading != null) {
            flush()
            headingNumber = heading.groupValues[1].toIntOrNull()?.coerceIn(1, 999) ?: (steps.size + 1)
            title = heading.groupValues[2].trim()
        } else if (headingNumber != 0) {
            body.append(line).append('\n')
        } else {
            preamble.append(line).append('\n')
        }
    }
    flush()
    return steps
}

private val SLASH_FRAC_TEXT_CMD_RE = Regex("""^\\(?:text|mathrm|operatorname|mbox|textrm|textbf|textit|mathsf|mathtt)\b""")
private val SLASH_FRAC_DELIM_CMD_RE = Regex("""\\(?:left|right|middle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr)$""")
private val SLASH_FRAC_ATOM_END_RE = Regex("""(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+$""")
private val SLASH_FRAC_ATOM_START_RE = Regex("""^(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+""")

private data class SlashFracNumerator(val start: Int, val value: String)
private data class SlashFracDenominator(val value: String, val end: Int)

private fun isSlashFracPrevBlocked(ch: Char): Boolean =
    ch == '/' || ch in 'A'..'Z' || ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '}' || ch == ')'

private fun extractSlashFractionNumerator(out: StringBuilder): SlashFracNumerator? {
    var end = out.length
    while (end > 0 && out[end - 1] == ' ') end--
    if (end <= 0) return null
    val head = out.substring(0, end)
    if (SLASH_FRAC_DELIM_CMD_RE.containsMatchIn(head)) return null
    if (head.endsWith(")")) {
        var depth = 0
        var openIdx = -1
        for (k in end - 1 downTo 0) {
            if (head[k] == ')') depth++
            else if (head[k] == '(') {
                depth--
                if (depth == 0) {
                    openIdx = k
                    break
                }
            }
        }
        if (openIdx < 0) return null
        var groupStart = openIdx
        var innerEnd = end - 1
        val beforeOpen = head.substring(0, openIdx)
        if (beforeOpen.endsWith("\\left") && head.substring(openIdx, end - 1).endsWith("\\right")) {
            groupStart = openIdx - 5
            innerEnd = end - 7
        }
        if (groupStart > 0 && isSlashFracPrevBlocked(head[groupStart - 1])) return null
        val inner = head.substring(openIdx + 1, innerEnd).trim()
        if (inner.isEmpty()) return null
        return SlashFracNumerator(groupStart, inner)
    }
    val match = SLASH_FRAC_ATOM_END_RE.find(head) ?: return null
    val start = end - match.value.length
    if (start > 0 && (head[start - 1] == '/' || head[start - 1] == '\\')) return null
    if (start > 1 && head[start - 1] == ' ' && head.substring(0, start).trimEnd().endsWith("/")) return null
    return SlashFracNumerator(start, match.value)
}

private fun extractSlashFractionDenominator(expr: String, fromIndex: Int): SlashFracDenominator? {
    var i = fromIndex
    val n = expr.length
    while (i < n && expr[i] == ' ') i++
    if (i >= n) return null
    val value: String
    val nextIdx: Int
    if (expr.startsWith("\\left(", i) || expr[i] == '(') {
        val isLeft = expr.startsWith("\\left(", i)
        val openPos = if (isLeft) i + 5 else i
        var depth = 0
        var closePos = -1
        for (k in openPos until n) {
            if (expr[k] == '(') depth++
            else if (expr[k] == ')') {
                depth--
                if (depth == 0) {
                    closePos = k
                    break
                }
            }
        }
        if (closePos < 0) return null
        if (isLeft && !expr.substring(openPos, closePos).endsWith("\\right")) return null
        val innerEnd = if (isLeft) closePos - 6 else closePos
        value = expr.substring(openPos + 1, innerEnd).trim()
        if (value.isEmpty()) return null
        nextIdx = closePos + 1
    } else {
        val match = SLASH_FRAC_ATOM_START_RE.find(expr.substring(i)) ?: return null
        value = match.value
        nextIdx = i + value.length
    }
    var look = nextIdx
    while (look < n && expr[look] == ' ') look++
    if (look < n && expr[look] == '/') return null
    return SlashFracDenominator(value, nextIdx)
}

private fun convertSlashFractionsInLatex(expr: String): String {
    if (!expr.contains('/')) return expr
    val out = StringBuilder(expr.length + 16)
    var i = 0
    val n = expr.length
    while (i < n) {
        val textCmd = SLASH_FRAC_TEXT_CMD_RE.find(expr.substring(i))
        if (textCmd != null) {
            var j = i + textCmd.value.length
            while (j < n && expr[j] == ' ') j++
            if (j < n && expr[j] == '{') {
                var depth = 0
                var k = j
                while (k < n) {
                    if (expr[k] == '\\' && k + 1 < n) {
                        k += 2
                        continue
                    }
                    if (expr[k] == '{') depth++
                    else if (expr[k] == '}') {
                        depth--
                        if (depth == 0) {
                            k++
                            break
                        }
                    }
                    k++
                }
                out.append(expr, i, k)
                i = k
                continue
            }
        }
        if (expr[i] == '\\' && i + 1 < n) {
            out.append(expr, i, i + 2)
            i += 2
            continue
        }
        if (expr[i] == '/') {
            val num = extractSlashFractionNumerator(out)
            val den = if (num != null) extractSlashFractionDenominator(expr, i + 1) else null
            if (num != null && den != null) {
                out.setLength(num.start)
                out.append("\\frac{").append(num.value).append("}{").append(den.value).append('}')
                i = den.end
                continue
            }
        }
        out.append(expr[i])
        i++
    }
    return out.toString()
}

/**
 * Converts slash fractions inside LaTeX delimiters (e.g. `3/2`, `(0+2)/2`, `f(-1/3)`) to
 * vertical `\frac{...}{...}` while leaving fenced code, inline code and prose untouched.
 * Mirrors Web `normalizeMathStepSlashFractions`.
 */
fun normalizeMathStepSlashFractions(markdown: String): String {
    if (!markdown.contains('/')) return markdown
    val lines = markdown.replace("\r\n", "\n").replace('\r', '\n').split('\n')
    var fence: String? = null
    var inDisplayBlock: String? = null

    fun convertLine(line: String): String {
        val out = StringBuilder(line.length + 16)
        var i = 0
        val n = line.length
        while (i < n) {
            if (line[i] == '`') {
                var tickEnd = i
                while (tickEnd < n && line[tickEnd] == '`') tickEnd++
                val ticks = line.substring(i, tickEnd)
                val close = line.indexOf(ticks, tickEnd)
                if (close >= 0) {
                    out.append(line, i, close + ticks.length)
                    i = close + ticks.length
                    continue
                }
            }
            if (line[i] == '\\' && i + 1 < n && (line[i + 1] == '(' || line[i + 1] == '[')) {
                val closeToken = if (line[i + 1] == '(') "\\)" else "\\]"
                val close = line.indexOf(closeToken, i + 2)
                if (close >= 0) {
                    out.append(line, i, i + 2)
                    out.append(convertSlashFractionsInLatex(line.substring(i + 2, close)))
                    out.append(closeToken)
                    i = close + 2
                    continue
                }
            }
            if (line[i] == '$' && (i == 0 || line[i - 1] != '\\')) {
                val isDouble = i + 1 < n && line[i + 1] == '$'
                val delimLen = if (isDouble) 2 else 1
                var close = -1
                var k = i + delimLen
                while (k < n) {
                    if (line[k] == '\\') {
                        k += 2
                        continue
                    }
                    if (line[k] == '$') {
                        if (isDouble) {
                            if (k + 1 < n && line[k + 1] == '$') {
                                close = k
                                break
                            }
                        } else if (k + 1 >= n || line[k + 1] != '$') {
                            close = k
                            break
                        }
                    }
                    k++
                }
                if (close > i + delimLen) {
                    val inner = line.substring(i + delimLen, close)
                    if (inner.isNotBlank()) {
                        out.append(line, i, i + delimLen)
                        out.append(convertSlashFractionsInLatex(inner))
                        out.append(line, close, close + delimLen)
                        i = close + delimLen
                        continue
                    }
                }
            }
            out.append(line[i])
            i++
        }
        return out.toString()
    }

    return lines.joinToString("\n") { line ->
        val fenceMatch = FENCE_LINE.find(line)
        if (fence == null && fenceMatch != null) {
            val marker = fenceMatch.groupValues[1]
            val rest = line.substring(fenceMatch.range.last + 1)
            if (!(marker[0] == '`' && rest.contains('`'))) {
                fence = marker
                return@joinToString line
            }
        }
        if (fence != null) {
            val trimmed = line.trim()
            if (trimmed.length >= fence!!.length && trimmed.all { it == fence!![0] }) {
                fence = null
            }
            return@joinToString line
        }
        val trimmed = line.trim()
        if (inDisplayBlock == null) {
            if (trimmed == "$$" || trimmed == "\\[") {
                inDisplayBlock = if (trimmed == "$$") "$$" else "\\]"
                return@joinToString line
            }
            return@joinToString convertLine(line)
        }
        if (trimmed == inDisplayBlock) {
            inDisplayBlock = null
            return@joinToString line
        }
        convertSlashFractionsInLatex(line)
    }
}

private val MATHSVG_FENCE = Regex("""(?s)(`{3,}|~{3,})mathsvg[^\n]*\n.*?\n\1[ \t]*""")

/** Web `prepareMathStepsCopyText`: keep readable headings, replace mathsvg fences with ［図］. */
fun mathStepsCopyText(text: String): String {
    val source = text
    val withoutSvg = MATHSVG_FENCE.replace(source, "［図］")
    val steps = parseMathSteps(withoutSvg)
    if (steps.isEmpty()) return withoutSvg
    return steps.joinToString("\n\n") { step ->
        val title = step.title.takeIf { it.isNotBlank() }?.let { " $it" }.orEmpty()
        "## ステップ ${step.index + 1}$title\n\n${step.body.trim()}"
    }.trim()
}

/** Android `ThreadPdf`: all steps, preferring expanded/saved easier bodies, with ［図］ for mathsvg. */
fun mathStepsPdfText(text: String, state: MathStepsState?): String {
    val steps = parseMathSteps(text)
    if (steps.isEmpty()) return mathStepsCopyText(text)
    return buildMathStepViews(steps, state?.expanded.orEmpty()).joinToString("\n\n") { step ->
        val title = step.title.takeIf { it.isNotBlank() }?.let { " $it" }.orEmpty()
        val simplified = if (step.expanded) null else state?.simplified?.get(step.sourceIndex)
        val body = if (!simplified.isNullOrBlank()) simplified else step.body
        "## ステップ ${step.index + 1}$title\n\n${MATHSVG_FENCE.replace(body, "［図］").trim()}"
    }.trim()
}
