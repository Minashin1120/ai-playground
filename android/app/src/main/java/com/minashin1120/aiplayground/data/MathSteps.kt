package com.minashin1120.aiplayground.data

import org.json.JSONObject

/** Prompt sent when the reader taps 「わからない」 on selected text in a Math Steps answer bubble. */
const val MATH_STEPS_EXPLAIN_SELECTION_PROMPT = "この部分がわかりません。わかりやすく説明してください。"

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
            "detailed" -> "最重視で丁寧に説明する。王道手順の着眼点、使う値や条件の出どころ、なぜその変形をするかの目的・根拠、抽象概念の小さな具体例、1操作ごとの途中計算（移項・符号変化・因数分解の求め方など）を1つも省略せず、すべての行のあいだに言葉で理由を添える。ただし1ステップ1話題は守る。"
            "normal" -> "高校生くらいの標準的な言葉づかい。参考書の王道手順を使い、数や条件の出どころ・着眼点（なぜそうするか）・途中計算は省略せず、式変形のやり方を毎回明示する。"
            else -> "小学高学年でも追えるやさしさ。gcd・lcm などの英語流の記号は使わず日本語で書き、専門用語はその場で言い換え、抽象的な考え方では小さな具体的な数の例を添え、数や条件の出どころ・なぜそうするか・途中計算を1操作も省かず書く。"
        },
        "math_step_size" to when (stepSize) {
            "small" -> "小さめ（1ステップはごく短く2〜3文程度。代入・移項・因数分解・符号判定など1操作ごとに細かく分ける。途中式は省略しない）"
            "large" -> "大きめ（関連する短い計算はまとめてよいが、長くなりすぎないよう適度に分け、出どころ・理由・途中式は省略しない）"
            else -> "標準（1ステップは短く2〜4文＋数式数行を目安にする。1ステップ1操作を徹底し、長くなりそうなら遠慮なくステップを分ける。途中式は省略しない）"
        },
        "math_diagrams" to if (diagrams == "off") "図は使わない（mathsvg を出力しない。ただし増減表などの表は省略しない）" else "積極的に使う（図形・立体・グラフ・交点・最大最小・面積・数直線など図が役立つ問題では必ず使う。最大2個）",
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
data class MathStepPart(val title: String = "", val body: String = "", val depth: Int = 1)

data class MathStepsState(
    val current: Int = 0,
    val maxReached: Int = 0,
    val simplified: Map<Int, String> = emptyMap(),
    val expanded: Map<Int, List<MathStepPart>> = emptyMap(),
) {
    fun withCurrent(index: Int): MathStepsState =
        copy(current = index.coerceIn(0, MAX_STEP), maxReached = maxOf(maxReached, index.coerceIn(0, MAX_STEP)))

    fun withSimplified(index: Int, text: String): MathStepsState =
        copy(simplified = simplified + (index to text.take(MAX_SIMPLIFIED_CHARS)))

    fun toJson(): JSONObject = JSONObject()
        .put("current", current)
        .put("max_reached", maxReached)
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
                        parts += MathStepPart(item.optString("title").take(MAX_EXPANDED_TITLE), value, partDepth)
                        budget -= value.length
                    }
                    if (parts.isNotEmpty()) expanded[index] = parts
                }
            }
            return MathStepsState(current, maxReached, simplified, expanded)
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
)

/** Flattens original steps plus saved expanded replacements (same contract as Web). */
fun buildMathStepViews(
    original: List<MathStep>,
    expanded: Map<Int, List<MathStepPart>>,
): List<MathStepView> {
    val out = ArrayList<MathStepView>()
    for (step in original) {
        val parts = expanded[step.index]
        if (!parts.isNullOrEmpty()) {
            parts.forEachIndexed { partIndex, part ->
                out += MathStepView(
                    index = out.size,
                    sourceIndex = step.index,
                    partIndex = partIndex,
                    expanded = true,
                    title = part.title.ifBlank { step.title },
                    body = part.body,
                    partCount = parts.size,
                    depth = part.depth.coerceIn(1, MathStepsState.MAX_SIMPLIFY_DEPTH),
                )
            }
        } else {
            out += MathStepView(
                index = out.size,
                sourceIndex = step.index,
                partIndex = null,
                expanded = false,
                title = step.title,
                body = step.body,
                partCount = 0,
                depth = 0,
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
    return "やさしい説明$lv$pos"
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
private val SECTION_CALC_RE = Regex("""^(?:ノートに書く式|ノートに書く(?:こと|手順|計算)?|計算|途中式|式変形|式|書き直す式|解答)(?:$|[\s（(：:・／/])""")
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
