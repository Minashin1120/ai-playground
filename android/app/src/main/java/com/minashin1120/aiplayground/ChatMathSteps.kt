package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.MathStepPart
import com.minashin1120.aiplayground.data.MathStepsState
import com.minashin1120.aiplayground.data.activeBranchPath
import com.minashin1120.aiplayground.data.backend.ChatBackend
import com.minashin1120.aiplayground.data.buildMathStepViews
import com.minashin1120.aiplayground.data.latestLeafId
import com.minashin1120.aiplayground.data.local.LocalChatStore
import com.minashin1120.aiplayground.data.numericId
import com.minashin1120.aiplayground.data.parseMathSteps
import com.minashin1120.aiplayground.data.parseMessage
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject

/**
 * Per-message progress of 「数学ステップ解説」:
 * `POST /api/math_steps/progress` and `POST /api/math_steps/simplify`.
 *
 * The step view changes immediately; failures only log (no notification) because the answer is
 * still readable locally and the next device load picks the server state up again.
 */
internal class ChatMathSteps(
    private val mutable: MutableStateFlow<ChatState>,
    private val scope: CoroutineScope,
    private val backend: () -> ChatBackend,
    private val token: () -> String,
    private val resolveMessageId: (Int) -> Int = { it },
) {
    private val progressJobs = HashMap<Int, Job>()
    private val progressSeq = HashMap<Int, Long>()
    private var simplifyJob: Job? = null

    /** The latest request (BAN・ログアウトで止める対象). */
    val activeJob: Job? get() = progressJobs.values.lastOrNull { it.isActive } ?: simplifyJob

    fun saveProgress(message: ChatMessage, current: Int, maxReached: Int) {
        val id = message.id.toIntOrNull() ?: return
        val step = current.coerceIn(0, MathStepsState.MAX_STEP)
        val max = maxReached.coerceAtLeast(step).coerceIn(0, MathStepsState.MAX_STEP)
        // Optimistic: keep the new position in ChatState immediately so recomposition, scrolling,
        // or concurrent simplify/thread updates never snap the reader back to an older step.
        updateState(id) { state ->
            (state ?: MathStepsState()).copy(current = step, maxReached = maxOf(state?.maxReached ?: 0, max))
        }
        val seq = (progressSeq[id] ?: 0L) + 1L
        progressSeq[id] = seq
        progressJobs[id]?.cancel()
        progressJobs[id] = scope.launch {
            try {
                delay(400L)
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                if (LocalChatStore.isPendingId(targetId)) {
                    Diagnostics.log("math_steps.progress_skipped_pending", "index" to step)
                    return@launch
                }
                val reply = backend().post(
                    "/api/math_steps/progress",
                    JSONObject().put("message_id", targetId).put("current", step).put("max_reached", max),
                    token(),
                )
                if (progressSeq[id] == seq) {
                    MathStepsState.parse(reply.opt("math_steps_state"))?.let { saved ->
                        updateState(id, targetId) { latest ->
                            if (progressSeq[id] != seq) (latest ?: saved)
                            else saved.copy(
                                current = step,
                                maxReached = maxOf(saved.maxReached, latest?.maxReached ?: max, max),
                            )
                        }
                    }
                }
                Diagnostics.log("math_steps.progress_done", "index" to step, "count" to max)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Diagnostics.log("math_steps.progress_error", "index" to step)
            }
        }
    }

    /** Drop a saved simplified body or expanded step so another device shows the original. */
    fun clearVariants(message: ChatMessage, sourceIndex: Int, currentIndex: Int) {
        val id = message.id.toIntOrNull() ?: return
        val index = sourceIndex.coerceIn(0, MathStepsState.MAX_STEP)
        val current = currentIndex.coerceIn(0, MathStepsState.MAX_STEP)
        updateState(id) { state ->
            val base = state ?: MathStepsState()
            base.copy(
                current = current,
                maxReached = maxOf(base.maxReached, current),
                simplified = base.simplified - index,
                expanded = base.expanded - index,
            )
        }
        val seq = (progressSeq[id] ?: 0L) + 1L
        progressSeq[id] = seq
        progressJobs[id]?.cancel()
        progressJobs[id] = scope.launch {
            try {
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                if (LocalChatStore.isPendingId(targetId)) {
                    Diagnostics.log("math_steps.progress_skipped_pending", "index" to current)
                    return@launch
                }
                backend().post(
                    "/api/math_steps/progress",
                    JSONObject()
                        .put("message_id", targetId)
                        .put("current", current)
                        .put("max_reached", maxOf(current, message.mathStepsState?.maxReached ?: current))
                        .put("remove_simplified", org.json.JSONArray().put(index))
                        .put("remove_expanded", org.json.JSONArray().put(index)),
                    token(),
                )
                Diagnostics.log("math_steps.progress_done", "index" to current, "count" to 1)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Diagnostics.log("math_steps.progress_error", "index" to current)
            }
        }
    }

    /** Deletes a simplified math-steps branch subtree and switches display back to its source branch. */
    fun restoreSimplifiedBranch(
        message: ChatMessage,
        onDone: (Boolean, String?) -> Unit,
    ) {
        val id = message.id.toIntOrNull()
        if (id == null) { onDone(false, "元の説明に戻せませんでした"); return }
        val sourceId = message.mathStepsState?.simplifySourceId
        val parentId = message.parentId
        scope.launch {
            try {
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                if (LocalChatStore.isPendingId(targetId)) {
                    onDone(false, "回答をサーバーへ同期した後に元の説明に戻せます")
                    return@launch
                }
                val reply = backend().delete("/api/messages/$targetId?scope=branch", token())
                val deletedIds = HashSet<Int>().apply {
                    add(id)
                    add(targetId)
                    val arr = reply.optJSONArray("deleted_ids")
                    if (arr != null) {
                        for (i in 0 until arr.length()) {
                            val v = arr.optInt(i, -1)
                            if (v > 0) add(v)
                        }
                    }
                }
                mutable.update { current ->
                    var grew = true
                    while (grew) {
                        grew = false
                        for (m in current.allMessages) {
                            val mid = numericId(m) ?: continue
                            if (m.parentId in deletedIds && mid !in deletedIds) {
                                deletedIds.add(mid)
                                grew = true
                            }
                        }
                    }
                    val remaining = current.allMessages.filter { m -> numericId(m) !in deletedIds }
                    val restoreTarget = sourceId?.takeIf { sid -> remaining.any { numericId(it) == sid } }
                        ?: remaining.filter { it.parentId == parentId }.maxByOrNull { numericId(it) ?: 0 }?.let(::numericId)
                        ?: parentId?.takeIf { pid -> remaining.any { numericId(it) == pid } }
                    val nextLeaf = restoreTarget?.let { latestLeafId(remaining, it) }
                        ?: remaining.maxByOrNull { numericId(it) ?: 0 }?.let(::numericId)
                    current.copy(
                        allMessages = remaining,
                        leafId = nextLeaf,
                        messages = activeBranchPath(remaining, nextLeaf),
                    )
                }
                Diagnostics.log("branch.done", "index" to 0)
                onDone(true, null)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Diagnostics.log("branch.error", "index" to 0)
                onDone(false, "元の説明に戻せませんでした")
            }
        }
    }

    /** Splits the current step (or adds "why" reasons when [mode] is `"why"`) with streaming. */
    fun simplify(
        message: ChatMessage,
        stepIndex: Int,
        partIndex: Int?,
        mode: String = "simplify",
        done: (List<MathStepPart>?, String?) -> Unit,
    ) {
        val isWhy = mode == "why"
        val resolvedMode = if (isWhy) "why" else "simplify"
        val id = message.id.toIntOrNull()
        if (id == null) {
            done(null, if (isWhy) "回答が保存された後に「なぜか」を使えます" else "回答が保存された後に「もっとやさしく」を使えます")
            return
        }
        val index = stepIndex.coerceIn(0, MathStepsState.MAX_STEP)
        val preservedConvKey = message.conversationKey ?: message.id
        setSimplifying(id, allSteps = false)
        setSimplifyStream(
            id,
            MathStepsSimplifyStreamState(
                allSteps = false,
                mode = resolvedMode,
                targetSourceIndex = index,
                targetPartIndex = partIndex,
            ),
        )
        simplifyJob = scope.launch {
            var resolvedId: Int? = null
            var branchId: Int? = null
            var result: Pair<List<MathStepPart>?, String?>? = null
            var finishedCleanly = false
            try {
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                resolvedId = targetId
                if (targetId != id) {
                    setSimplifying(targetId, allSteps = false)
                    setSimplifyStream(
                        targetId,
                        MathStepsSimplifyStreamState(
                            allSteps = false,
                            mode = resolvedMode,
                            targetSourceIndex = index,
                            targetPartIndex = partIndex,
                        ),
                    )
                }
                if (LocalChatStore.isPendingId(targetId)) {
                    Diagnostics.log("math_steps.simplify_error", "index" to index, "mode" to resolvedMode, "reason" to "pending_sync")
                    result = null to (if (isWhy) "回答をサーバーへ同期した後に「なぜか」を使えます" else "回答をサーバーへ同期した後に「もっとやさしく」を使えます")
                } else {
                    Diagnostics.log("math_steps.simplify_start", "index" to index, "part" to (partIndex ?: -1), "mode" to resolvedMode)
                    val payload = JSONObject()
                        .put("message_id", targetId)
                        .put("step_index", index)
                        .put("stream", true)
                    if (isWhy) payload.put("mode", "why")
                    message.jobId?.takeIf { it.isNotBlank() }?.let { payload.put("job_id", it) }
                    if (partIndex != null) payload.put("part_index", partIndex)
                    val acc = StringBuilder()
                    var lastEmitMs = 0L
                    var reply: JSONObject? = null
                    try {
                        backend().stream("/api/math_steps/simplify", payload, token()) { event ->
                            when (event.optString("type")) {
                                "delta" -> {
                                    val chunk = event.optString("content")
                                    if (chunk.isNotEmpty()) {
                                        acc.append(chunk)
                                        val now = android.os.SystemClock.uptimeMillis()
                                        if (now - lastEmitMs >= 55L) {
                                            lastEmitMs = now
                                            val snapshot = acc.toString()
                                            updateSimplifyStream(id, targetId) { it.copy(rawText = snapshot) }
                                        }
                                    }
                                }
                                "done" -> reply = event
                                "error" -> {
                                    val status = event.optInt("status", 502)
                                    throw ApiException(status, event)
                                }
                            }
                        }
                    } catch (e: IOException) {
                        // Fallback for older servers that still respond with plain application/json.
                        if (acc.isEmpty() && reply == null) {
                            payload.remove("stream")
                            reply = backend().post("/api/math_steps/simplify", payload, token())
                        } else {
                            throw e
                        }
                    }
                    if (acc.isNotEmpty()) {
                        val snapshot = acc.toString()
                        updateSimplifyStream(id, targetId) { it.copy(rawText = snapshot) }
                    }
                    val finalReply = reply
                    if (finalReply == null) {
                        result = null to (if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした")
                    } else {
                        val fallbackDepth = finalReply.optInt("depth", if (partIndex != null) 2 else 1)
                            .coerceIn(1, MathStepsState.MAX_SIMPLIFY_DEPTH)
                        val rows = finalReply.optJSONArray("steps")
                        val parts = ArrayList<MathStepPart>()
                        if (rows != null) {
                            for (i in 0 until minOf(rows.length(), MathStepsState.MAX_EXPANDED_PER_STEP)) {
                                val row = rows.optJSONObject(i) ?: continue
                                val body = row.optString("body")
                                if (body.isBlank() || body == "null") continue
                                val partDepth = row.optInt("depth", fallbackDepth)
                                    .coerceIn(1, MathStepsState.MAX_SIMPLIFY_DEPTH)
                                val partMode = if (row.optString("mode") == "why" || isWhy) "why" else ""
                                parts += MathStepPart(row.optString("title"), body, partDepth, partMode)
                            }
                        }
                        if (parts.isEmpty()) {
                            result = null to (if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした")
                        } else {
                            val saved = MathStepsState.parse(finalReply.opt("math_steps_state"))
                            val resolvedFinalBody = parts.getOrNull(partIndex ?: 0)?.body ?: parts.first().body
                            val branchJson = finalReply.optJSONObject("message")
                            val parsedBranch = branchJson?.let { parseMessage(it) }
                            val newBranchId = parsedBranch?.let(::numericId)
                            if (parsedBranch != null && newBranchId != null) {
                                branchId = newBranchId
                                val branchWithKey = parsedBranch.copy(
                                    conversationKey = preservedConvKey,
                                    mathStepsState = (parsedBranch.mathStepsState ?: saved ?: MathStepsState()).copy(
                                        simplified = (parsedBranch.mathStepsState ?: saved)?.simplified.orEmpty() - index,
                                        expanded = (parsedBranch.mathStepsState ?: saved)?.expanded.orEmpty() + (index to parts.toList()),
                                    ),
                                )
                                promoteSimplifyBranch(id, targetId, newBranchId, branchWithKey, resolvedFinalBody)
                            } else {
                                updateStateAndFinishStream(id, targetId, resolvedFinalBody) { current ->
                                    val base = current ?: MathStepsState()
                                    val server = saved ?: base
                                    server.copy(
                                        current = base.current,
                                        maxReached = maxOf(base.maxReached, server.maxReached),
                                        simplified = server.simplified - index,
                                        expanded = server.expanded + (index to parts.toList()),
                                    )
                                }
                            }
                            Diagnostics.log("math_steps.simplify_done", "index" to index, "parts" to parts.size, "mode" to resolvedMode)
                            result = parts to null
                            finishedCleanly = true
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                val apiStatus = (e as? ApiException)?.status ?: -1
                val apiCode = (e as? ApiException)?.payload?.optString("error").orEmpty()
                Diagnostics.log("math_steps.simplify_error", "index" to index, "mode" to resolvedMode, "status" to apiStatus, "error" to apiCode)
                result = null to simplifyErrorMessage(e, resolvedMode)
            } finally {
                clearSimplifying(id, resolvedId, branchId)
                if (!finishedCleanly) {
                    clearSimplifyStream(id, resolvedId, branchId)
                }
            }
            result?.let { (parts, error) -> done(parts, error) }
            if (finishedCleanly) {
                delay(520L)
                clearSimplifyStream(id, resolvedId, branchId)
            }
        }
    }

    /** Splits every step (or adds "why" reasons when [mode] is `"why"`) with streaming. */
    fun simplifyAll(
        message: ChatMessage,
        focusStepIndex: Int? = null,
        mode: String = "simplify",
        done: (Map<Int, List<MathStepPart>>?, String?) -> Unit,
    ) {
        val isWhy = mode == "why"
        val resolvedMode = if (isWhy) "why" else "simplify"
        val id = message.id.toIntOrNull()
        if (id == null) {
            done(null, if (isWhy) "回答が保存された後に「なぜか」を使えます" else "回答が保存された後に「もっとやさしく」を使えます")
            return
        }
        val focusIdx = (focusStepIndex ?: 0).coerceIn(0, MathStepsState.MAX_STEP)
        val preservedConvKey = message.conversationKey ?: message.id
        setSimplifying(id, allSteps = true)
        setSimplifyStream(
            id,
            MathStepsSimplifyStreamState(
                allSteps = true,
                mode = resolvedMode,
                targetSourceIndex = focusIdx,
                targetPartIndex = null,
                focusMatchesCurrent = true,
            ),
        )
        simplifyJob = scope.launch {
            var resolvedId: Int? = null
            var branchId: Int? = null
            var result: Pair<Map<Int, List<MathStepPart>>?, String?>? = null
            var finishedCleanly = false
            try {
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                resolvedId = targetId
                if (targetId != id) {
                    setSimplifying(targetId, allSteps = true)
                    setSimplifyStream(
                        targetId,
                        MathStepsSimplifyStreamState(
                            allSteps = true,
                            mode = resolvedMode,
                            targetSourceIndex = focusIdx,
                            targetPartIndex = null,
                            focusMatchesCurrent = true,
                        ),
                    )
                }
                if (LocalChatStore.isPendingId(targetId)) {
                    Diagnostics.log("math_steps.simplify_error", "index" to -1, "mode" to resolvedMode, "reason" to "pending_sync")
                    result = null to (if (isWhy) "回答をサーバーへ同期した後に「なぜか」を使えます" else "回答をサーバーへ同期した後に「もっとやさしく」を使えます")
                } else {
                    Diagnostics.log("math_steps.simplify_start", "index" to -1, "part" to -1, "mode" to resolvedMode)
                    val payload = JSONObject()
                        .put("message_id", targetId)
                        .put("all_steps", true)
                        .put("stream", true)
                        .put("focus_step_index", focusIdx)
                    if (isWhy) payload.put("mode", "why")
                    message.jobId?.takeIf { it.isNotBlank() }?.let { payload.put("job_id", it) }
                    val acc = StringBuilder()
                    var focusMatches = true
                    var lastEmitMs = 0L
                    var reply: JSONObject? = null
                    try {
                        backend().stream("/api/math_steps/simplify", payload, token()) { event ->
                            when (event.optString("type")) {
                                "start" -> {
                                    val total = event.optInt("total_steps", 0)
                                    val resolvedFocus = event.optInt("focus_step_index", focusIdx)
                                    focusMatches = (resolvedFocus == focusIdx)
                                    updateSimplifyStream(id, targetId) {
                                        it.copy(totalSteps = total, focusMatchesCurrent = focusMatches)
                                    }
                                }
                                "delta" -> {
                                    val chunk = event.optString("content")
                                    if (chunk.isNotEmpty() && focusMatches) {
                                        acc.append(chunk)
                                        val now = android.os.SystemClock.uptimeMillis()
                                        if (now - lastEmitMs >= 55L) {
                                            lastEmitMs = now
                                            val snapshot = acc.toString()
                                            updateSimplifyStream(id, targetId) { it.copy(rawText = snapshot) }
                                        }
                                    }
                                }
                                "step_done" -> {
                                    val comp = event.optInt("completed", 0)
                                    val tot = event.optInt("total", 0)
                                    updateSimplifyStream(id, targetId) {
                                        it.copy(completedSteps = comp, totalSteps = if (tot > 0) tot else it.totalSteps)
                                    }
                                }
                                "done" -> reply = event
                                "error" -> {
                                    val status = event.optInt("status", 502)
                                    throw ApiException(status, event)
                                }
                            }
                        }
                    } catch (e: IOException) {
                        if (acc.isEmpty() && reply == null) {
                            payload.remove("stream")
                            payload.remove("focus_step_index")
                            reply = backend().post("/api/math_steps/simplify", payload, token())
                        } else {
                            throw e
                        }
                    }
                    if (acc.isNotEmpty() && focusMatches) {
                        val snapshot = acc.toString()
                        updateSimplifyStream(id, targetId) { it.copy(rawText = snapshot) }
                    }
                    val finalReply = reply
                    val saved = finalReply?.let { MathStepsState.parse(it.opt("math_steps_state")) }
                    if (saved == null || saved.expanded.isEmpty()) {
                        result = null to (if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした")
                    } else {
                        val origSteps = parseMathSteps(message.content)
                        val rebuilt = buildMathStepViews(origSteps, saved.expanded)
                        val resolvedFinalBody = rebuilt.firstOrNull { it.sourceIndex == focusIdx }?.body.orEmpty()
                        val alreadyExpanded = finalReply.optBoolean("already_expanded", false)
                        val branchJson = if (alreadyExpanded) null else finalReply.optJSONObject("message")
                        val parsedBranch = branchJson?.let { parseMessage(it) }
                        val newBranchId = parsedBranch?.let(::numericId)
                        if (parsedBranch != null && newBranchId != null) {
                            branchId = newBranchId
                            val branchWithKey = parsedBranch.copy(
                                conversationKey = preservedConvKey,
                                mathStepsState = (parsedBranch.mathStepsState ?: saved).copy(simplified = emptyMap()),
                            )
                            promoteSimplifyBranch(id, targetId, newBranchId, branchWithKey, resolvedFinalBody)
                        } else {
                            updateStateAndFinishStream(id, targetId, resolvedFinalBody) { current ->
                                val base = current ?: MathStepsState()
                                saved.copy(
                                    current = base.current,
                                    maxReached = maxOf(base.maxReached, saved.maxReached),
                                    simplified = emptyMap(),
                                )
                            }
                        }
                        Diagnostics.log("math_steps.simplify_done", "index" to -1, "parts" to saved.expanded.size, "mode" to resolvedMode)
                        result = saved.expanded to null
                        finishedCleanly = true
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                val apiStatus = (e as? ApiException)?.status ?: -1
                val apiCode = (e as? ApiException)?.payload?.optString("error").orEmpty()
                Diagnostics.log("math_steps.simplify_error", "index" to -1, "mode" to resolvedMode, "status" to apiStatus, "error" to apiCode)
                result = null to simplifyErrorMessage(e, resolvedMode)
            } finally {
                clearSimplifying(id, resolvedId, branchId)
                if (!finishedCleanly) {
                    clearSimplifyStream(id, resolvedId, branchId)
                }
            }
            result?.let { (expanded, error) -> done(expanded, error) }
            if (finishedCleanly) {
                delay(520L)
                clearSimplifyStream(id, resolvedId, branchId)
            }
        }
    }

    /** Repairs a single mathsvg diagram inside a step without rewriting surrounding text. */
    fun repairDiagram(
        message: ChatMessage,
        stepIndex: Int,
        partIndex: Int?,
        diagramIndex: Int,
        done: (Boolean, String?) -> Unit,
    ) {
        val id = message.id.toIntOrNull()
        if (id == null) { done(false, "回答が保存された後に図を修正できます"); return }
        val index = stepIndex.coerceIn(0, MathStepsState.MAX_STEP)
        val diagIdx = diagramIndex.coerceAtLeast(0)
        simplifyJob = scope.launch {
            try {
                val targetId = withContext(Dispatchers.IO) { resolveMessageId(id) }
                if (LocalChatStore.isPendingId(targetId)) {
                    Diagnostics.log("math_steps.repair_diagram_error", "index" to index, "diagram" to diagIdx, "reason" to "pending_sync")
                    done(false, "回答をサーバーへ同期した後に図を修正できます")
                    return@launch
                }
                Diagnostics.log("math_steps.repair_diagram_start", "index" to index, "diagram" to diagIdx)
                val payload = JSONObject()
                    .put("message_id", targetId)
                    .put("step_index", index)
                    .put("diagram_index", diagIdx)
                if (partIndex != null) payload.put("part_index", partIndex)
                val reply = backend().post("/api/math_steps/repair_diagram", payload, token())
                val updatedBody = reply.optString("updated_body")
                val targetKind = reply.optString("target", "content")
                if (reply.optString("status") != "ok" || updatedBody.isBlank()) {
                    done(false, "図を修正できませんでした")
                    return@launch
                }
                val saved = MathStepsState.parse(reply.opt("math_steps_state"))
                if (targetKind == "expanded" || targetKind == "simplified") {
                    if (saved != null) {
                        updateState(id, targetId) { current ->
                            val base = current ?: MathStepsState()
                            saved.copy(current = base.current, maxReached = maxOf(base.maxReached, saved.maxReached))
                        }
                    }
                } else {
                    val steps = com.minashin1120.aiplayground.data.parseMathSteps(message.content)
                    if (index in steps.indices) {
                        val rebuilt = steps.joinToString("\n\n") { step ->
                            val heading = "## ステップ ${step.number}${if (step.title.isNotBlank()) " ${step.title}" else ""}"
                            val body = if (step.index == index) updatedBody else step.body
                            "$heading\n$body"
                        }
                        mutable.update { current ->
                            current.copy(
                                messages = current.messages.map { m ->
                                    val mid = m.id.toIntOrNull()
                                    if (mid == id || mid == targetId) m.copy(content = rebuilt) else m
                                },
                                allMessages = current.allMessages.map { m ->
                                    val mid = m.id.toIntOrNull()
                                    if (mid == id || mid == targetId) m.copy(content = rebuilt) else m
                                },
                            )
                        }
                    }
                }
                Diagnostics.log("math_steps.repair_diagram_done", "index" to index, "diagram" to diagIdx)
                done(true, null)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Diagnostics.log("math_steps.repair_diagram_error", "index" to index, "diagram" to diagIdx)
                done(false, "図を修正できませんでした")
            }
        }
    }

    private fun simplifyErrorMessage(error: Exception, mode: String = "simplify"): String {
        val isWhy = mode == "why"
        if (error is ApiException) {
            val code = error.payload.optString("error")
            return when {
                code == "too_many_steps" -> "これ以上ステップを増やせません"
                code == "simplified_limit_reached" -> if (isWhy) "理由の追加の文字数上限に達しました" else "やさしい説明の文字数上限に達しました"
                code == "message_has_no_content" -> if (isWhy) "回答が保存された後に「なぜか」を使えます" else "回答が保存された後に「もっとやさしく」を使えます"
                code == "message_not_found" -> "対象の回答が見つかりませんでした。再読み込みしてから試してください"
                code == "empty_result" -> if (isWhy) "元の説明と同じ内容になったため、理由を追加できませんでした" else "元の説明と同じ内容になったため、やさしい説明を作れませんでした"
                error.status == 409 -> "これ以上ステップを増やせません"
                else -> if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした"
            }
        }
        return if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした"
    }

    private fun setSimplifying(messageId: Int, allSteps: Boolean) {
        mutable.update { current ->
            if (current.mathStepsSimplifying[messageId] == allSteps) current
            else current.copy(mathStepsSimplifying = current.mathStepsSimplifying + (messageId to allSteps))
        }
    }

    private fun clearSimplifying(vararg messageIds: Int?) {
        val ids = messageIds.filterNotNull()
        if (ids.isEmpty()) return
        mutable.update { current ->
            if (ids.none { it in current.mathStepsSimplifying }) current
            else current.copy(mathStepsSimplifying = current.mathStepsSimplifying - ids.toSet())
        }
    }

    private fun setSimplifyStream(messageId: Int, streamState: MathStepsSimplifyStreamState) {
        mutable.update { current ->
            current.copy(mathStepsSimplifyStream = current.mathStepsSimplifyStream + (messageId to streamState))
        }
    }

    private fun updateSimplifyStream(
        vararg messageIds: Int?,
        transform: (MathStepsSimplifyStreamState) -> MathStepsSimplifyStreamState,
    ) {
        val ids = messageIds.filterNotNull()
        if (ids.isEmpty()) return
        mutable.update { current ->
            var nextMap = current.mathStepsSimplifyStream
            var changed = false
            for (mid in ids) {
                val existing = nextMap[mid] ?: continue
                val updated = transform(existing)
                if (updated != existing) {
                    nextMap = nextMap + (mid to updated)
                    changed = true
                }
            }
            if (changed) current.copy(mathStepsSimplifyStream = nextMap) else current
        }
    }

    private fun clearSimplifyStream(vararg messageIds: Int?) {
        val ids = messageIds.filterNotNull()
        if (ids.isEmpty()) return
        mutable.update { current ->
            if (ids.none { it in current.mathStepsSimplifyStream }) current
            else current.copy(mathStepsSimplifyStream = current.mathStepsSimplifyStream - ids.toSet())
        }
    }

    private fun promoteSimplifyBranch(
        sourceId: Int,
        resolvedId: Int,
        branchId: Int,
        branchMessage: ChatMessage,
        resolvedFinalBody: String,
    ) {
        mutable.update { current ->
            val existingIdx = current.allMessages.indexOfFirst { numericId(it) == branchId }
            val nextAll = if (existingIdx >= 0) {
                current.allMessages.toMutableList().apply { set(existingIdx, branchMessage) }
            } else {
                current.allMessages + branchMessage
            }
            val existingStream = current.mathStepsSimplifyStream[resolvedId]
                ?: current.mathStepsSimplifyStream[sourceId]
            val nextStreams = (current.mathStepsSimplifyStream - setOf(sourceId, resolvedId)).let { cleaned ->
                if (existingStream != null) {
                    cleaned + (branchId to existingStream.copy(finishing = true, finalBody = resolvedFinalBody))
                } else cleaned
            }
            current.copy(
                allMessages = nextAll,
                leafId = branchId,
                messages = activeBranchPath(nextAll, branchId),
                mathStepsSimplifying = current.mathStepsSimplifying - setOf(sourceId, resolvedId, branchId),
                mathStepsSimplifyStream = nextStreams,
            )
        }
    }

    private fun updateStateAndFinishStream(
        messageId: Int,
        resolvedId: Int,
        resolvedFinalBody: String,
        transform: (MathStepsState?) -> MathStepsState,
    ) {
        mutable.update { current ->
            var nextStreams = current.mathStepsSimplifyStream
            for (mid in listOf(messageId, resolvedId)) {
                val existing = nextStreams[mid] ?: continue
                nextStreams = nextStreams + (mid to existing.copy(finishing = true, finalBody = resolvedFinalBody))
            }
            current.copy(
                messages = current.messages.map { message ->
                    val mid = message.id.toIntOrNull()
                    if (mid == messageId || mid == resolvedId) message.copy(mathStepsState = transform(message.mathStepsState)) else message
                },
                allMessages = current.allMessages.map { message ->
                    val mid = message.id.toIntOrNull()
                    if (mid == messageId || mid == resolvedId) message.copy(mathStepsState = transform(message.mathStepsState)) else message
                },
                mathStepsSimplifying = current.mathStepsSimplifying - setOf(messageId, resolvedId),
                mathStepsSimplifyStream = nextStreams,
            )
        }
    }

    private fun updateState(messageId: Int, resolvedId: Int = messageId, transform: (MathStepsState?) -> MathStepsState) {
        mutable.update { current ->
            current.copy(
                messages = current.messages.map { message ->
                    val mid = message.id.toIntOrNull()
                    if (mid == messageId || mid == resolvedId) message.copy(mathStepsState = transform(message.mathStepsState)) else message
                },
                allMessages = current.allMessages.map { message ->
                    val mid = message.id.toIntOrNull()
                    if (mid == messageId || mid == resolvedId) message.copy(mathStepsState = transform(message.mathStepsState)) else message
                },
            )
        }
    }
}
