package com.minashin1120.aiplayground.data

import java.util.Calendar
import java.util.TimeZone
import org.json.JSONObject

data class CostBreakdownPart(val low: Double = 0.0, val high: Double = 0.0) {
    val priced: Boolean get() = low > 0.0 || high > 0.0
    operator fun plus(other: CostBreakdownPart) = CostBreakdownPart(low + other.low, high + other.high)
    operator fun minus(other: CostBreakdownPart) = CostBreakdownPart((low - other.low).coerceAtLeast(0.0), (high - other.high).coerceAtLeast(0.0))
}

data class CostBreakdown(
    val input: CostBreakdownPart = CostBreakdownPart(),
    val output: CostBreakdownPart = CostBreakdownPart(),
    val cacheRead: CostBreakdownPart = CostBreakdownPart(),
    val cacheWrite: CostBreakdownPart = CostBreakdownPart(),
    val cacheStorage: CostBreakdownPart = CostBreakdownPart(),
    val tools: CostBreakdownPart = CostBreakdownPart(),
    val other: CostBreakdownPart = CostBreakdownPart()
) {
    fun rows(): List<Pair<String, CostBreakdownPart>> = listOf(
        "入力" to input,
        "出力" to output,
        "キャッシュ読込" to cacheRead,
        "キャッシュ書込" to cacheWrite,
        "キャッシュ保存" to cacheStorage,
        "ツール・検索" to tools,
        "その他" to other
    ).filter { it.second.priced }

    operator fun plus(o: CostBreakdown) = CostBreakdown(
        input + o.input, output + o.output, cacheRead + o.cacheRead,
        cacheWrite + o.cacheWrite, cacheStorage + o.cacheStorage, tools + o.tools, other + o.other
    )

    operator fun minus(o: CostBreakdown) = CostBreakdown(
        input - o.input, output - o.output, cacheRead - o.cacheRead,
        cacheWrite - o.cacheWrite, cacheStorage - o.cacheStorage, tools - o.tools, other - o.other
    )
}

data class CostCacheSaving(
    val low: Double = 0.0,
    val high: Double = 0.0,
    val withoutCacheLow: Double = 0.0,
    val withoutCacheHigh: Double = 0.0,
    val active: Boolean = false,
    val calls: Int = 0
) {
    operator fun plus(o: CostCacheSaving): CostCacheSaving {
        val addedCalls = if (o.active) maxOf(1, o.calls) else 0
        val totalCalls = calls + addedCalls
        return CostCacheSaving(
            low = low + o.low,
            high = high + o.high,
            withoutCacheLow = withoutCacheLow + o.withoutCacheLow.coerceAtLeast(0.0),
            withoutCacheHigh = withoutCacheHigh + o.withoutCacheHigh.coerceAtLeast(0.0),
            active = active || o.active,
            calls = totalCalls
        )
    }

    operator fun minus(o: CostCacheSaving): CostCacheSaving {
        val diffCalls = (calls - o.calls).coerceAtLeast(0)
        return CostCacheSaving(
            low = low - o.low,
            high = high - o.high,
            withoutCacheLow = (withoutCacheLow - o.withoutCacheLow).coerceAtLeast(0.0),
            withoutCacheHigh = (withoutCacheHigh - o.withoutCacheHigh).coerceAtLeast(0.0),
            active = diffCalls > 0,
            calls = diffCalls
        )
    }
}

/** Replaces cached input portions and adds tool fees independently of Batch token discounts. */
internal object ModelCostPricing {
    private val ISO_UTC_REGEX = Regex("^(\\d{4})-(\\d{2})-(\\d{2})T(\\d{2}):(\\d{2})")

    private fun isDefinitelyDeepSeekOffPeak(call: JSONObject, rate: JSONObject): Boolean {
        val windows = rate.optJSONArray("peak_utc_windows") ?: return false
        if (windows.length() == 0) return false
        val raw = call.optString("created_at").trim()
        val m = ISO_UTC_REGEX.find(raw) ?: return false
        val cal = Calendar.getInstance(TimeZone.getTimeZone("UTC"))
        cal.set(Calendar.YEAR, m.groupValues[1].toInt())
        cal.set(Calendar.MONTH, m.groupValues[2].toInt() - 1)
        cal.set(Calendar.DAY_OF_MONTH, m.groupValues[3].toInt())
        cal.set(Calendar.HOUR_OF_DAY, m.groupValues[4].toInt())
        cal.set(Calendar.MINUTE, m.groupValues[5].toInt())
        val dow = cal.get(Calendar.DAY_OF_WEEK)
        if (dow == Calendar.SATURDAY || dow == Calendar.SUNDAY) return true
        val hour = cal.get(Calendar.HOUR_OF_DAY)
        for (i in 0 until windows.length()) {
            val w = windows.optJSONArray(i) ?: continue
            if (w.length() >= 2 && hour >= w.optInt(0) && hour < w.optInt(1)) return false
        }
        return true
    }

    data class Amount(
        val low: Double,
        val high: Double,
        val incomplete: Boolean,
        val lowerBound: Boolean,
        val derived: Boolean = false,
        val breakdown: CostBreakdown = CostBreakdown(),
        val cacheSaving: CostCacheSaving = CostCacheSaving()
    )
    fun amount(call: JSONObject, rate: JSONObject, long: Boolean, batch: Boolean, flex: Boolean = false): Amount {
        fun n(key: String) = ModelUsagePricing.count(call, key) ?: 0
        fun nOpt(key: String) = ModelUsagePricing.count(call, key)
        fun price(key: String, fallback: Double) = if (rate.isNull(key)) fallback else rate.optDouble(key, fallback)
        val rawIn = nOpt("input_tokens")
        val rawOut = nOpt("output_tokens")
        val input = rawIn ?: 0
        val output = rawOut ?: 0
        val read = n("cache_read_tokens")
        val lifetimes = listOf("5m", "1h", "30m", "12h")
        val portions = lifetimes.map { n("cache_write_${it}_tokens") }
        val written = maxOf(n("cache_write_tokens"), portions.sum())
        val ordinary = (input - read - written).coerceAtLeast(0)
        val baseIn = if (!rate.isNull("text_input")) rate.optDouble("text_input") else rate.optDouble("input", 0.0)
        val inRate = if (long) rate.optDouble("long_input", baseIn) else baseIn
        val outRate = if (long) rate.optDouble("long_output", rate.optDouble("output", 0.0)) else rate.optDouble("output", 0.0)
        val maxInput = if (long) inRate else price("max_input", inRate)
        val cached = if (long) price("long_cached_input", price("cached_input", inRate)) else price("cached_input", inRate)
        val maxCached = if (long) cached else price("max_cached_input", cached)
        val writes = rate.optJSONObject("cache_write_multipliers") ?: JSONObject()
        val storageTok = nOpt("cache_storage_tokens")
        val storageTtl = nOpt("cache_storage_ttl_seconds")
        val hasPricedStorage = storageTok != null && storageTtl != null && !rate.isNull("cache_storage_per_hour")
        var incomplete = call.optBoolean("pricing_incomplete") || rate.optBoolean("pricing_unlisted") || (call.optBoolean("explicit_cache") && !hasPricedStorage) || read + written > input
        if (read > 0 && rate.isNull("cached_input")) incomplete = true
        val multiplier = if (batch) rate.optDouble("batch_multiplier", 1.0) else 1.0
        val flexMul = if (flex) 0.5 else 1.0
        val mul = multiplier * flexMul
        // Some providers keep cache-read pricing at the standard rate in Batch or Flex (e.g. Gemini 3.1 Pro).
        val cachedMultiplier = when {
            batch -> rate.optDouble("batch_cached_multiplier", multiplier)
            flex -> rate.optDouble("flex_cached_multiplier", flexMul)
            else -> 1.0
        }
        val cachedFactor = if (!rate.isNull("cached_input") && mul > 0.0) cachedMultiplier / mul else 1.0
        var derived = false
        val audioTps = if (rate.isNull("audio_tokens_per_second")) null else rate.optDouble("audio_tokens_per_second")
        var estAudioIn: Double? = null
        var estAudioOut: Double? = null
        if (audioTps != null) {
            val inMs = nOpt("audio_in_ms") ?: nOpt("duration_ms")
            if (rawIn == null && inMs != null) { estAudioIn = (inMs / 1000.0) * audioTps; derived = true }
            val outMs = nOpt("audio_out_ms")
            if (rawOut == null && outMs != null && !rate.isNull("audio_output")) { estAudioOut = (outMs / 1000.0) * audioTps; derived = true }
        }
        val audioInTok = nOpt("audio_input_tokens")
        val textInTok = nOpt("text_input_tokens")
        val imgInTok = nOpt("image_input_tokens")
        var lowInOnly = 0.0
        var highInOnly = 0.0
        var lowCacheRead = 0.0
        var highCacheRead = 0.0
        var lowCacheWrite = 0.0
        var highCacheWrite = 0.0
        var noCacheReadLow = 0.0
        var noCacheReadHigh = 0.0
        var noCacheWriteLow = 0.0
        var noCacheWriteHigh = 0.0
        if (audioInTok != null || textInTok != null || imgInTok != null) {
            val cText = n("cached_text_tokens"); val cImg = n("cached_image_tokens"); val cAudio = n("cached_audio_tokens")
            val hasModCache = !call.isNull("cached_text_tokens") || !call.isNull("cached_image_tokens") || !call.isNull("cached_audio_tokens")
            var ordText = ((textInTok ?: 0) - cText).coerceAtLeast(0)
            var ordImg = ((imgInTok ?: 0) - cImg).coerceAtLeast(0)
            var ordAudio = ((audioInTok ?: 0) - cAudio).coerceAtLeast(0)
            var overOrd = (ordText + ordImg + ordAudio) - ordinary
            if (overOrd > 0) {
                val cutText = minOf(ordText, overOrd); ordText -= cutText; overOrd -= cutText
                val cutImg = minOf(ordImg, overOrd); ordImg -= cutImg; overOrd -= cutImg
                val cutAudio = minOf(ordAudio, overOrd); ordAudio -= cutAudio
            }
            val remOrd = (ordinary - ordText - ordImg - ordAudio).coerceAtLeast(0)
            val imgInRate = price("image_input", inRate)
            val audInRate = price("audio_input", inRate)
            lowInOnly = ordText * inRate + ordImg * imgInRate + ordAudio * audInRate + remOrd * inRate
            highInOnly = ordText * maxInput + ordImg * imgInRate + ordAudio * audInRate + remOrd * maxInput
            if (hasModCache) {
                val cachedImgRate = if (!rate.isNull("cached_image_input")) rate.optDouble("cached_image_input", cached) else if (!rate.isNull("cached_input")) cached else imgInRate
                val cachedAudRate = if (!rate.isNull("cached_audio_input")) rate.optDouble("cached_audio_input", cached) else if (!rate.isNull("cached_input")) cached else audInRate
                val modCache = (cText * cached + cImg * cachedImgRate + cAudio * cachedAudRate) * cachedFactor
                lowCacheRead += modCache; highCacheRead += modCache
                noCacheReadLow = cText * inRate + cImg * imgInRate + cAudio * audInRate
                noCacheReadHigh = cText * maxInput + cImg * imgInRate + cAudio * audInRate
            } else {
                lowCacheRead += read * cached * cachedFactor
                highCacheRead += read * maxCached * cachedFactor
                noCacheReadLow = read * inRate
                noCacheReadHigh = read * maxInput
            }
        } else if (estAudioIn != null) {
            val v = estAudioIn * price("audio_input", inRate)
            lowInOnly = v; highInOnly = v
        } else {
            val modInMax = if (rate.optString("unit") == "image" && !rate.isNull("image_input")) maxOf(maxInput, rate.optDouble("image_input")) else maxInput
            lowInOnly = ordinary * inRate
            highInOnly = ordinary * (if (long) inRate else modInMax)
            lowCacheRead = read * cached * cachedFactor
            highCacheRead = read * maxCached * cachedFactor
            noCacheReadLow = read * inRate
            noCacheReadHigh = read * (if (long) inRate else modInMax)
        }
        if (written > 0) {
            noCacheWriteLow = written * inRate
            noCacheWriteHigh = written * maxInput
        }
        for ((i, ttl) in lifetimes.withIndex()) {
            if (portions[i] > 0 && writes.isNull(ttl)) incomplete = true
            lowCacheWrite += portions[i] * inRate * writes.optDouble(ttl, 1.0)
            highCacheWrite += portions[i] * maxInput * writes.optDouble(ttl, 1.0)
        }
        val unknown = (written - portions.sum()).coerceAtLeast(0)
        if (unknown > 0) {
            incomplete = true
            val possible = writes.keys().asSequence().map { writes.getDouble(it) }.toList()
            lowCacheWrite += unknown * inRate * (possible.minOrNull() ?: 1.0)
            highCacheWrite += unknown * maxInput * (possible.maxOrNull() ?: 1.0)
        }
        val imgOutTok = nOpt("image_output_tokens")
        val audOutTok = nOpt("audio_output_tokens")
        val maxOut = price("max_output", outRate)
        var lowOut = 0.0; var highOut = 0.0; var perImageExtra = 0.0
        val imgPerImage = rate.optJSONObject("image_per_image")
        when {
            imgOutTok != null && !rate.isNull("image_output") -> {
                val txtOut = (output - imgOutTok).coerceAtLeast(0)
                val imgRate = rate.getDouble("image_output")
                lowOut = txtOut * outRate + imgOutTok * imgRate
                highOut = txtOut * maxOut + imgOutTok * imgRate
            }
            audOutTok != null && !rate.isNull("audio_output") -> {
                val txtOut = (output - audOutTok).coerceAtLeast(0)
                val audRate = rate.getDouble("audio_output")
                lowOut = txtOut * outRate + audOutTok * audRate
                highOut = txtOut * maxOut + audOutTok * audRate
            }
            estAudioOut != null && !rate.isNull("audio_output") -> {
                val v = estAudioOut * rate.getDouble("audio_output")
                lowOut = v; highOut = v
            }
            imgPerImage != null && nOpt("images") != null -> {
                val cnt = n("images")
                val res = call.optString("resolution").lowercase()
                val vals = imgPerImage.keys().asSequence().mapNotNull { k -> imgPerImage.optDouble(k).takeIf { it.isFinite() } }.toList()
                val pVal = if (res.isNotEmpty() && !imgPerImage.isNull(res)) imgPerImage.optDouble(res) else if (!imgPerImage.isNull("default")) imgPerImage.optDouble("default") else null
                val loP = pVal ?: (vals.minOrNull() ?: 0.0)
                val hiP = pVal ?: (vals.maxOrNull() ?: 0.0)
                if (cnt > 0) {
                    derived = true
                    perImageExtra = cnt * loP
                    val txtOut = if (imgOutTok != null) (output - imgOutTok).coerceAtLeast(0) else if (rawOut != null && !rate.isNull("image_output")) 0 else output
                    lowOut = txtOut * outRate
                    highOut = txtOut * maxOut + cnt * (hiP - loP).coerceAtLeast(0.0) * 1e6
                }
            }
            !rate.isNull("image_output") && output > 0 -> {
                lowOut = output * outRate
                highOut = output * rate.getDouble("image_output")
                incomplete = true
            }
            else -> {
                lowOut = output * outRate
                highOut = output * maxOut
            }
        }
        val offPeak = isDefinitelyDeepSeekOffPeak(call, rate)
        val inPart = CostBreakdownPart((lowInOnly / 1e6) * mul, ((if (offPeak) lowInOnly else highInOnly) / 1e6) * mul)
        val cacheReadPart = CostBreakdownPart((lowCacheRead / 1e6) * mul, ((if (offPeak) lowCacheRead else highCacheRead) / 1e6) * mul)
        val cacheWritePart = CostBreakdownPart((lowCacheWrite / 1e6) * mul, ((if (offPeak) lowCacheWrite else highCacheWrite) / 1e6) * mul)
        val outPart = CostBreakdownPart(((lowOut / 1e6) + perImageExtra) * mul, (((if (offPeak) lowOut else highOut) / 1e6) + perImageExtra) * mul)
        var storagePart = CostBreakdownPart()
        var toolsLow = 0.0
        var toolsHigh = 0.0
        var low = inPart.low + cacheReadPart.low + cacheWritePart.low + outPart.low
        var high = inPart.high + cacheReadPart.high + cacheWritePart.high + outPart.high
        if (hasPricedStorage) {
            val storageUsd = storageTok!! * rate.getDouble("cache_storage_per_hour") * (storageTtl!! / 3600.0) / 1e6
            low += storageUsd; high += storageUsd
            storagePart = CostBreakdownPart(storageUsd, storageUsd)
        }
        var lowerBound = false
        val tools = rate.optJSONObject("tool_rates") ?: JSONObject()
        fun add(count: Int, key: String) {
            if (count <= 0) return
            if (tools.isNull(key)) { incomplete = true; return }
            val cost = count * tools.getDouble(key)
            low += cost; high += cost
            toolsLow += cost; toolsHigh += cost
        }
        val searches = n("web_search_calls")
        add(searches, if (call.optBoolean("search_preview")) "web_search_preview" else "web_search")
        if (searches > 0 && !call.optBoolean("search_preview") && rate.has("search_content_tokens")) {
            val cost = searches * rate.getDouble("search_content_tokens") * inRate / 1e6
            low += cost; high += cost
            toolsLow += cost; toolsHigh += cost
        }
        add(n("file_search_calls"), "file_search")
        val queries = n("grounding_queries")
        add(if (tools.has("grounding_prompt")) minOf(1, queries) else queries, if (tools.has("grounding_prompt")) "grounding_prompt" else "grounding_query")
        val code = n("code_execution_calls")
        if (code > 0 && !call.optBoolean("code_execution_free")) {
            when (rate.optString("provider")) {
                "openai" -> {
                    val units = (ModelUsagePricing.count(call, "container_sessions") ?: 1) * maxOf(1, n("container_memory_gb"))
                    // Containers bill per minute with a 5-minute minimum; usage omits runtime, so 5 min..20-min block.
                    if (units > 0 && !tools.isNull("container_session") && !tools.isNull("container_session_minimum")) {
                        val loC = units * tools.getDouble("container_session_minimum")
                        val hiC = units * tools.getDouble("container_session")
                        low += loC; high += hiC
                        toolsLow += loC; toolsHigh += hiC
                    } else add(units, "container_session")
                    incomplete = true
                }
                "anthropic" -> { add(1, "code_execution_minimum"); incomplete = true; lowerBound = true }
                else -> add(code, "code_execution")
            }
        }
        val breakdown = CostBreakdown(
            input = inPart,
            output = outPart,
            cacheRead = cacheReadPart,
            cacheWrite = cacheWritePart,
            cacheStorage = storagePart,
            tools = CostBreakdownPart(toolsLow, toolsHigh)
        )
        val noCacheInLow = ((noCacheReadLow + noCacheWriteLow) / 1e6) * mul
        val noCacheInHigh = ((if (offPeak) (noCacheReadLow + noCacheWriteLow) else (noCacheReadHigh + noCacheWriteHigh)) / 1e6) * mul
        val actualCacheLow = cacheReadPart.low + cacheWritePart.low + storagePart.low
        val actualCacheHigh = cacheReadPart.high + cacheWritePart.high + storagePart.high
        val deltaLow = noCacheInLow - actualCacheLow
        val deltaHigh = noCacheInHigh - actualCacheHigh
        val cacheActive = (read > 0 && !rate.isNull("cached_input")) || written > 0 || hasPricedStorage
        val cacheSaving = CostCacheSaving(
            low = minOf(deltaLow, deltaHigh),
            high = maxOf(deltaLow, deltaHigh),
            withoutCacheLow = (low + deltaLow).coerceAtLeast(0.0),
            withoutCacheHigh = (high + deltaHigh).coerceAtLeast(0.0),
            active = cacheActive,
            calls = if (cacheActive) 1 else 0
        )
        return Amount(low, high, incomplete, lowerBound, derived, breakdown, cacheSaving)
    }
}
