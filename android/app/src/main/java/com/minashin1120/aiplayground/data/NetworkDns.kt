package com.minashin1120.aiplayground.data

import com.minashin1120.aiplayground.BuildConfig
import com.minashin1120.aiplayground.data.direct.DirectHttp
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import okhttp3.CookieJar
import okhttp3.Dns
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.dnsoverhttps.DnsOverHttps
import java.net.InetAddress
import java.net.UnknownHostException
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit

/** Resolve before connecting, without replaying a model request or weakening TLS verification. */
internal class RecoveringDns(
    private val primary: Dns,
    private val fallback: Dns,
    private val allowed: (String) -> Boolean,
    private val onFallback: () -> Unit = {},
) : Dns {
    override fun lookup(hostname: String): List<InetAddress> {
        val host = hostname.lowercase(Locale.ROOT).removeSuffix(".")
        val original = try {
            val addresses = primary.lookup(hostname)
            if (addresses.isNotEmpty()) return addresses
            UnknownHostException("Empty DNS response")
        } catch (error: UnknownHostException) {
            error
        }
        if (!allowed(host)) throw original
        val op = UUID.randomUUID().toString()
        val started = System.nanoTime()
        ActivityLog.log("dns.fallback", "op" to op, "phase" to "start")
        try {
            val addresses = fallback.lookup(host)
            if (addresses.isEmpty()) throw UnknownHostException("Empty DNS response")
            ActivityLog.log("dns.fallback", "op" to op, "phase" to "done", "count" to addresses.size,
                "ms" to (System.nanoTime() - started) / 1_000_000)
            runCatching { onFallback() }
            return addresses
        } catch (error: UnknownHostException) {
            ActivityLog.log("dns.fallback", "op" to op, "phase" to "error", "error_code" to NetworkTrace.failureCode(error),
                "ms" to (System.nanoTime() - started) / 1_000_000)
            if (error !== original) original.addSuppressed(error)
            throw original
        }
    }
}

/** A resolver outage must not make all allowed API and update hosts unresolvable. */
internal class FailoverDns(private val resolvers: List<Dns>) : Dns {
    init { require(resolvers.isNotEmpty()) }

    override fun lookup(hostname: String): List<InetAddress> {
        val op = UUID.randomUUID().toString()
        var failure: UnknownHostException? = null
        for ((index, resolver) in resolvers.withIndex()) {
            val started = System.nanoTime()
            ActivityLog.log("dns.fallback", "op" to op, "index" to index, "phase" to "start")
            try {
                val addresses = resolver.lookup(hostname)
                if (addresses.isEmpty()) throw UnknownHostException("Empty DNS response")
                ActivityLog.log("dns.fallback", "op" to op, "index" to index, "phase" to "done",
                    "count" to addresses.size, "ms" to (System.nanoTime() - started) / 1_000_000)
                return addresses
            } catch (error: UnknownHostException) {
                ActivityLog.log("dns.fallback", "op" to op, "index" to index, "phase" to "error", "error_code" to NetworkTrace.failureCode(error),
                    "ms" to (System.nanoTime() - started) / 1_000_000)
                if (failure == null) failure = error
                else if (failure !== error) failure.addSuppressed(error)
            }
        }
        throw checkNotNull(failure)
    }
}

/** Coalesces parallel lookups and repeated failures into one visible notice per 30 seconds. */
internal class DnsFallbackNotice(
    private val emit: () -> Unit,
    private val now: () -> Long = { System.nanoTime() / 1_000_000 },
    private val canShow: () -> Boolean = { true },
) {
    private var last: Long? = null
    @Synchronized fun show() {
        if (!canShow()) return
        val time = now()
        if (last?.let { time - it < 30_000 } == true) return
        last = time
        emit()
    }
}

/** Only resumed in-app notice hosts subscribe. Background events have no replay or cooldown cost. */
internal class DnsFallbackNotifications(now: () -> Long = { System.nanoTime() / 1_000_000 }) {
    private val events = MutableSharedFlow<Unit>(extraBufferCapacity = 1, onBufferOverflow = BufferOverflow.DROP_OLDEST)
    val notices = events.asSharedFlow()
    private val limiter = DnsFallbackNotice({ events.tryEmit(Unit) }, now, { events.subscriptionCount.value > 0 })
    fun show() = limiter.show()
}

object NetworkDns : Dns {
    const val NOTICE = "端末のDNSに失敗したため、DNS補助（Cloudflare／Google）を使用しています。"
    private val notifications = DnsFallbackNotifications()
    val notices = notifications.notices
    private val resolver by lazy {
        // A dedicated client has no credentials or cookies and cannot recursively use this resolver.
        // Bootstrap IPs keep the resolver reachable even when Android cannot resolve its hostname.
        val transport = OkHttpClient.Builder().cookieJar(CookieJar.NO_COOKIES)
            .eventListenerFactory { NetworkTrace(context = 4) }
            .protocols(listOf(Protocol.HTTP_1_1))
            .followRedirects(false).followSslRedirects(false)
            .connectTimeout(3, TimeUnit.SECONDS).readTimeout(3, TimeUnit.SECONDS)
            .callTimeout(5, TimeUnit.SECONDS).build()
        val cloudflare = DnsOverHttps.Builder().client(transport)
            .url("https://cloudflare-dns.com/dns-query".toHttpUrl()).post(true)
            .bootstrapDnsHosts(
                InetAddress.getByAddress(byteArrayOf(1, 1, 1, 1)),
                InetAddress.getByAddress(byteArrayOf(1, 0, 0, 1)),
                InetAddress.getByName("2606:4700:4700::1111"),
                InetAddress.getByName("2606:4700:4700::1001"),
            ).build()
        val google = DnsOverHttps.Builder().client(transport)
            .url("https://dns.google/dns-query".toHttpUrl()).post(true)
            .bootstrapDnsHosts(
                InetAddress.getByAddress(byteArrayOf(8, 8, 8, 8)),
                InetAddress.getByAddress(byteArrayOf(8, 8, 4, 4)),
                InetAddress.getByName("2001:4860:4860::8888"),
                InetAddress.getByName("2001:4860:4860::8844"),
            ).build()
        RecoveringDns(Dns.SYSTEM, FailoverDns(listOf(cloudflare, google)), ::allowsFallback, notifications::show)
    }
    override fun lookup(hostname: String): List<InetAddress> = resolver.lookup(hostname)

    internal fun allowsFallback(host: String): Boolean =
        host == BuildConfig.BASE_URL.toHttpUrl().host || host in DirectHttp.PROVIDER_HOSTS ||
            Regex("^[a-z0-9-]+-aiplatform\\.googleapis\\.com$").matches(host) ||
            host in setOf("github.com", "api.github.com", "githubusercontent.com") ||
            host.endsWith(".githubusercontent.com")
}

internal fun dnsFailureMessage(error: Throwable): String? {
    val seen = HashSet<Throwable>()
    var cause: Throwable? = error
    while (cause != null && seen.add(cause)) {
        if (cause is UnknownHostException)
            return "接続先の名前を解決できませんでした。通信環境やVPN・プライベートDNSの設定を確認して再試行してください。"
        cause = cause.cause
    }
    return null
}
