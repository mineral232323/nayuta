package com.nayuta.ime.debug

import java.io.ByteArrayOutputStream
import java.io.EOFException
import java.io.InputStream
import java.net.URLDecoder

/**
 * デバッグ API の HTTP 部分。
 *
 * ここも Android に依存しないので、JVM 単体テストでパースと出力を検証できる。
 * 実ソケット部分（[DebugServer]）は、このクラスが返した [HttpRequest] を
 * そのまま [DebugApi] に渡すだけの薄いアダプタにしてある。
 */
data class HttpRequest(
    val method: String,
    val path: String,
    val query: Map<String, String>,
    val headers: Map<String, String>,
    val body: String,
)

object HttpProtocol {

    const val MAX_HEAD_BYTES = 16 * 1024
    const val MAX_BODY_BYTES = 4 * 1024 * 1024

    private val REASONS = mapOf(
        200 to "OK",
        202 to "Accepted",
        400 to "Bad Request",
        404 to "Not Found",
        405 to "Method Not Allowed",
        413 to "Payload Too Large",
        500 to "Internal Server Error",
    )

    fun reason(status: Int): String = REASONS[status] ?: ""

    /**
     * ソケットから 1 リクエスト読む。接続が最初から閉じていれば null。
     *
     * `Content-Length` はバイト数なので、本文は必ずバイトで読んでから UTF-8 で
     * デコードする（マルチバイト文字が壊れないように）。
     */
    fun readRequest(input: InputStream): HttpRequest? {
        val head = readHead(input) ?: return null
        val lines = head.split("\r\n", "\n")
        if (lines.isEmpty() || lines[0].isBlank()) return null

        val requestLine = lines[0].trim().split(" ")
        if (requestLine.size < 2) throw HttpException(400, "malformed request line: ${lines[0]}")
        val method = requestLine[0].uppercase()
        val target = requestLine[1]

        val headers = LinkedHashMap<String, String>()
        for (line in lines.drop(1)) {
            if (line.isBlank()) continue
            val colon = line.indexOf(':')
            if (colon <= 0) continue
            headers[line.substring(0, colon).trim().lowercase()] = line.substring(colon + 1).trim()
        }

        val length = headers["content-length"]?.toIntOrNull() ?: 0
        if (length < 0) throw HttpException(400, "negative Content-Length")
        if (length > MAX_BODY_BYTES) throw HttpException(413, "body too large: $length bytes")

        val bodyBytes = if (length == 0) ByteArray(0) else readExactly(input, length)
        val (path, query) = splitTarget(target)
        return HttpRequest(
            method = method,
            path = path,
            query = query,
            headers = headers,
            body = bodyBytes.toString(Charsets.UTF_8),
        )
    }

    /** ヘッダブロック（空行まで）を読む。最初のバイトから EOF なら null。 */
    private fun readHead(input: InputStream): String? {
        val buffer = ByteArrayOutputStream(512)
        var last4 = 0
        var any = false
        while (buffer.size() < MAX_HEAD_BYTES) {
            val b = input.read()
            if (b < 0) {
                if (!any) return null
                throw HttpException(400, "unexpected EOF in request headers")
            }
            any = true
            buffer.write(b)
            last4 = (last4 shl 8) or (b and 0xFF)
            if (last4 == 0x0D0A0D0A || last4 == 0x0A0A) {
                return buffer.toString(Charsets.UTF_8.name())
            }
        }
        throw HttpException(400, "request headers too large")
    }

    private fun readExactly(input: InputStream, length: Int): ByteArray {
        val out = ByteArray(length)
        var read = 0
        while (read < length) {
            val n = input.read(out, read, length - read)
            if (n < 0) throw EOFException("unexpected EOF in body ($read/$length bytes)")
            read += n
        }
        return out
    }

    fun splitTarget(target: String): Pair<String, Map<String, String>> {
        val q = target.indexOf('?')
        if (q < 0) return normalizePath(target) to emptyMap()
        val path = normalizePath(target.substring(0, q))
        val query = LinkedHashMap<String, String>()
        for (part in target.substring(q + 1).split('&')) {
            if (part.isEmpty()) continue
            val eq = part.indexOf('=')
            val key = if (eq < 0) part else part.substring(0, eq)
            val value = if (eq < 0) "" else part.substring(eq + 1)
            query[decode(key)] = decode(value)
        }
        return path to query
    }

    private fun normalizePath(path: String): String {
        if (path.isEmpty()) return "/"
        val withoutTrailing = path.trimEnd('/')
        return if (withoutTrailing.isEmpty()) "/" else withoutTrailing
    }

    private fun decode(value: String): String = try {
        URLDecoder.decode(value, "UTF-8")
    } catch (_: IllegalArgumentException) {
        value
    }

    /** レスポンスを組み立てる。keep-alive はせず 1 リクエスト 1 接続。 */
    fun response(
        status: Int,
        contentType: String,
        body: ByteArray,
        extraHeaders: Map<String, String> = emptyMap(),
    ): ByteArray {
        val head = StringBuilder()
        head.append("HTTP/1.1 ").append(status).append(' ').append(reason(status)).append("\r\n")
        head.append("Content-Type: ").append(contentType).append("\r\n")
        head.append("Content-Length: ").append(body.size).append("\r\n")
        head.append("Connection: close\r\n")
        head.append("Cache-Control: no-store\r\n")
        for ((key, value) in extraHeaders) {
            head.append(key).append(": ").append(value).append("\r\n")
        }
        head.append("\r\n")
        val headBytes = head.toString().toByteArray(Charsets.US_ASCII)
        return headBytes + body
    }
}

class HttpException(val status: Int, message: String) : RuntimeException(message)
