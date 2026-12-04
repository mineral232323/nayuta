package com.nayuta.ime.debug

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream

class HttpTest {

    @Test
    fun `parse post request with japanese body`() {
        val body = """{"key":"か","direction":"down"}"""
        val bodyBytes = body.toByteArray(Charsets.UTF_8)
        val raw = buildString {
            append("POST /v1/flick?x=1&y=%E3%81%82 HTTP/1.1\r\n")
            append("Host: 127.0.0.1:8765\r\n")
            append("Content-Type: application/json\r\n")
            append("Content-Length: ").append(bodyBytes.size).append("\r\n")
            append("\r\n")
            append(body)
        }

        val request = HttpProtocol.readRequest(ByteArrayInputStream(raw.toByteArray(Charsets.UTF_8)))!!
        assertEquals("POST", request.method)
        assertEquals("/v1/flick", request.path)
        assertEquals("1", request.query["x"])
        assertEquals("あ", request.query["y"])
        assertEquals("127.0.0.1:8765", request.headers["host"])
        assertEquals("application/json", request.headers["content-type"])
        assertEquals(body, request.body)
    }

    @Test
    fun `read body by byte length not char length`() {
        // 3 バイト文字を含む本文。文字数で読むと壊れる。
        val body = """{"text":"あいう"}"""
        val bytes = body.toByteArray(Charsets.UTF_8)
        val head = "POST /v1/type HTTP/1.1\r\nContent-Length: ${bytes.size}\r\n\r\n"
        val stream = ByteArrayInputStream(head.toByteArray(Charsets.US_ASCII) + bytes)
        val request = HttpProtocol.readRequest(stream)!!
        assertEquals(body, request.body)
        assertEquals("type", request.path.removePrefix("/v1/"))
    }

    @Test
    fun `get request without body`() {
        val raw = "GET /v1/state HTTP/1.1\r\nHost: x\r\n\r\n"
        val request = HttpProtocol.readRequest(ByteArrayInputStream(raw.toByteArray()))!!
        assertEquals("GET", request.method)
        assertEquals("/v1/state", request.path)
        assertEquals("", request.body)
        assertTrue(request.query.isEmpty())
    }

    @Test
    fun `empty stream returns null`() {
        assertNull(HttpProtocol.readRequest(ByteArrayInputStream(ByteArray(0))))
    }

    @Test(expected = HttpException::class)
    fun `oversized body is rejected`() {
        val head = "POST /v1/type HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"
        HttpProtocol.readRequest(ByteArrayInputStream(head.toByteArray()))
    }

    @Test
    fun `response has correct length and status line`() {
        val body = """{"ok":true}""".toByteArray()
        val response = HttpProtocol.response(200, "application/json; charset=utf-8", body)
        val text = response.toString(Charsets.UTF_8)
        assertTrue(text.startsWith("HTTP/1.1 200 OK\r\n"))
        assertTrue(text.contains("Content-Length: ${body.size}\r\n"))
        assertTrue(text.endsWith("\r\n\r\n{\"ok\":true}"))
    }

    @Test
    fun `trailing slash is normalized`() {
        val (path, _) = HttpProtocol.splitTarget("/v1/state/")
        assertEquals("/v1/state", path)
    }
}
