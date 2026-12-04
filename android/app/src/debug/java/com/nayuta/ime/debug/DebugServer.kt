package com.nayuta.ime.debug

import android.content.Context
import android.net.LocalServerSocket
import android.net.LocalSocket
import java.io.BufferedInputStream
import java.io.IOException
import java.io.OutputStream
import java.util.concurrent.Executors

/**
 * 端末内デバッグサーバ。
 *
 * `localhost` の TCP ではなく **abstract UNIX ソケット** で待ち受ける。
 * こうすると `INTERNET` 権限が不要で、リリース APK の「権限ゼロ」を崩さずに済む。
 *
 * ```bash
 * adb forward tcp:8765 localabstract:nayuta_debug
 * curl -s http://127.0.0.1:8765/v1/state
 * ```
 *
 * debug ビルドでのみ、[NayutaDebugApplication] から起動される。
 */
class DebugServer(private val context: Context) {

    private var serverSocket: LocalServerSocket? = null
    private var acceptThread: Thread? = null

    @Volatile
    private var running = false

    private val api = DebugApi(context)

    private val workers = Executors.newCachedThreadPool { runnable ->
        Thread(runnable, "nayuta-debug-io").apply { isDaemon = true }
    }

    fun start(): Boolean {
        if (running) return true
        return try {
            val socket = LocalServerSocket(SOCKET_NAME)
            serverSocket = socket
            running = true
            acceptThread = Thread({ acceptLoop(socket) }, "nayuta-debug-accept").apply {
                isDaemon = true
                start()
            }
            DebugLog.add("listening on $SOCKET_NAME (v$VERSION)")
            true
        } catch (e: IOException) {
            DebugLog.error("failed to listen on $SOCKET_NAME", e)
            false
        }
    }

    fun stop() {
        running = false
        try {
            serverSocket?.close()
        } catch (_: IOException) {
        }
        serverSocket = null
        workers.shutdownNow()
    }

    private fun acceptLoop(socket: LocalServerSocket) {
        while (running) {
            val client = try {
                socket.accept()
            } catch (e: IOException) {
                if (running) DebugLog.error("accept failed", e)
                null
            } ?: continue

            workers.execute { handle(client) }
        }
    }

    private fun handle(client: LocalSocket) {
        try {
            client.use { socket ->
                socket.soTimeout = SOCKET_TIMEOUT_MS
                val request = try {
                    HttpProtocol.readRequest(BufferedInputStream(socket.inputStream))
                } catch (e: HttpException) {
                    writeError(socket.outputStream, e.status, e.message ?: "bad request")
                    return
                } ?: return

                val response = api.handle(request)
                val out = socket.outputStream
                out.write(
                    HttpProtocol.response(response.status, response.contentType, response.body),
                )
                out.flush()
            }
        } catch (e: IOException) {
            // クライアントが途中で切っただけのことが多い。ログだけ残す。
            DebugLog.add("connection closed: ${e.message}")
        } catch (e: Throwable) {
            DebugLog.error("unexpected error while handling request", e)
        }
    }

    private fun writeError(out: OutputStream, status: Int, message: String) {
        val body = json(
            "ok" to false,
            "error" to json("code" to "bad_request", "message" to message),
        ).encode(pretty = true).toByteArray(Charsets.UTF_8)
        out.write(HttpProtocol.response(status, "application/json; charset=utf-8", body))
        out.flush()
    }

    companion object {
        /** `adb forward tcp:8765 localabstract:<この名前>` で繋ぐ。 */
        const val SOCKET_NAME = "nayuta_debug"
        const val VERSION = "1"

        private const val SOCKET_TIMEOUT_MS = 30_000
    }
}
