package com.nayuta.ime.converter.v2

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * v2 Stage 1（Rust デコーダ）の 1 本の経路に含まれる弧。
 *
 * [start] / [end] は**読み文字列の添字**（バイト添字ではない）。
 * [wordCost] は辞書の単語コスト（1/100 nat 単位、Mozc 由来）。
 */
data class V2DecodedEdge(
    val start: Int,
    val end: Int,
    val wordCost: Int,
)

/**
 * v2 Stage 1 の n-best 1 件。
 *
 * [totalScore] / [baseScore] はデコーダ内部のスコア（大きいほど良い）。
 * [surface] は [edges] を連結した表記で、`path[0].totalScore - path[1].totalScore` を
 * Stage 2 のゲート（マージン判定）に使う。
 */
data class V2DecodedPath(
    val totalScore: Double,
    val baseScore: Double,
    val surface: String,
    val edges: List<V2DecodedEdge>,
)

/** 読み 1 スパン分の候補（表記と単語コスト）。 */
data class V2Candidate(
    val surface: String,
    val wordCost: Int,
)

/**
 * v2 Stage 1 のバックエンド抽象。
 *
 * 本番実装は [NativeV2Backend]（`libnayuta_decoder.so` + `.nv2b` の mmap）。
 * このインターフェースを挟むことで、[V2HybridConverter] は `.so` もアセットも無い
 * JVM 単体テストで偽物に差し替えて検証できる。
 */
interface V2Backend {

    /**
     * 読みを n-best 変換する。
     *
     * @param boundaryProbs 境界確率（長さ `reading.length + 1`、無ければ null）
     * @param katakanaProbs カタカナ確率（長さ `reading.length`、無ければ null）
     * @param leftSemIds 左文脈の意味 id 列（無ければ null）
     * @param leftIsFunc 左文脈の機能語フラグ（無ければ null）
     * @param leftRightId 左文脈の連接 id（無ければ 0）
     * @param seedSurface / [seedLemma] / [seedParticle] 左文脈の連鎖シード（無ければ null）
     * @param maxPaths 返す経路数の上限
     */
    fun decodeNbest(
        reading: String,
        boundaryProbs: FloatArray?,
        katakanaProbs: FloatArray?,
        leftSemIds: IntArray?,
        leftIsFunc: ByteArray?,
        leftRightId: Int,
        seedSurface: String?,
        seedLemma: String?,
        seedParticle: String?,
        maxPaths: Int,
    ): List<V2DecodedPath>

    /** 読み 1 スパン分の表記候補をコスト昇順で返す。 */
    fun candidatesFor(reading: String, maxCands: Int): List<V2Candidate>

    /** (読み, 表記) の組がバンドル内の辞書に存在するか。 */
    fun containsPair(reading: String, surface: String): Boolean

    /** ネイティブハンドルを解放する。 */
    fun close()
}

/**
 * `libnayuta_decoder.so` の JNI 入口と、その戻り値（リトルエンディアンの
 * `ByteArray`）の純 Kotlin パーサ。
 *
 * JNI 側（`crates/nayuta-decoder/src/jni.rs`）は境界越えを 1 往復に抑えるため、
 * n-best も候補一覧も自前のバイナリ形式で詰めて返す。形式は次のとおり
 * （すべてリトルエンディアン）。
 *
 * ```text
 * n-best:
 *   u32 n_paths
 *   パスごとに: f64 total_score / f64 base_score / u32 text_len / u8[text_len] surface
 *              / u32 n_edges / n_edges 回: u32 start / u32 end / i32 word_cost
 * 候補:
 *   u32 n_cands
 *   候補ごとに: u32 surface_len / u8[surface_len] surface / i32 word_cost
 * ```
 *
 * パーサはネイティブライブラリに触らないので、`.so` を読めない JVM テストでも
 * そのまま動く（[ensureLoaded] を呼ばない限り `System.loadLibrary` は走らない）。
 */
object NativeV2Engine {

    /** ネイティブライブラリ名（`libnayuta_decoder.so`）。 */
    private const val LIB = "nayuta_decoder"

    private const val TAG = "NayutaV2Native"

    private const val NBEST_HEADER_LEN = 4
    private const val NBEST_PATH_HEADER_LEN = 20
    private const val NBEST_EDGE_LEN = 12
    private const val CANDIDATES_HEADER_LEN = 4

    /** 復号時に無制限のアロケーションをしないための上限（壊れたペイロード対策）。 */
    private const val MAX_PATHS = 256
    private const val MAX_EDGES = 1024
    private const val MAX_CANDS = 4096
    private const val MAX_TEXT_BYTES = 1 shl 16

    @Volatile
    private var loaded = false

    /**
     * `.so` を 1 度だけ読み込む。
     *
     * 失敗（`UnsatisfiedLinkError`）は握り潰さずそのまま投げ、呼び出し側の
     * [NativeV2Backend.openOrNull] が「ネイティブ無し」に落とす。
     */
    fun ensureLoaded() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary(LIB)
            loaded = true
        }
    }

    // ------------------------------------------------------------------
    // JNI（シグネチャは `jni.rs` の `Java_com_nayuta_ime_converter_v2_NativeV2Engine_*`
    // と 1 対 1 で対応する。変えるときは Rust 側も同時に変えること）
    // ------------------------------------------------------------------

    @JvmStatic
    external fun nativeOpenBundlePath(path: String): Long

    @JvmStatic
    external fun nativeOpenBundleFd(fd: Int, offset: Long, length: Long): Long

    @JvmStatic
    external fun nativeFree(handle: Long)

    @JvmStatic
    external fun nativeDecodeNbest(
        handle: Long,
        reading: String,
        boundaryProbs: FloatArray?,
        katakanaProbs: FloatArray?,
        leftSemIds: IntArray?,
        leftIsFunc: ByteArray?,
        leftRightId: Int,
        seedSurface: String?,
        seedLemma: String?,
        seedParticle: String?,
        maxPaths: Int,
    ): ByteArray

    @JvmStatic
    external fun nativeCandidatesFor(handle: Long, reading: String, maxCands: Int): ByteArray

    @JvmStatic
    external fun nativeContainsPair(handle: Long, reading: String, surface: String): Boolean

    // ------------------------------------------------------------------
    // ペイロード復号（純 Kotlin）
    // ------------------------------------------------------------------

    /** [nativeDecodeNbest] が返すペイロードを経路リストへ復号する。 */
    fun parseNbestPayload(payload: ByteArray): List<V2DecodedPath> {
        if (payload.size < NBEST_HEADER_LEN) return emptyList()
        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val nPaths = readU32(buf) ?: return emptyList()
        if (nPaths > MAX_PATHS) {
            V2Log.w(TAG, "n-best のパス数が不正です: $nPaths")
            return emptyList()
        }
        val out = ArrayList<V2DecodedPath>(nPaths.toInt())
        var remaining = nPaths
        while (remaining > 0) {
            val path = readPath(buf) ?: break
            out.add(path)
            remaining--
        }
        return out
    }

    /** [nativeCandidatesFor] が返すペイロードを候補リストへ復号する。 */
    fun parseCandidatesPayload(payload: ByteArray): List<V2Candidate> {
        if (payload.size < CANDIDATES_HEADER_LEN) return emptyList()
        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val nCands = readU32(buf) ?: return emptyList()
        if (nCands > MAX_CANDS) {
            V2Log.w(TAG, "候補数が不正です: $nCands")
            return emptyList()
        }
        val out = ArrayList<V2Candidate>(nCands.toInt())
        var remaining = nCands
        while (remaining > 0) {
            val surfaceLen = readU32(buf) ?: break
            if (surfaceLen > MAX_TEXT_BYTES) break
            if (buf.remaining().toLong() < surfaceLen + 4) break
            val text = ByteArray(surfaceLen.toInt())
            buf.get(text)
            out.add(V2Candidate(String(text, Charsets.UTF_8), buf.int))
            remaining--
        }
        return out
    }

    /** 1 経路分を読む。末尾が欠けていれば null（壊れたペイロードで落とさない）。 */
    private fun readPath(buf: ByteBuffer): V2DecodedPath? {
        if (buf.remaining() < NBEST_PATH_HEADER_LEN) return null
        val totalScore = buf.double
        val baseScore = buf.double
        val textLen = readU32(buf) ?: return null
        if (textLen > MAX_TEXT_BYTES) return null
        if (buf.remaining().toLong() < textLen + 4) return null
        val text = ByteArray(textLen.toInt())
        buf.get(text)
        val nEdges = readU32(buf) ?: return null
        if (nEdges > MAX_EDGES) return null
        if (buf.remaining().toLong() < nEdges * NBEST_EDGE_LEN) return null
        val edges = ArrayList<V2DecodedEdge>(nEdges.toInt())
        var remaining = nEdges
        while (remaining > 0) {
            val start = readU32(buf) ?: return null
            val end = readU32(buf) ?: return null
            edges.add(V2DecodedEdge(start.toInt(), end.toInt(), buf.int))
            remaining--
        }
        return V2DecodedPath(totalScore, baseScore, String(text, Charsets.UTF_8), edges)
    }

    /** 符号なし 32bit を Long で読む（残りが足りなければ null）。 */
    private fun readU32(buf: ByteBuffer): Long? =
        if (buf.remaining() < 4) null else buf.int.toLong() and 0xFFFF_FFFFL
}

/**
 * `.nv2b` バンドルを mmap して [V2Backend] を提供する本番実装。
 *
 * できるだけ APK 内のアセットを**そのまま** mmap したいので、まず
 * [android.content.res.AssetManager.openFd]（= 非圧縮アセット）を使う。
 * `noCompress` に `nv2b` が入っていない／AssetManager が fd を返せない場合は
 * 一度 `filesDir` へコピーしてから [NativeV2Engine.nativeOpenBundlePath] で開く。
 *
 * `openFd` の fd は mmap が済んだ時点で閉じる（mmap は close 後も有効）。
 */
class NativeV2Backend private constructor(
    private val handle: Long,
) : V2Backend {

    override fun decodeNbest(
        reading: String,
        boundaryProbs: FloatArray?,
        katakanaProbs: FloatArray?,
        leftSemIds: IntArray?,
        leftIsFunc: ByteArray?,
        leftRightId: Int,
        seedSurface: String?,
        seedLemma: String?,
        seedParticle: String?,
        maxPaths: Int,
    ): List<V2DecodedPath> {
        if (handle == 0L || reading.isEmpty()) return emptyList()
        val payload = NativeV2Engine.nativeDecodeNbest(
            handle,
            reading,
            boundaryProbs,
            katakanaProbs,
            leftSemIds,
            leftIsFunc,
            leftRightId,
            seedSurface,
            seedLemma,
            seedParticle,
            maxPaths,
        )
        return NativeV2Engine.parseNbestPayload(payload)
    }

    override fun candidatesFor(reading: String, maxCands: Int): List<V2Candidate> {
        if (handle == 0L || reading.isEmpty() || maxCands <= 0) return emptyList()
        return NativeV2Engine.parseCandidatesPayload(
            NativeV2Engine.nativeCandidatesFor(handle, reading, maxCands),
        )
    }

    override fun containsPair(reading: String, surface: String): Boolean {
        if (handle == 0L || reading.isEmpty() || surface.isEmpty()) return false
        return NativeV2Engine.nativeContainsPair(handle, reading, surface)
    }

    override fun close() {
        if (handle == 0L) return
        NativeV2Engine.nativeFree(handle)
    }

    companion object {
        /** APK に同梱する v2 バンドル。 */
        const val BUNDLE_ASSET = "dict/nayuta_v2_p6.nv2b"

        private const val TAG = "NayutaV2Native"

        /**
         * バンドルを開く。`libnayuta_decoder.so` が無い／バンドルが壊れている場合は
         * null を返し、呼び出し側はかな入力のフォールバックへ落ちる。
         */
        fun openOrNull(context: Context): NativeV2Backend? {
            val app = context.applicationContext
            return try {
                NativeV2Engine.ensureLoaded()
                val t0 = System.currentTimeMillis()
                val handle = openFromAsset(app) ?: openFromCopiedAsset(app)
                if (handle == null || handle == 0L) {
                    V2Log.e(TAG, "バンドルを開けませんでした: $BUNDLE_ASSET")
                    null
                } else {
                    V2Log.d(
                        TAG,
                        "opened $BUNDLE_ASSET in ${System.currentTimeMillis() - t0}ms",
                    )
                    NativeV2Backend(handle)
                }
            } catch (e: Throwable) {
                // .so 未同梱（UnsatisfiedLinkError）もここに来る。
                V2Log.e(TAG, "v2 ネイティブの初期化に失敗しました", e)
                null
            }
        }

        /** 非圧縮アセットを `openFd` で直接 mmap する（最速の経路）。 */
        private fun openFromAsset(context: Context): Long? {
            val afd = try {
                context.assets.openFd(BUNDLE_ASSET)
            } catch (e: Throwable) {
                V2Log.d(TAG, "openFd 不可（圧縮アセット？）; コピー経路へ: ${e.message}")
                return null
            }
            val handle = try {
                NativeV2Engine.nativeOpenBundleFd(
                    afd.parcelFileDescriptor.fd,
                    afd.startOffset,
                    afd.length,
                )
            } finally {
                // mmap は fd を閉じても有効。fd を掴み続けないよう即座に閉じる。
                runCatching { afd.close() }
            }
            if (handle == 0L) {
                V2Log.d(TAG, "openFd からの mmap に失敗; コピー経路へ")
                return null
            }
            return handle
        }

        /** アセットを `filesDir` へコピーし、パス指定で開く（フォールバック）。 */
        private fun openFromCopiedAsset(context: Context): Long? {
            val name = BUNDLE_ASSET.substringAfterLast('/')
            val dest = File(context.filesDir, name)
            return try {
                val copied = copyAsset(context, dest)
                val handle = NativeV2Engine.nativeOpenBundlePath(dest.absolutePath)
                if (handle == 0L) {
                    V2Log.e(TAG, "コピーしたバンドルも開けませんでした: ${dest.absolutePath}")
                    null
                } else {
                    V2Log.d(TAG, "copied $copied bytes -> ${dest.absolutePath}")
                    handle
                }
            } catch (e: Throwable) {
                V2Log.e(TAG, "バンドルのコピーに失敗しました", e)
                null
            }
        }

        /** アセットを [dest] へコピーし、コピーしたバイト数を返す。 */
        private fun copyAsset(context: Context, dest: File): Long {
            val tmp = File(dest.absolutePath + ".tmp")
            val bytes = context.assets.open(BUNDLE_ASSET).use { input ->
                FileOutputStream(tmp).use { output -> input.copyTo(output, 1 shl 20) }
            }
            if (dest.exists() && !dest.delete()) {
                V2Log.w(TAG, "古いバンドルを消せませんでした: ${dest.absolutePath}")
            }
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            return bytes
        }
    }
}
