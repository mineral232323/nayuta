package com.nayuta.ime.converter.v2

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * [NativeV2Engine] のペイロード復号（リトルエンディアン）の検証。
 *
 * `crates/nayuta-decoder/src/jni.rs` の `pack_nbest` / `pack_candidates` と
 * 同じバイト列をテスト側で組み立て、Kotlin 側が同じ解釈をすることを固定する。
 * `.so` を読み込まないので、ネイティブ無しの JVM でも実行できる。
 */
class NativeV2PayloadTest {

    /** jni.rs の詰め込み処理と同じ手順でペイロードを組む。 */
    private class PayloadWriter(initial: Int = 1 shl 12) {
        private val buf = ByteBuffer.allocate(initial).order(ByteOrder.LITTLE_ENDIAN)

        fun u32(value: Int) = apply { buf.putInt(value) }
        fun i32(value: Int) = apply { buf.putInt(value) }
        fun f64(value: Double) = apply { buf.putDouble(value) }

        /** u32 長 + UTF-8 本体。 */
        fun utf8(text: String) = apply {
            val bytes = text.toByteArray(Charsets.UTF_8)
            buf.putInt(bytes.size)
            buf.put(bytes)
        }

        fun bytes(): ByteArray = buf.array().copyOf(buf.position())
    }

    private fun nbestOf(vararg paths: V2DecodedPath): ByteArray {
        val w = PayloadWriter()
        w.u32(paths.size)
        for (p in paths) {
            w.f64(p.totalScore)
            w.f64(p.baseScore)
            w.utf8(p.surface)
            w.u32(p.edges.size)
            for (e in p.edges) {
                w.u32(e.start)
                w.u32(e.end)
                w.i32(e.wordCost)
            }
        }
        return w.bytes()
    }

    // ------------------------------------------------------------------
    // n-best
    // ------------------------------------------------------------------

    @Test
    fun `n-best ペイロードを経路と弧に復号する`() {
        val payload = nbestOf(
            V2DecodedPath(
                totalScore = -1234.5,
                baseScore = -1000.25,
                surface = "税金を納める",
                edges = listOf(
                    V2DecodedEdge(0, 3, 2500),
                    V2DecodedEdge(3, 4, -50),
                    V2DecodedEdge(4, 6, 1200),
                ),
            ),
            V2DecodedPath(
                totalScore = -2000.0,
                baseScore = -1800.0,
                surface = "税を治める",
                edges = listOf(V2DecodedEdge(0, 1, 900), V2DecodedEdge(1, 5, 700)),
            ),
        )

        val paths = NativeV2Engine.parseNbestPayload(payload)
        assertEquals(2, paths.size)
        assertEquals(-1234.5, paths[0].totalScore, 0.0)
        assertEquals(-1000.25, paths[0].baseScore, 0.0)
        assertEquals("税金を納める", paths[0].surface)
        assertEquals(3, paths[0].edges.size)
        assertEquals(V2DecodedEdge(0, 3, 2500), paths[0].edges[0])
        assertEquals(V2DecodedEdge(3, 4, -50), paths[0].edges[1])
        assertEquals(V2DecodedEdge(4, 6, 1200), paths[0].edges[2])
        assertEquals("税を治める", paths[1].surface)
        assertEquals(2, paths[1].edges.size)
    }

    @Test
    fun `弧が無い経路も復号できる`() {
        val payload = nbestOf(
            V2DecodedPath(totalScore = -1.0, baseScore = -1.0, surface = "", edges = emptyList()),
        )
        val paths = NativeV2Engine.parseNbestPayload(payload)
        assertEquals(1, paths.size)
        assertTrue(paths[0].edges.isEmpty())
        assertEquals("", paths[0].surface)
    }

    @Test
    fun `空の n-best ペイロードは空リストになる`() {
        // jni.rs の pack_nbest(&[]) はヘッダ 4 バイトだけを返す。
        assertTrue(NativeV2Engine.parseNbestPayload(ByteArray(4)).isEmpty())
        assertTrue(NativeV2Engine.parseNbestPayload(ByteArray(0)).isEmpty())
    }

    @Test
    fun `途中で切れた n-best ペイロードでも落ちない`() {
        val full = nbestOf(
            V2DecodedPath(-10.0, -9.0, "今日", listOf(V2DecodedEdge(0, 2, 100))),
            V2DecodedPath(-20.0, -19.0, "京", listOf(V2DecodedEdge(0, 2, 200))),
        )
        // 2 本目の表記の途中で切る。
        val truncated = full.copyOf(full.size - 5)
        val paths = NativeV2Engine.parseNbestPayload(truncated)
        assertEquals("切れた経路は捨てて、完全な経路だけ返す", 1, paths.size)
        assertEquals("今日", paths[0].surface)
    }

    // ------------------------------------------------------------------
    // 候補
    // ------------------------------------------------------------------

    @Test
    fun `候補ペイロードを表記とコストに復号する`() {
        val w = PayloadWriter()
        w.u32(3)
        w.utf8("税金")
        w.i32(2500)
        w.utf8("ぜいきん")
        w.i32(-1)
        w.utf8("Android")
        w.i32(0)

        val cands = NativeV2Engine.parseCandidatesPayload(w.bytes())
        assertEquals(3, cands.size)
        assertEquals(V2Candidate("税金", 2500), cands[0])
        assertEquals(V2Candidate("ぜいきん", -1), cands[1])
        assertEquals(V2Candidate("Android", 0), cands[2])
    }

    @Test
    fun `空の候補ペイロードは空リストになる`() {
        assertTrue(NativeV2Engine.parseCandidatesPayload(ByteArray(4)).isEmpty())
        assertTrue(NativeV2Engine.parseCandidatesPayload(ByteArray(0)).isEmpty())
    }

    @Test
    fun `途中で切れた候補ペイロードでも落ちない`() {
        val w = PayloadWriter()
        w.u32(2)
        w.utf8("税金")
        w.i32(2500)
        val truncated = w.bytes().let { it.copyOf(it.size - 3) }
        assertTrue(NativeV2Engine.parseCandidatesPayload(truncated).isEmpty())
    }

    // ------------------------------------------------------------------
    // UTF-8 以外の前提
    // ------------------------------------------------------------------

    @Test
    fun `表記はバイト長ではなく UTF-8 で読む`() {
        // 日本語 3 文字 = 9 バイト。u32 はバイト長なので、そのまま復号できること。
        val w = PayloadWriter()
        w.u32(1)
        w.utf8("日本語")
        w.i32(100)
        val cands = NativeV2Engine.parseCandidatesPayload(w.bytes())
        assertEquals(1, cands.size)
        assertEquals("日本語", cands[0].surface)
    }

    @Test
    fun `壊れた件数ヘッダは空として扱う`() {
        // u32 最大値（= -1 相当）の件数は上限を超えるので復号しない。
        val payload = ByteBuffer.allocate(4)
            .order(ByteOrder.LITTLE_ENDIAN)
            .putInt(-1)
            .array()
        assertTrue(NativeV2Engine.parseCandidatesPayload(payload).isEmpty())
        assertTrue(NativeV2Engine.parseNbestPayload(payload).isEmpty())
    }
}
