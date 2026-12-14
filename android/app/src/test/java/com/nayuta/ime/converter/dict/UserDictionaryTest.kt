package com.nayuta.ime.converter.dict

import android.content.Context
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * ユーザー辞書の品詞つき保存・TSV 入出力の検証（issue #37）。
 *
 * 品詞は候補の並び順と「先頭固定」の判定にだけ効く。保存形式は TSV の 3 列目で、
 * 既定の品詞（名詞）は列ごと省くので旧バージョンとも読み書きできる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class UserDictionaryTest {

    private lateinit var app: Context
    private lateinit var ud: UserDictionary

    @Before
    fun setUp() {
        app = RuntimeEnvironment.getApplication()
        app.getSharedPreferences("nayuta_user_dict", Context.MODE_PRIVATE).edit().clear().commit()
        resetCache()
        ud = UserDictionary.get(app)
    }

    @Test
    fun `品詞つきで保存され 読み直しても残る`() {
        ud.add("いーろんますく", "イーロンマスク", UserPos.PROPER_NOUN)
        ud.add("さくら", "さくら", UserPos.PERSON)

        resetCache()
        val reloaded = UserDictionary.get(app)

        assertEquals(
            listOf(UserDictEntry("いーろんますく", "イーロンマスク", UserPos.PROPER_NOUN)),
            reloaded.entriesWithPos("いーろんますく"),
        )
        assertEquals(
            listOf(UserDictEntry("さくら", "さくら", UserPos.PERSON)),
            reloaded.entriesWithPos("さくら"),
        )
    }

    @Test
    fun `既定の品詞は TSV に列を出さず 変えた品詞だけ 3 列目に出る`() {
        ud.add("かえる", "変える")
        assertEquals("既定の品詞は 2 列のまま", "かえる\t変える\n", ud.exportTsv())

        ud.setPos("かえる", "変える", UserPos.PLACE)
        assertEquals("かえる\t変える\tplace\n", ud.exportTsv())
    }

    @Test
    fun `2 列の TSV は既定の品詞で 3 列の TSV は品詞つきで読み込む`() {
        val added = ud.importTsv("かえる\t変える\nさくら\t桜\tperson\n")

        assertEquals(2, added)
        assertEquals(UserPos.DEFAULT, ud.entriesWithPos("かえる").single().pos)
        assertEquals(UserPos.PERSON, ud.entriesWithPos("さくら").single().pos)
    }

    @Test
    fun `品詞の優先順で並べ 固有名詞系とそれ以外を分ける`() {
        ud.add("さくら", "さくら")                 // 名詞（後から登録したので登録順では先頭）
        ud.add("さくら", "佐倉", UserPos.PLACE)    // 地名
        ud.add("さくら", "サクラ", UserPos.OTHER)  // その他

        assertEquals("登録順は新しいものが先頭", listOf("サクラ", "佐倉", "さくら"), ud.entries("さくら"))
        assertEquals(
            "品詞の優先順（地名 → 名詞 → その他）",
            listOf("佐倉", "さくら", "サクラ"),
            ud.entriesByPos("さくら").map { it.surface },
        )
        assertEquals(listOf("佐倉"), ud.properEntries("さくら"))
        assertEquals(listOf("サクラ", "さくら"), ud.contextualEntries("さくら"))
    }

    @Test
    fun `同じ表記を登録し直すと品詞だけ更新され 二重登録しない`() {
        ud.add("さくら", "佐倉")
        ud.add("さくら", "佐倉", UserPos.PLACE)

        assertEquals(1, ud.size)
        assertEquals(UserPos.PLACE, ud.entriesWithPos("さくら").single().pos)
    }

    @Test
    fun `個別削除はその 1 語だけを消す`() {
        ud.add("さくら", "佐倉")
        ud.add("さくら", "さくら")

        ud.remove("さくら", "佐倉")

        assertEquals(listOf("さくら"), ud.entries("さくら"))
        assertEquals(1, ud.size)
    }

    /** 保存済みの内容を読み直すため、プロセス内キャッシュを捨てる。 */
    private fun resetCache() {
        val field = UserDictionary::class.java.getDeclaredField("cached")
        field.isAccessible = true
        field.set(null, null)
    }
}
