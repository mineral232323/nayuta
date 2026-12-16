package com.nayuta.ime.converter.dict

import android.content.Context
import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.NayutaRustBridge
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * [UserDictionary] が `SharedPreferences` ではなく Rust の `user_dict.tsv` を持つこと。
 *
 * `docs/rust-unification.md` §5.2 の「品詞付きユーザー辞書」を Kotlin 側から
 * 触ったときの見え方（登録順・品詞・TSV 互換）を検証する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class UserDictionaryRustTest {

    private val context: Context get() = RuntimeEnvironment.getApplication()
    private lateinit var bridge: FakeRustBridge
    private lateinit var dictionary: UserDictionary

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        UserDictionary.resetForTest()
        dictionary = UserDictionary.get(context)
        dictionary.clear()
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        UserDictionary.resetForTest()
    }

    @Test
    fun `登録すると読みから引ける`() {
        dictionary.add("さくら", "佐倉", UserPos.PLACE)

        assertEquals(1, dictionary.size)
        assertEquals(listOf("佐倉"), dictionary.entries("さくら"))
        assertEquals(listOf("佐倉"), dictionary.properEntries("さくら"))
        assertTrue(dictionary.contextualEntries("さくら").isEmpty())
    }

    @Test
    fun `新しい登録が先頭に来る`() {
        dictionary.add("とうきょう", "東京")
        dictionary.add("とうきょう", "東京都")

        assertEquals(listOf("東京都", "東京"), dictionary.entries("とうきょう"))
    }

    @Test
    fun `同じ表記は品詞だけ更新する`() {
        dictionary.add("さくら", "佐倉", UserPos.NOUN)
        dictionary.add("さくら", "佐倉", UserPos.PERSON)

        assertEquals(1, dictionary.size)
        assertEquals(UserPos.PERSON, dictionary.entriesWithPos("さくら").single().pos)
    }

    @Test
    fun `品詞を変えて削除できる`() {
        dictionary.add("さくら", "佐倉", UserPos.NOUN)

        dictionary.setPos("さくら", "佐倉", UserPos.PROPER_NOUN)
        assertEquals(UserPos.PROPER_NOUN, dictionary.entriesWithPos("さくら").single().pos)

        dictionary.remove("さくら", "佐倉")
        assertEquals(0, dictionary.size)
        assertTrue(dictionary.entries("さくら").isEmpty())
    }

    @Test
    fun `TSV は 2 列と 3 列の両方を読み書きできる`() {
        assertEquals(2, dictionary.importTsv("さくら\t佐倉\tplace\nてすと\tテスト\n"))

        // 既定の品詞（名詞）は 3 列目を省くので、旧バージョンの TSV と互換。
        val tsv = dictionary.exportTsv()
        assertTrue(tsv.contains("てすと\tテスト"))
        assertTrue(!tsv.contains("てすと\tテスト\tnoun"))
        assertTrue(tsv.contains("さくら\t佐倉\tplace"))
    }

    @Test
    fun `全件は読み順で返る`() {
        dictionary.add("ん", "ン")
        dictionary.add("あ", "亜")

        assertEquals(listOf("あ", "ん"), dictionary.allEntries().map { it.reading })
    }

    @Test
    fun `全削除できる`() {
        dictionary.add("さくら", "佐倉")
        dictionary.clear()

        assertEquals(0, dictionary.size)
        assertTrue(dictionary.allEntries().isEmpty())
    }

    @Test
    fun `品詞は既定で名詞`() {
        dictionary.add("てすと", "テスト")

        assertEquals(UserPos.DEFAULT, dictionary.entriesWithPos("てすと").single().pos)
        assertEquals(
            listOf(
                UserPos.PROPER_NOUN,
                UserPos.PERSON,
                UserPos.PLACE,
                UserPos.NOUN,
                UserPos.OTHER,
            ),
            UserPos.entries.toList(),
        )
        assertEquals(UserPos.PERSON, UserPos.PROPER_NOUN.next())
        assertEquals(UserPos.PROPER_NOUN, UserPos.ofId("proper"))
        assertEquals(UserPos.NOUN, UserPos.ofId("unknown"))
        assertEquals(UserPos.NOUN, UserPos.ofId(null))
    }
}
