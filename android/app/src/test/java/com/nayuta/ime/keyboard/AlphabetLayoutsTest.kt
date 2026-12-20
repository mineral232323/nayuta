package com.nayuta.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 英字 QWERTY・記号 2 ページ・英字 12 キーの配列仕様（[02-layouts-and-symbols]）の回帰テスト。
 *
 * [KeyboardLayouts] は Android に依存しない純粋な表なので、Robolectric を使わずに検証する。
 */
class AlphabetLayoutsTest {

    private val delta = 1e-4f

    /** 各行の幅合計（QWERTY は全行 10.0 に揃える）。 */
    private fun rowTotal(row: KeyboardRow): Double =
        row.keys.sumOf { it.widthWeight.toDouble() }

    private fun assertAllRowsAreTen(layout: KeyboardLayout, name: String) {
        assertTrue("$name にキー行が無い", layout.rows.isNotEmpty())
        layout.rows.forEachIndexed { index, row ->
            assertEquals(
                "$name の $index 行目の幅合計が 10.0 でない",
                10.0,
                rowTotal(row),
                delta.toDouble(),
            )
        }
    }

    private fun KeyboardLayout.allKeys(): List<KeySpec> = rows.flatMap { it.keys }

    private fun KeyboardLayout.flick(label: String): FlickKey =
        allKeys().filterIsInstance<FlickKey>().first { it.label == label }

    private fun KeyboardLayout.function(label: String): FunctionKey =
        allKeys().filterIsInstance<FunctionKey>().first { it.label == label }

    // ---- 1. QWERTY の行幅 ----

    @Test
    fun `qwerty は数字行の有無と入力欄によらず全行 10 幅`() {
        val contexts = listOf(
            EditorContext(),
            EditorContext(fieldKind = EditorFieldKind.EMAIL),
            EditorContext(fieldKind = EditorFieldKind.URI),
            EditorContext(fieldKind = EditorFieldKind.PASSWORD),
            EditorContext(fieldKind = EditorFieldKind.NUMBER),
        )
        for (context in contexts) {
            assertAllRowsAreTen(
                KeyboardLayouts.alphabet(numberRow = true, editorContext = context),
                "数字行 ON / ${context.fieldKind}",
            )
            assertAllRowsAreTen(
                KeyboardLayouts.alphabet(numberRow = false, editorContext = context),
                "数字行 OFF / ${context.fieldKind}",
            )
        }
    }

    @Test
    fun `qwerty の下段は指定どおりのキー並び`() {
        val text = KeyboardLayouts.alphabet()
        val labels = text.rows.last().keys.map { it.label }
        assertEquals(listOf("あa", "123", ",", "◀", "Space", "▶", ".", "✓"), labels)

        val email = KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.EMAIL))
        assertEquals(
            listOf("あa", "123", "@", "◀", "Space", "▶", ".", "✓"),
            email.rows.last().keys.map { it.label },
        )

        val uri = KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.URI))
        assertEquals(
            listOf("あa", "123", "/", "◀", "Space", "▶", ".", "✓"),
            uri.rows.last().keys.map { it.label },
        )

        // スペースはカーソルキーぶん縮むが、文字キーよりは広い・スワイプ対応・Enter はアクセント
        val space = text.rows.last().keys.filterIsInstance<FunctionKey>().first { it.action == KeyAction.SPACE }
        assertEquals("Space", space.label)
        assertEquals(2.2f, space.widthWeight, delta)
        assertTrue(space.supportsHorizontalSwipe)
        assertEquals(KeyVisualStyle.NORMAL, space.visualStyle)

        val delete = text.rows[3].keys.filterIsInstance<FunctionKey>().first { it.action == KeyAction.DELETE }
        assertTrue(delete.supportsSwipeDelete)
        assertEquals(KeyVisualStyle.FUNCTION, delete.visualStyle)
    }

    @Test
    fun `最下段のカーソルキーはスペースを挟んで左右に動かす`() {
        val layouts = listOf(
            KeyboardLayouts.alphabet(),
            KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.EMAIL)),
            KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.URI)),
            KeyboardLayouts.alphabet(arrangement = AlphabetArrangement.DVORAK),
            KeyboardLayouts.symbolPage1(),
            KeyboardLayouts.symbolPage2(),
            KeyboardLayouts.forMode(KeyboardMode.KANA, kanaArrangement = KanaArrangement.QWERTY),
        )
        for (layout in layouts) {
            val row = layout.rows.last()
            val spaceIndex = row.keys.indexOfFirst { it is FunctionKey && it.action == KeyAction.SPACE }
            assertTrue("スペースが無い: ${row.keys.map { it.label }}", spaceIndex > 0)
            val left = row.keys[spaceIndex - 1] as FunctionKey
            val right = row.keys[spaceIndex + 1] as FunctionKey
            assertEquals(KeyAction.CURSOR_LEFT, left.action)
            assertEquals("◀", left.label)
            assertEquals(KeyAction.CURSOR_RIGHT, right.action)
            assertEquals("▶", right.label)
            // タップだけの機能キー（QWERTY はフリック方向を扱わない）
            assertTrue(left.flickActions.isEmpty())
            assertTrue(right.flickActions.isEmpty())
            assertEquals(
                "左右のカーソルキーの幅が揃っている",
                left.widthWeight,
                right.widthWeight,
                delta,
            )
        }
    }

    @Test
    fun `英字と記号ページは qwerty 入力方式`() {
        assertEquals(InputBehavior.QWERTY, KeyboardLayouts.alphabet().inputBehavior)
        assertEquals(InputBehavior.QWERTY, KeyboardLayouts.symbolPage1().inputBehavior)
        assertEquals(InputBehavior.QWERTY, KeyboardLayouts.symbolPage2().inputBehavior)
    }

    // ---- 2. 記号ページの行幅 ----

    @Test
    fun `記号 1 ページ目と 2 ページ目の全行が 10 幅`() {
        assertAllRowsAreTen(KeyboardLayouts.symbolPage1(), "記号 1")
        assertAllRowsAreTen(KeyboardLayouts.symbolPage2(), "記号 2")
    }

    @Test
    fun `記号 1 ページ目の 2 段目は長押しで代替記号を出す`() {
        val page1 = KeyboardLayouts.symbolPage1()

        fun keyOf(label: String): FlickKey =
            page1.rows[1].keys.filterIsInstance<FlickKey>().first { it.label == label }

        assertEquals(listOf("¥", "€", "£", "¢"), keyOf("$").longPressPopup)
        assertEquals(listOf("_", "~", "—"), keyOf("-").longPressPopup)
        assertEquals(
            listOf("[", "{", "<", "「", "『", "【", "《", "〔"),
            keyOf("(").longPressPopup,
        )
        assertEquals(
            listOf("]", "}", ">", "」", "』", "】", "》", "〕"),
            keyOf(")").longPressPopup,
        )

        // 2 段目の並び順と通常キーの出力は変えない
        assertEquals(
            listOf("@", "#", "$", "_", "&", "-", "+", "(", ")", "/"),
            page1.rows[1].keys.map { it.label },
        )
        page1.rows[1].keys.filterIsInstance<FlickKey>().forEach { key ->
            assertEquals(key.label, key.center)
        }
    }

    @Test
    fun `記号 2 ページ目の括弧キーはタップと長押しで日本語の括弧を出す`() {
        val page2 = KeyboardLayouts.symbolPage2()
        val key = page2.allKeys().filterIsInstance<FlickKey>().first { it.center == "「" }

        assertEquals("「」", key.label)
        // 記号ページ（QWERTY）はフリック方向を扱わないので、方向は持たせない。
        assertEquals(null, key.up)
        assertEquals(null, key.right)
        assertEquals(null, key.left)
        assertEquals(null, key.down)
        assertEquals(listOf("」", "『", "』", "【", "】", "〈", "〉"), key.longPressPopup)
    }

    @Test
    fun `記号 1 と 2 ページで日本語の括弧 10 種をすべて出せる`() {
        val produced = mutableSetOf<String>()
        for (layout in listOf(KeyboardLayouts.symbolPage1(), KeyboardLayouts.symbolPage2())) {
            for (key in layout.allKeys().filterIsInstance<FlickKey>()) {
                produced.add(key.center)
                listOfNotNull(key.up, key.right, key.left, key.down).forEach { produced.add(it) }
                produced.addAll(key.longPressPopup)
            }
        }

        "「」『』【】〈〉《》〔〕".forEach { bracket ->
            assertTrue("括弧 '$bracket' を入力できない", produced.contains(bracket.toString()))
        }
    }

    @Test
    fun `記号ページの下段は英字と同位相`() {
        val alphabet = KeyboardLayouts.alphabet().rows.last().keys.map { it.widthWeight }
        val page1 = KeyboardLayouts.symbolPage1().rows.last().keys.map { it.widthWeight }
        val page2 = KeyboardLayouts.symbolPage2().rows.last().keys.map { it.widthWeight }
        assertEquals(alphabet, page1)
        assertEquals(alphabet, page2)
        assertEquals("あa", KeyboardLayouts.symbolPage1().rows.last().keys[0].label)
        assertEquals("ABC", KeyboardLayouts.symbolPage1().rows.last().keys[1].label)
    }

    // ---- 3. 印刷可能 ASCII 記号の網羅性 ----

    @Test
    fun `記号 1 と 2 ページで印刷可能 ascii 記号 32 種をすべて出せる`() {
        val printableSymbols = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        assertEquals(32, printableSymbols.length)

        val produced = mutableSetOf<String>()
        for (layout in listOf(KeyboardLayouts.symbolPage1(), KeyboardLayouts.symbolPage2())) {
            for (key in layout.allKeys()) {
                when (key) {
                    is FlickKey -> {
                        produced.add(key.center)
                        listOfNotNull(key.up, key.right, key.left, key.down).forEach { produced.add(it) }
                        produced.addAll(key.longPressPopup)
                    }

                    is FunctionKey, is SpacerKey -> Unit
                }
            }
        }

        printableSymbols.forEach { symbol ->
            assertTrue("記号 '$symbol' を入力できない", produced.contains(symbol.toString()))
        }
    }

    // ---- 4. Shift の 3 状態 ----

    @Test
    fun `shift の 3 状態でラベルと出力が変わる`() {
        val off = KeyboardLayouts.alphabet(shiftState = ShiftState.OFF)
        assertEquals("a", off.flick("a").center)
        assertNull(off.flick("a").up)
        val offShift = off.allKeys().filterIsInstance<FunctionKey>().first { it.action == KeyAction.SHIFT }
        assertEquals("⇧", offShift.label)
        assertEquals(KeyVisualStyle.FUNCTION, offShift.visualStyle)
        assertEquals(KeyAction.CAPS_LOCK, offShift.doubleTapAction)
        assertEquals(ShiftState.OFF, off.shiftState)

        val on = KeyboardLayouts.alphabet(shiftState = ShiftState.ON)
        assertEquals("A", on.flick("A").center)
        val onShift = on.allKeys().filterIsInstance<FunctionKey>().first { it.action == KeyAction.SHIFT }
        assertEquals("⬆", onShift.label)
        assertEquals(KeyVisualStyle.ACTIVE, onShift.visualStyle)
        assertEquals(ShiftState.ON, on.shiftState)
        // 2〜3 段目も大文字になる
        assertTrue(on.allKeys().filterIsInstance<FlickKey>().any { it.label == "Z" })
        assertTrue(on.allKeys().filterIsInstance<FlickKey>().none { it.label == "z" })

        val caps = KeyboardLayouts.alphabet(shiftState = ShiftState.CAPS_LOCK)
        assertEquals("A", caps.flick("A").center)
        val capsShift = caps.allKeys().filterIsInstance<FunctionKey>().first { it.action == KeyAction.SHIFT }
        assertEquals("⇪", capsShift.label)
        assertEquals(KeyVisualStyle.LOCKED, capsShift.visualStyle)
        assertEquals(ShiftState.CAPS_LOCK, caps.shiftState)

        // 母音の長押しアクセントも大文字化される
        assertTrue(on.flick("E").longPressPopup.contains("É"))
        assertTrue(off.flick("e").longPressPopup.contains("é"))
    }

    @Test
    fun `既存の boolean オーバーロードは shift on と同じ結果`() {
        val legacy = KeyboardLayouts.alphabet(shift = true, numberRow = false)
        val full = KeyboardLayouts.alphabet(shiftState = ShiftState.ON, numberRow = false)
        assertEquals(full, legacy)
        assertEquals(
            KeyboardLayouts.alphabet(shiftState = ShiftState.OFF, numberRow = true),
            KeyboardLayouts.alphabet(shift = false, numberRow = true),
        )
    }

    // ---- 5. 数字行 OFF の長押しヒント ----

    @Test
    fun `数字行 off のときだけ q から p に数字ヒントが付く`() {
        val off = KeyboardLayouts.alphabet(numberRow = false)
        val expected = mapOf(
            'q' to "1", 'w' to "2", 'e' to "3", 'r' to "4", 't' to "5",
            'y' to "6", 'u' to "7", 'i' to "8", 'o' to "9", 'p' to "0",
        )
        expected.forEach { (letter, digit) ->
            val key = off.flick(letter.toString())
            assertEquals("$letter の長押しヒント", digit, key.longPressHint)
            assertEquals("$letter の長押し候補の先頭", digit, key.longPressPopup.first())
        }
        // 母音は数字の後ろにアクセントが並ぶ
        assertEquals(listOf("3", "é", "è", "ê", "ë"), off.flick("e").longPressPopup)

        val on = KeyboardLayouts.alphabet(numberRow = true)
        expected.forEach { (letter, digit) ->
            val key = on.flick(letter.toString())
            assertNull("$letter のヒントは数字行 ON では出さない", key.longPressHint)
            assertTrue("$letter の長押し候補に数字は入れない", !key.longPressPopup.contains(digit))
        }
        // 数字行 ON でも母音のアクセントは残る
        assertEquals(listOf("á", "à", "â", "ä", "æ", "ã", "å"), on.flick("a").longPressPopup)

        // 数字キー長押しで記号が出る
        assertEquals(listOf("$", "¥", "€", "£"), on.flick("4").longPressPopup)
        assertEquals(listOf("(", "[", "{", "<"), on.flick("9").longPressPopup)
    }

    @Test
    fun `2 から 3 段目の長押しアクセント`() {
        val layout = KeyboardLayouts.alphabet()
        assertEquals(listOf("á", "à", "â", "ä", "æ", "ã", "å"), layout.flick("a").longPressPopup)
        assertEquals(listOf("ß", "ś", "š"), layout.flick("s").longPressPopup)
        assertEquals(listOf("ç", "ć", "č"), layout.flick("c").longPressPopup)
        assertEquals(listOf("ñ", "ń"), layout.flick("n").longPressPopup)
    }

    // ---- 6. 入力欄別の下段キー ----

    @Test
    fun `メール欄と url 欄の専用キー`() {
        val email = KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.EMAIL))
        val at = email.flick("@")
        assertEquals(listOf("_", "-", "+", "."), at.longPressPopup)
        val emailPeriod = email.allKeys().filterIsInstance<FlickKey>().first { it.label == "." }
        assertEquals(".com", emailPeriod.longPressHint)
        assertTrue(emailPeriod.longPressPopup.contains(".com"))

        val uri = KeyboardLayouts.alphabet(editorContext = EditorContext(fieldKind = EditorFieldKind.URI))
        val slash = uri.flick("/")
        assertEquals(listOf(":", "?", "&", "=", "#", "_"), slash.longPressPopup)
        val uriPeriod = uri.allKeys().filterIsInstance<FlickKey>().first { it.label == "." }
        assertEquals(".com", uriPeriod.longPressHint)
        assertTrue(uriPeriod.longPressPopup.contains(".com"))

        // 通常のテキスト欄は ? と .com を出せる
        val text = KeyboardLayouts.alphabet()
        val period = text.allKeys().filterIsInstance<FlickKey>().first { it.label == "." }
        assertEquals("?", period.longPressHint)
        assertTrue(period.longPressPopup.contains(".com"))
    }

    // ---- 7. Enter の 6 種 ----

    @Test
    fun `enter は 6 種すべてでラベルとアクセント色が正しい`() {
        val expected = mapOf(
            EnterActionType.DONE to "✓",
            EnterActionType.NEWLINE to "↵",
            EnterActionType.SEARCH to "検索",
            EnterActionType.SEND to "送信",
            EnterActionType.GO to "移動",
            EnterActionType.NEXT to "次へ",
        )
        expected.forEach { (action, label) ->
            for (layout in listOf(
                KeyboardLayouts.alphabet(editorContext = EditorContext(enterAction = action)),
                KeyboardLayouts.symbolPage1(EditorContext(enterAction = action)),
                KeyboardLayouts.symbolPage2(EditorContext(enterAction = action)),
                KeyboardLayouts.alphabet(
                    editorContext = EditorContext(enterAction = action),
                    use12Key = true,
                ),
            )) {
                val enter = layout.allKeys().filterIsInstance<FunctionKey>().last { it.action == KeyAction.ENTER }
                assertEquals(label, enter.label)
                assertEquals(KeyVisualStyle.ACCENT, enter.visualStyle)
                assertEquals(action, layout.enterAction)
            }
        }
    }

    // ---- 8. 英字 12 キー ----

    @Test
    fun `英字 12 キーで a から z すべてを入力できる`() {
        val layout = KeyboardLayouts.alphabet(use12Key = true)
        assertEquals(InputBehavior.FLICK, layout.inputBehavior)
        assertEquals(4, layout.rows.size)

        val lower = mutableSetOf<String>()
        layout.allKeys().filterIsInstance<FlickKey>().forEach { key ->
            lower.add(key.center.lowercase())
            listOfNotNull(key.up, key.right, key.left, key.down).forEach { lower.add(it.lowercase()) }
        }
        ('a'..'z').forEach { c ->
            assertTrue("英字 $c を入力できない", lower.contains(c.toString()))
        }

        // Shift ON では英字が大文字になる
        val upperKeys = KeyboardLayouts.alphabet(shiftState = ShiftState.ON, use12Key = true)
            .allKeys().filterIsInstance<FlickKey>()
            .flatMap { key -> listOfNotNull(key.center, key.up, key.right, key.left, key.down) }
        ('A'..'Z').forEach { c ->
            assertTrue("大文字 $c を入力できない", upperKeys.contains(c.toString()))
        }

        // 数字・記号キーのフリック割り当て（ラベルは ".,@"、中央が @）
        val punct = layout.allKeys().filterIsInstance<FlickKey>().first { it.center == "@" }
        assertEquals("@", punct.center)
        assertEquals(".", punct.left)
        assertEquals("/", punct.up)
        assertEquals("-", punct.right)
        assertEquals("_", punct.down)
    }

    @Test
    fun `英字 12 キーの補助列と Shift`() {
        val layout = KeyboardLayouts.alphabet(use12Key = true)
        val shift = layout.allKeys().filterIsInstance<FunctionKey>().first { it.action == KeyAction.SHIFT }
        assertEquals("⇧", shift.label)
        assertEquals(KeyAction.CAPS_LOCK, shift.doubleTapAction)
        assertEquals(1f, shift.widthWeight, delta)

        val capsLayout = KeyboardLayouts.alphabet(shiftState = ShiftState.CAPS_LOCK, use12Key = true)
        val capsShift = capsLayout.allKeys().filterIsInstance<FunctionKey>().first { it.action == KeyAction.SHIFT }
        assertEquals("⇪", capsShift.label)
        assertEquals(KeyVisualStyle.LOCKED, capsShift.visualStyle)

        // かなと同じ 5 列構成で、左右の補助列は 0.72
        layout.rows.forEach { row -> assertEquals(5, row.keys.size) }
        assertEquals(0.72f, layout.rows[0].keys[0].widthWeight, delta)
        assertEquals(0.72f, layout.rows[0].keys[4].widthWeight, delta)
    }

    @Test
    fun `英字 12 キーのグループラベルは shift 状態に追従する`() {
        val lower = KeyboardLayouts.alphabet(use12Key = true)
        val lowerLabels = lower.allKeys().filterIsInstance<FlickKey>().map { it.label }
        listOf("abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz").forEach { label ->
            assertTrue("小文字ラベル $label が無い", lowerLabels.contains(label))
        }
        assertTrue(lowerLabels.none { it == "ABC" })

        for (shiftState in listOf(ShiftState.ON, ShiftState.CAPS_LOCK)) {
            val shifted = KeyboardLayouts.alphabet(shiftState = shiftState, use12Key = true)
            val upperLabels = shifted.allKeys().filterIsInstance<FlickKey>().map { it.label }
            listOf("ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ").forEach { label ->
                assertTrue("$shiftState で大文字ラベル $label が無い", upperLabels.contains(label))
            }
            assertTrue(upperLabels.none { it == "abc" })
        }
    }

    // ---- 9. 既存かな配列の不変性 ----

    @Test
    fun `かな 12 キー配列は変更されていない`() {
        val kana = KeyboardLayouts.forMode(KeyboardMode.KANA)
        assertEquals(InputBehavior.FLICK, kana.inputBehavior)
        assertEquals(
            listOf(
                listOf("1@", "あ", "か", "さ", "⌫"),
                listOf("◀", "た", "な", "は", "▶"),
                listOf("数字", "ま", "や", "ら", "空白"),
                listOf("あa", "小゛", "わ", "、。", "✓"),
            ),
            kana.rows.map { row -> row.keys.map { it.label } },
        )
        assertEquals(
            listOf(0.72f, 1f, 1f, 1f, 0.72f),
            kana.rows[0].keys.map { it.widthWeight },
        )

        val wa = kana.rows.flatMap { it.keys }.filterIsInstance<FlickKey>().first { it.label == "わ" }
        assertEquals("を", wa.output(FlickDirection.LEFT))
        assertNotNull(wa.output(FlickDirection.UP))
        assertEquals("ん", wa.output(FlickDirection.UP))
        assertEquals("ー", wa.output(FlickDirection.RIGHT))
        // #36: 下フリックは Gboard と同じく波ダッシュ
        assertEquals("〜", wa.output(FlickDirection.DOWN))
    }

    @Test
    fun `かな入力の配列は flick qwerty dvorak を切り替えられる`() {
        // 既定はフリックのまま（かな 12 キー）
        assertEquals(
            KeyboardLayouts.forMode(KeyboardMode.KANA),
            KeyboardLayouts.forMode(KeyboardMode.KANA, kanaArrangement = KanaArrangement.FLICK),
        )

        // かな QWERTY は英字配列をかなページとして描く
        val qwerty = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            numberRow = false,
            kanaArrangement = KanaArrangement.QWERTY,
        )
        assertEquals(InputBehavior.QWERTY, qwerty.inputBehavior)
        assertEquals(listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p"), qwerty.rows[0].keys.map { it.label })
        // 下段はかな用のモードキー（あa）とスペース（＝変換。未確定なしは「日本語」）
        val bottom = qwerty.rows.last().keys.map { it.label }
        assertTrue(bottom.contains("あa"))
        assertTrue(bottom.contains("日本語"))
        assertTrue("かな QWERTY でもカーソルキーが要る", bottom.containsAll(listOf("◀", "▶")))

        // かな Dvorak は Dvorak の並び
        val dvorak = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            numberRow = false,
            kanaArrangement = KanaArrangement.DVORAK,
        )
        assertEquals(InputBehavior.QWERTY, dvorak.inputBehavior)
        assertTrue(dvorak.rows.first().keys.map { it.label }.contains("'"))

        // 英字ページは英字配列の設定だけで決まる（かな配列の影響を受けない）
        assertEquals(
            KeyboardLayouts.forMode(KeyboardMode.ALPHABET),
            KeyboardLayouts.forMode(
                mode = KeyboardMode.ALPHABET,
                kanaArrangement = KanaArrangement.DVORAK,
            ),
        )
    }

    @Test
    fun `未確定があるときは 変換 と 確定 を出す`() {
        val idle = KeyboardLayouts.forMode(KeyboardMode.KANA, isComposing = false)
        val composing = KeyboardLayouts.forMode(KeyboardMode.KANA, isComposing = true)

        fun FunctionKey.of(layout: KeyboardLayout, action: KeyAction): FunctionKey =
            layout.allKeys().filterIsInstance<FunctionKey>().first { it.action == action }

        // 変換 / 空白（SPACE）キーと Enter キーが状態で切り替わる
        val idleSpace = idle.rows[2].keys.last() as FunctionKey
        assertEquals("空白", idleSpace.label)
        assertEquals(KeyVisualStyle.NORMAL, idleSpace.visualStyle)
        val composingSpace = composing.rows[2].keys.last() as FunctionKey
        assertEquals("変換", composingSpace.label)
        assertEquals(KeyVisualStyle.FUNCTION, composingSpace.visualStyle)

        val idleEnter = idle.rows[3].keys.last() as FunctionKey
        assertEquals("✓", idleEnter.label)
        assertEquals(KeyVisualStyle.ACCENT, idleEnter.visualStyle)
        val composingEnter = composing.rows[3].keys.last() as FunctionKey
        assertEquals("確定", composingEnter.label)
        assertEquals(KeyVisualStyle.ACCENT, composingEnter.visualStyle)

        // 入力欄の用途（検索・送信など）は確定後だけ出る
        val search = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            editorContext = EditorContext(enterAction = EnterActionType.SEARCH),
        )
        assertEquals("検索", (search.rows[3].keys.last() as FunctionKey).label)
        val searchComposing = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            editorContext = EditorContext(enterAction = EnterActionType.SEARCH),
            isComposing = true,
        )
        assertEquals("確定", (searchComposing.rows[3].keys.last() as FunctionKey).label)

        // かなローマ字ページのスペースも未確定で「変換」になる
        val kanaQwerty = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            kanaArrangement = KanaArrangement.QWERTY,
            isComposing = true,
        )
        assertTrue(kanaQwerty.rows.last().keys.map { it.label }.contains("変換"))

        // 数字テンキーの Enter も同じ規則
        val number = KeyboardLayouts.forMode(KeyboardMode.NUMBER, isComposing = true)
        assertEquals("確定", (number.rows.last().keys.last() as FunctionKey).label)
    }

    @Test
    fun `かな qwerty はホーム行の右端に長音キーを置く`() {
        val kana = KeyboardLayouts.forMode(
            mode = KeyboardMode.KANA,
            numberRow = false,
            kanaArrangement = KanaArrangement.QWERTY,
        )
        assertAllRowsAreTen(kana, "かな QWERTY")

        // 余白は左だけにして、右端を ー に使う
        assertEquals(
            listOf("", "a", "s", "d", "f", "g", "h", "j", "k", "l", "ー"),
            kana.rows[1].keys.map { it.label },
        )
        val longVowel = kana.rows[1].keys.last() as FlickKey
        assertEquals("ー", longVowel.center)
        assertEquals(listOf("〜", "…"), longVowel.longPressPopup)
        // ー のぶんだけ英字を詰める（行の合計は 10.0 のまま）
        assertEquals(
            listOf(0.95f),
            kana.rows[1].keys.filterIsInstance<FlickKey>().map { it.widthWeight }.distinct(),
        )

        // 英字ページには出さない（ローマ字かな入力のときだけのキー）
        val alphabet = KeyboardLayouts.alphabet(numberRow = false)
        assertTrue(
            "英字ページに ー を出さない（実際: ${alphabet.allKeys().map { it.label }}）",
            alphabet.allKeys().filterIsInstance<FlickKey>().none { it.label == "ー" },
        )
    }

    @Test
    fun `forMode は入力欄とシフトを反映し 12 キーへ切り替えられる`() {
        val alphabet = KeyboardLayouts.forMode(KeyboardMode.ALPHABET)
        assertEquals(InputBehavior.QWERTY, alphabet.inputBehavior)

        val twelve = KeyboardLayouts.forMode(KeyboardMode.ALPHABET, use12KeyAlphabet = true)
        assertEquals(InputBehavior.FLICK, twelve.inputBehavior)

        val email = KeyboardLayouts.forMode(
            mode = KeyboardMode.ALPHABET,
            editorContext = EditorContext(fieldKind = EditorFieldKind.EMAIL),
        )
        assertTrue(email.allKeys().filterIsInstance<FlickKey>().any { it.label == "@" })

        // 記号 2 ページ目は 1 ページ目と別物
        val page1 = KeyboardLayouts.forMode(KeyboardMode.SYMBOL)
        val page2 = KeyboardLayouts.forMode(KeyboardMode.SYMBOL_2)
        assertTrue(page1.rows.first().keys.map { it.label }.contains("1"))
        assertTrue(page2.rows.first().keys.map { it.label }.contains("~"))
    }

    // ---- 10. Dvorak 配列（issue #27） ----

    @Test
    fun `dvorak は全行 10 幅で 26 文字と記号 4 つを出せる`() {
        for (numberRow in listOf(true, false)) {
            assertAllRowsAreTen(
                KeyboardLayouts.alphabet(arrangement = AlphabetArrangement.DVORAK, numberRow = numberRow),
                "Dvorak 数字行 ${if (numberRow) "ON" else "OFF"}",
            )
        }

        val layout = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
        )
        assertEquals(InputBehavior.QWERTY, layout.inputBehavior)
        assertEquals(4, layout.rows.size)

        val produced = layout.allKeys().filterIsInstance<FlickKey>()
            .map { it.center }
            .toSet()
        for (c in 'a'..'z') {
            assertTrue("Dvorak で英字 $c を入力できない", produced.contains(c.toString()))
        }
        // 記号は Dvorak の英字面にそのまま置く
        listOf("'", ",", ".").forEach { symbol ->
            assertTrue("Dvorak で記号 $symbol を入力できない", produced.contains(symbol))
        }
        // `;` は 3 段目から外したので記号ページから入れる
        assertFalse("`;` は英字面に出さない", produced.contains(";"))
        val symbolPage = KeyboardLayouts.symbolPage1()
        assertTrue(
            "記号ページに `;` が無い",
            symbolPage.allKeys().filterIsInstance<FlickKey>().any { it.center == ";" },
        )
    }

    @Test
    fun `dvorak の各行は正しい並び`() {
        val dvorak = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
        )
        val labels = dvorak.rows.map { row -> row.keys.map { it.label } }
        assertEquals("',.pyfgcrl".map { it.toString() }, labels[0])
        assertEquals("aoeuidhtns".map { it.toString() }, labels[1])
        // 3 段目は Gboard の Dvorak と同じ 7 キー（q と z は最下段へ）
        assertEquals(
            listOf("⇧") + "jkxbmwv".map { it.toString() } + listOf("⌫"),
            labels[2],
        )
        // 4 段目はスペースの左右に q と z（カーソルキーはスペースを挟む）
        assertEquals(listOf("あa", "123", "q", "◀", "Space", "▶", "z", "✓"), labels[3])

        // メール / URL 欄では QWERTY と同じ専用キーを出しつつ q / z を残す
        val email = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
            editorContext = EditorContext(fieldKind = EditorFieldKind.EMAIL),
        )
        assertEquals(
            listOf("あa", "123", "q", "◀", "Space", "▶", "@", "z", "✓"),
            email.rows.last().keys.map { it.label },
        )
        val uri = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
            editorContext = EditorContext(fieldKind = EditorFieldKind.URI),
        )
        assertEquals(
            listOf("あa", "123", "q", "◀", "Space", "▶", "/", "z", "✓"),
            uri.rows.last().keys.map { it.label },
        )

        // QWERTY と Dvorak で英字キーの出力が違う（配列が本当に差し替わっている）
        val qwerty = KeyboardLayouts.alphabet(numberRow = false)
        assertTrue(qwerty.allKeys().filterIsInstance<FlickKey>().any { it.center == "q" })
        assertTrue(dvorak.allKeys().filterIsInstance<FlickKey>().any { it.center == "'" })
    }

    @Test
    fun `dvorak も shift で大文字になりアクセントが残る`() {
        val upper = KeyboardLayouts.alphabet(
            shiftState = ShiftState.ON,
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
        )
        val letters = upper.allKeys().filterIsInstance<FlickKey>().map { it.label }
        for (c in 'A'..'Z') {
            assertTrue("Dvorak の大文字 $c が無い", letters.contains(c.toString()))
        }
        val a = upper.allKeys().filterIsInstance<FlickKey>().first { it.label == "A" }
        assertTrue(a.longPressPopup.contains("Á"))
    }

    @Test
    fun `dvorak の数字行 off ヒントは打った指の位置に付く`() {
        val layout = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = false,
        )
        // 1 段目の左から 4 文字目（QWERTY の r）に 4
        val letters = layout.rows.first().keys.filterIsInstance<FlickKey>()
        assertEquals("p", letters[3].label)
        assertEquals("4", letters[3].longPressHint)
        // 記号キーにはヒントを振らない
        assertNull(letters[0].longPressHint)
        assertEquals("5", letters[4].longPressHint)
        // 最下段へ移した q と z は数字行 OFF でもヒントを持たない（指の位置が変わるため）
        val bottom = layout.rows.last().keys.filterIsInstance<FlickKey>().map { it.label }
        assertEquals(listOf("q", "z"), bottom)

        val withRow = KeyboardLayouts.alphabet(
            arrangement = AlphabetArrangement.DVORAK,
            numberRow = true,
        )
        assertTrue(
            withRow.rows.first().keys.filterIsInstance<FlickKey>().all { it.longPressHint == null },
        )
    }

    @Test
    fun `forMode でも dvorak を選べる`() {
        val dvorak = KeyboardLayouts.forMode(
            mode = KeyboardMode.ALPHABET,
            numberRow = false,
            arrangement = AlphabetArrangement.DVORAK,
        )
        assertTrue(dvorak.rows.first().keys.map { it.label }.contains("'"))

        val twelve = KeyboardLayouts.forMode(
            mode = KeyboardMode.ALPHABET,
            arrangement = AlphabetArrangement.TWELVE_KEY,
        )
        assertEquals(InputBehavior.FLICK, twelve.inputBehavior)

        // 既定は QWERTY のまま
        assertEquals(
            KeyboardLayouts.alphabet(),
            KeyboardLayouts.forMode(KeyboardMode.ALPHABET),
        )
    }
}
