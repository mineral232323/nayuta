package com.nayuta.ime.settings

import android.content.DialogInterface
import android.content.Intent
import android.os.Bundle
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.Chip
import com.google.android.material.materialswitch.MaterialSwitch
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.SettingsActivity
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.converter.dict.UserPos
import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import com.nayuta.ime.update.UpdateNotifier
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.shadows.ShadowDialog
import org.robolectric.annotation.Config

/**
 * 設定画面（[SettingsActivity]）を、Rust の設定カタログ 6 カテゴリ構成で検証する。
 *
 * 画面はコードで組み立てていて id を持たないため、表示中の View を文言で探して確かめる。
 * 文言は Rust の `SettingsCatalog`（`.so` が無いときは同梱フォールバック）から来る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SettingsActivityTest {

    private lateinit var bridge: FakeRustBridge

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        NayutaSettings.resetForTest()
        UserDictionary.resetForTest()
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        // チュートリアルへの転送を避け、設定画面そのものを検証する。
        NayutaSettings.onboardingCompleted = true
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
        UserDictionary.resetForTest()
    }

    // ------------------------------------------------------------------
    // トップ画面
    // ------------------------------------------------------------------

    @Test
    fun homeShowsAllSixCategories() {
        val activity = launch()

        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())
        assertEquals("Nayuta 設定", toolbarTitle(activity))

        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            assertNotNull(
                "カテゴリ「${SettingsNavigation.titleOf(screen)}」が見つかりません",
                findTextView(activity, SettingsNavigation.titleOf(screen)),
            )
        }
    }

    @Test
    fun homeShowsCategorySummaries() {
        val activity = launch()

        // サマリは現在値から作られるので、既定値の文言が出ていること。
        assertNotNull(findAnyText(activity, "ライブ変換"))
        assertNotNull(findAnyText(activity, "高さ "))
        assertNotNull(findAnyText(activity, "予測候補"))
        assertNotNull(findAnyText(activity, "ユーザー辞書 0 語"))
        assertNotNull(findAnyText(activity, "その場で試打"))
        assertNotNull(findAnyText(activity, "v"))
    }

    @Test
    fun updateBannerHiddenWhenNoUpdate() {
        val activity = launch()

        // 既定（Idle）ではバナーを出さない。
        assertNull(findTextView(activity, "ダウンロード中…"))
        assertNull(findTextView(activity, "インストールの準備ができました"))
    }

    // ------------------------------------------------------------------
    // サブ画面への遷移とツールバー・戻る
    // ------------------------------------------------------------------

    @Test
    fun everySubScreenOpensAndReturnsToHome() {
        val activity = launch()

        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            activity.openScreenForTest(screen)
            assertEquals(screen, activity.currentScreenForTest())
            assertEquals(SettingsNavigation.titleOf(screen), toolbarTitle(activity))

            activity.onBackPressedDispatcher.onBackPressed()
            assertEquals(
                "戻る操作でトップへ戻りませんでした（${SettingsNavigation.titleOf(screen)}）",
                SettingsScreen.HOME,
                activity.currentScreenForTest(),
            )
            assertEquals("Nayuta 設定", toolbarTitle(activity))
        }
    }

    // ------------------------------------------------------------------
    // 変換・学習
    // ------------------------------------------------------------------

    @Test
    fun conversionScreenShowsEveryConversionSetting() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.CONVERSION)

        assertEquals("変換・学習", toolbarTitle(activity))

        // Rust カタログのタイトルがそのまま出る。
        assertNotNull(findTextView(activity, "ライブ変換"))
        assertNotNull(findTextView(activity, "ライブ変換の待機時間"))
        assertNotNull(findTextView(activity, "曖昧語を自動で選択"))
        assertNotNull(findTextView(activity, "ライブ変換時に曖昧語の候補を表示"))
        assertNotNull(findTextView(activity, "カタカナ語の英語変換"))
        assertNotNull(findTextView(activity, "表記文の補正"))
        assertNotNull(findTextView(activity, "修正した語を自動で辞書に登録"))
        assertNotNull(findTextView(activity, "登録語を先頭に固定"))
        assertNotNull(findTextView(activity, "自動パーソナライズ学習"))
        assertNotNull(findAnyText(activity, "ChoiceLearner"))
        assertNotNull(findAnyText(activity, "学習回数"))

        // 学習データの JSON エクスポート・インポート・リセット。
        findButton(activity, "学習データを書き出す")
        findButton(activity, "学習データを読み込む")
        findButton(activity, "学習データをリセット")
    }

    @Test
    fun liveAmbiguousCandidatesToggleIsOffByDefaultAndSaved() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.CONVERSION)

        val title = "ライブ変換時に曖昧語の候補を表示"
        val toggle = findSwitchFor(activity, title)
        assertFalse(toggle.isChecked)
        assertEquals(false, NayutaSettings.liveAmbiguousCandidatesEnabled)

        toggle.performClick()

        assertTrue(NayutaSettings.liveAmbiguousCandidatesEnabled)
        val stored = MiniJson.parseObject(
            NayutaRustBridge.backend().getConfigJson(NayutaRustBridge.handle()),
        )
        assertEquals(true, MiniJson.bool(stored["live_ambiguous_candidates"]))
    }

    // ------------------------------------------------------------------
    // 英字入力
    // ------------------------------------------------------------------

    @Test
    fun englishScreenShowsLayoutAndDictionaryEditor() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.ENGLISH)

        assertEquals("英字入力", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "英字配列"))
        assertNotNull(findTextView(activity, "数字行を表示"))
        assertNotNull(findTextView(activity, "自動で先頭を大文字に"))
        assertNotNull(findTextView(activity, "スペース 2 回でピリオド"))
        assertNotNull(findTextView(activity, "上部に記号バーを表示"))
        assertNotNull(findTextView(activity, "英単語予測・スペル補完"))
        assertNotNull(findTextView(activity, "カスタム英単語リスト"))
        findButton(activity, "保存")
    }

    @Test
    fun englishWordsEditorSavesToRust() {
        NayutaRustBridge.setEnglishWords("alpha\nbeta")
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.ENGLISH)

        // 現在の `en_words.txt` がそのまま欄に入っている。
        val field = requireNotNull(firstEditText(activity))
        assertEquals("alpha\nbeta", field.text?.toString())

        field.setText("alpha\ngamma\n# コメント")
        findButton(activity, "保存").performClick()

        val saved = NayutaRustBridge.englishWords()
        assertTrue(saved.contains("gamma"))
        assertTrue(saved.contains("alpha"))
    }

    // ------------------------------------------------------------------
    // キーボード・操作
    // ------------------------------------------------------------------

    @Test
    fun keyboardScreenShowsEveryKeyboardSetting() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.KEYBOARD)

        assertEquals("キーボード・操作", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "キーの高さ"))
        assertNotNull(findTextView(activity, "フリックの感度"))
        assertNotNull(findTextView(activity, "フリックガイド"))
        assertNotNull(findTextView(activity, "キー押下で振動"))
        assertNotNull(findTextView(activity, "スペースのスワイプでカーソル移動"))
        assertNotNull(findTextView(activity, "削除キーのスワイプで単語削除"))
        assertNotNull(findTextView(activity, "入力欄に応じて自動で切り替え"))
        assertNotNull(findTextView(activity, "外観テーマ"))
    }

    // ------------------------------------------------------------------
    // ユーザー辞書
    // ------------------------------------------------------------------

    @Test
    fun userDictScreenRegistersFiltersAndDeletesEntries() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT)

        assertEquals("ユーザー辞書", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "登録数: 0 語"))
        assertNotNull(findTextView(activity, "登録した語はありません"))

        // 品詞を選んで 1 語登録する。
        findChip(activity, "地名").performClick()
        findEditTextUnder(activity, "読み")?.setText("さくら")
        findEditTextUnder(activity, "表記")?.setText("佐倉")
        findButton(activity, "新規登録").performClick()
        shadowOf(Looper.getMainLooper()).idle()

        val dictionary = UserDictionary.get(RuntimeEnvironment.getApplication())
        assertEquals(1, dictionary.size)
        assertEquals(UserPos.PLACE, dictionary.entriesWithPos("さくら").single().pos)
        assertNotNull(findTextView(activity, "登録数: 1 語"))
        assertNotNull(findAnyText(activity, "さくら → 佐倉"))

        // 品詞バッジを押すと次の品詞へ切り替わる（地名 → 名詞）。
        findChipInEntryRow(activity, "さくら → 佐倉", "地名").performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals(UserPos.NOUN, dictionary.entriesWithPos("さくら").single().pos)

        // 絞り込みは読み・表記の部分一致。
        findEditTextUnder(activity, "絞り込み")?.setText("該当なし")
        shadowOf(Looper.getMainLooper()).idle()
        assertNotNull(findTextView(activity, "絞り込みに一致する語はありません"))

        findEditTextUnder(activity, "絞り込み")?.setText("さくら")
        shadowOf(Looper.getMainLooper()).idle()
        assertNotNull(findAnyText(activity, "さくら → 佐倉"))

        // 1 件だけ削除できる（全削除しない）。
        findButton(activity, "削除").performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals(0, dictionary.size)
        assertNotNull(findTextView(activity, "登録数: 0 語"))
    }

    @Test
    fun userDictScreenClearsEverythingAfterConfirmation() {
        val app = RuntimeEnvironment.getApplication()
        val dictionary = UserDictionary.get(app)
        dictionary.clear()
        dictionary.add("てすと", "テスト")

        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT)
        assertNotNull(findTextView(activity, "登録数: 1 語"))

        findButton(activity, "すべて削除").performClick()
        // 確認ダイアログが出ている間は消さない。
        assertEquals(1, dictionary.size)

        val dialog = ShadowDialog.getLatestDialog() as? AlertDialog
        assertNotNull(dialog)
        assertTrue(dialog!!.isShowing)
        dialog.getButton(DialogInterface.BUTTON_POSITIVE).performClick()
        // ダイアログのボタンは Handler 経由で呼ばれるので、メインルーパーを進める。
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(0, dictionary.size)
        assertNotNull(findTextView(activity, "登録数: 0 語"))
    }

    // ------------------------------------------------------------------
    // 試打スペース
    // ------------------------------------------------------------------

    @Test
    fun playgroundScreenHasInlineInputAndTools() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.PLAYGROUND)

        assertEquals("試打スペース", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "試打入力欄"))

        // 設定画面の中にそのまま試せる入力欄がある。
        val field = requireNotNull(firstEditText(activity))
        field.setText("きょうはいいてんき")
        assertEquals("きょうはいいてんき", field.text?.toString())

        findButton(activity, "入力を消す").performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals("", field.text?.toString())

        // 従来の全画面テスト入力とチュートリアルの導線も残す。
        findButton(activity, "テスト入力画面を全画面で開く")
        findButton(activity, "初回チュートリアルをもう一度見る")
    }

    // ------------------------------------------------------------------
    // ステータス・アップデート
    // ------------------------------------------------------------------

    @Test
    fun statusScreenShowsEngineStatusAndUpdateSettings() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.STATUS)

        assertEquals("ステータス・アップデート", toolbarTitle(activity))

        // エンジンの状態（`.so` が無いテストでは「利用できません」）。
        assertNotNull(findTextView(activity, "エンジンの状態"))
        assertNotNull(findTextView(activity, "利用できません（ネイティブ未読込）"))
        assertNotNull(findTextView(activity, "読み込み済みのモデル"))
        assertNotNull(findTextView(activity, "境界モデル なし ・ 表記補正 なし"))
        assertNotNull(findTextView(activity, "辞書語数"))
        assertNotNull(findTextView(activity, "0 語"))
        assertNotNull(findAnyText(activity, "学習の更新回数"))

        // バージョンと更新確認。
        assertNotNull(findTextView(activity, "現在のバージョン"))
        assertNotNull(findTextView(activity, "起動時に更新を確認"))
        assertNotNull(findTextView(activity, "プレリリースも対象にする"))
        findButton(activity, "今すぐ確認")
        findButton(activity, "リリースノート")

        // プライバシー説明。
        assertNotNull(findAnyText(activity, "入力内容は端末外に送信しません"))
    }

    @Test
    fun includePrereleasesToggleIsOnByDefaultAndSaved() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.STATUS)

        val toggle = findSwitchFor(activity, "プレリリースも対象にする")
        assertTrue(toggle.isChecked)
        assertEquals(true, NayutaSettings.includePrereleasesEnabled)

        toggle.performClick()

        assertFalse(NayutaSettings.includePrereleasesEnabled)
        val stored = MiniJson.parseObject(
            NayutaRustBridge.backend().getConfigJson(NayutaRustBridge.handle()),
        )
        assertEquals(false, MiniJson.bool(stored["include_prereleases"]))
    }

    @Test
    fun statusScreenOffersReleasesPageInsteadOfInAppInstall() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.STATUS)

        // 更新版はブラウザで入手する。アプリ内でのダウンロード・インストールは行わない。
        findButton(activity, "リリースノート")
        findButton(activity, "今すぐ確認")
        assertNull(findAnyText(activity, "インストール画面を開く"))
        assertNull(findAnyText(activity, "提供元不明のアプリ"))
    }

    // ------------------------------------------------------------------
    // 画面回転・通知ディープリンク
    // ------------------------------------------------------------------

    @Test
    fun keepsScreenAcrossRecreation() {
        val controller = Robolectric.buildActivity(SettingsActivity::class.java).create()
        val before = controller.get()
        before.openScreenForTest(SettingsScreen.ENGLISH)
        assertEquals(SettingsScreen.ENGLISH, before.currentScreenForTest())

        val state = Bundle()
        controller.saveInstanceState(state).destroy()

        val recreated = Robolectric.buildActivity(SettingsActivity::class.java)
            .create(state)
            .get()
        assertEquals(SettingsScreen.ENGLISH, recreated.currentScreenForTest())
        assertEquals(
            SettingsNavigation.titleOf(SettingsScreen.ENGLISH),
            toolbarTitle(recreated),
        )
    }

    @Test
    fun updateNotificationOpensStatusScreen() {
        // 初回チュートリアル未完了でも、通知タップなら設定画面を開く。
        NayutaSettings.onboardingCompleted = false
        val intent = Intent(RuntimeEnvironment.getApplication(), SettingsActivity::class.java)
            .putExtra(UpdateNotifier.EXTRA_OPEN_UPDATE, true)

        val activity = Robolectric.buildActivity(SettingsActivity::class.java, intent)
            .create()
            .get()

        assertEquals(SettingsScreen.STATUS, activity.currentScreenForTest())
        assertEquals("ステータス・アップデート", toolbarTitle(activity))
        assertNull(shadowOf(activity).nextStartedActivity)
        assertFalse(activity.isFinishing)
    }

    // ------------------------------------------------------------------
    // ヘルパー
    // ------------------------------------------------------------------

    /**
     * 設定画面を起動する。
     *
     * 戻るコールバックは ON_START で登録されるため、`create()` だけでは
     * 戻る操作を検証できない。`start()` まで進めてから返す。
     */
    private fun launch(): SettingsActivity =
        Robolectric.buildActivity(SettingsActivity::class.java).create().start().get()

    /** 表示中のツールバーのタイトル。 */
    private fun toolbarTitle(activity: SettingsActivity): String? =
        findToolbar(activity.window.decorView)?.title?.toString()

    private fun findToolbar(root: View): MaterialToolbar? {
        if (root is MaterialToolbar) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findToolbar(root.getChildAt(i))
                if (found != null) return found
            }
        }
        return null
    }

    /**
     * 表示中のボタンを文言で探す。
     *
     * 項目タイトル（`TextView`）とボタンのラベルが同じ文言になる画面があるため、
     * 文言だけでなく型も見て探す。
     */
    private fun findButton(activity: SettingsActivity, text: String): MaterialButton =
        findViewMatching(activity.window.decorView, text) { it is MaterialButton } as? MaterialButton
            ?: throw AssertionError("ボタン「$text」が見つかりません")

    /** 表示中のチップを文言で探す（品詞の選択・バッジ）。 */
    private fun findChip(activity: SettingsActivity, text: String): Chip =
        findViewMatching(activity.window.decorView, text) { it is Chip } as? Chip
            ?: throw AssertionError("チップ「$text」が見つかりません")

    /** 文言が一致し、[predicate] を満たす最初の表示中の View。 */
    private fun findViewMatching(
        root: View,
        text: String,
        predicate: (View) -> Boolean,
    ): View? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView && predicate(root) && root.text?.toString() == text) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findViewMatching(root.getChildAt(i), text, predicate)
                if (found != null) return found
            }
        }
        return null
    }

    /**
     * [label] の行にあるスイッチ。
     *
     * 行は「タイトル＋説明の縦並び」と `MaterialSwitch` を横に並べた構造なので、
     * タイトルの 2 つ上（行）からスイッチを探す。
     */
    private fun findSwitchFor(activity: SettingsActivity, label: String): MaterialSwitch {
        val title = findTextView(activity, label)
            ?: throw AssertionError("「$label」の行が見つかりません")
        val row = (title.parent as? View)?.parent as? ViewGroup
            ?: throw AssertionError("「$label」の行構造が想定と違います")
        for (i in 0 until row.childCount) {
            val child = row.getChildAt(i)
            if (child is MaterialSwitch) return child
        }
        throw AssertionError("「$label」のスイッチが見つかりません")
    }

    /**
     * 一覧の行（`読み → 表記`）にあるチップを探す。
     *
     * 新規登録フォームにも同じ品詞名のチップがあるため、行を限定して探す。
     */
    private fun findChipInEntryRow(
        activity: SettingsActivity,
        entry: String,
        text: String,
    ): Chip {
        val label = findAnyText(activity, entry)
            ?: throw AssertionError("登録語「$entry」が見つかりません")
        val row = label.parent as? ViewGroup
            ?: throw AssertionError("登録語「$entry」の行構造が想定と違います")
        for (i in 0 until row.childCount) {
            val child = row.getChildAt(i)
            if (child is Chip && child.text?.toString() == text) return child
        }
        throw AssertionError("登録語「$entry」の品詞チップ「$text」が見つかりません")
    }

    /** 画面に出ている（VISIBLE の）TextView を文言で探す。 */
    private fun findTextView(activity: SettingsActivity, text: String): TextView? =
        findViewByText(activity.window.decorView, text) as? TextView

    private fun findViewByText(root: View, text: String): View? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView && root.text?.toString() == text) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findViewByText(root.getChildAt(i), text)
                if (found != null) return found
            }
        }
        return null
    }

    /** 文言の部分一致で探す（サマリのように長い文字列向け）。 */
    private fun findAnyText(activity: SettingsActivity, contains: String): TextView? =
        findViewContaining(activity.window.decorView, contains)

    private fun findViewContaining(root: View, contains: String): TextView? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView && root.text?.contains(contains) == true) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findViewContaining(root.getChildAt(i), contains)
                if (found != null) return found
            }
        }
        return null
    }

    /**
     * 画面で最初の複数行 [EditText]（試打スペース・英単語リスト）。
     *
     * プルダウン（[android.widget.AutoCompleteTextView]）も EditText の一種なので、
     * そこは飛ばして「自由入力の欄」だけを拾う。
     */
    private fun firstEditText(activity: SettingsActivity): EditText? =
        findFirstEditText(activity.window.decorView)

    private fun findFirstEditText(root: View): EditText? {
        if (root is EditText && root !is android.widget.AutoCompleteTextView) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findFirstEditText(root.getChildAt(i))
                if (found != null) return found
            }
        }
        return null
    }

    /**
     * 見出し文言の下にある [EditText]（読み・表記・絞り込みの欄）を探す。
     *
     * 欄のヒントは `TextInputLayout` がラベルとして取り込んでしまうため、
     * 見出し（`TextView`）からたどる。
     */
    private fun findEditTextUnder(activity: SettingsActivity, label: String): EditText? {
        val title = findTextView(activity, label) ?: return null
        val group = title.parent as? ViewGroup ?: return null
        for (i in 0 until group.childCount) {
            val child = group.getChildAt(i)
            if (child is ViewGroup) {
                val field = findFirstEditText(child)
                if (field != null) return field
            }
        }
        return null
    }
}
