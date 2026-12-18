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
 * 設定画面（[SettingsActivity]）を、再編した画面ツリー（3 セクションのトップ +
 * 6 カテゴリ画面 + 3 サブ画面）で検証する。
 *
 * 画面はコードで組み立てていて id を持たないため、表示中の View を文言で探して確かめる。
 * 文言は Rust の `SettingsCatalog`（`.so` が無いときは同梱フォールバック）から来る。
 *
 * トップ画面のカテゴリ行は [SettingsNavigation.homeTitleOf] の表示名、
 * ツールバーはカタログのカテゴリ名（[SettingsNavigation.titleOf]）を使う。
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
    fun homeShowsAllSixCategoriesInThreeSections() {
        val activity = launch()

        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())
        assertEquals("Nayuta 設定", toolbarTitle(activity))

        // 3 つのセクション見出し。
        assertNotNull(findTextView(activity, "入力とキーボード"))
        assertNotNull(findTextView(activity, "辞書と学習"))
        assertNotNull(findTextView(activity, "ツール・アプリ情報"))

        // 6 カテゴリの行（表示名は homeTitleOf）。
        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            assertNotNull(
                "カテゴリ「${SettingsNavigation.homeTitleOf(screen)}」が見つかりません",
                findTextView(activity, SettingsNavigation.homeTitleOf(screen)),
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
    fun everyCategoryScreenOpensAndReturnsToHome() {
        val activity = launch()

        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            activity.openScreenForTest(screen)
            assertEquals(screen, activity.currentScreenForTest())
            // ツールバーはカタログのカテゴリ名（titleOf）を表示する。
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

    @Test
    fun subScreensReturnToTheirParentScreen() {
        val activity = launch()

        // ENGLISH_WORDS → ENGLISH → HOME
        activity.openScreenForTest(SettingsScreen.ENGLISH_WORDS)
        assertEquals(SettingsScreen.ENGLISH_WORDS, activity.currentScreenForTest())
        assertEquals("カスタム英単語リスト", toolbarTitle(activity))
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.ENGLISH, activity.currentScreenForTest())
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())

        // USER_DICT_MANAGER → USER_DICT → HOME
        activity.openScreenForTest(SettingsScreen.USER_DICT_MANAGER)
        assertEquals(SettingsScreen.USER_DICT_MANAGER, activity.currentScreenForTest())
        assertEquals("ユーザー辞書", toolbarTitle(activity))
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.USER_DICT, activity.currentScreenForTest())
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())

        // SYSTEM_DETAILS → STATUS → HOME
        activity.openScreenForTest(SettingsScreen.SYSTEM_DETAILS)
        assertEquals(SettingsScreen.SYSTEM_DETAILS, activity.currentScreenForTest())
        assertEquals("システム詳細・プライバシー", toolbarTitle(activity))
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.STATUS, activity.currentScreenForTest())
        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())
    }

    // ------------------------------------------------------------------
    // 変換・AI補正
    // ------------------------------------------------------------------

    @Test
    fun conversionScreenShowsLiveConversionAndEngineSettings() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.CONVERSION)

        // ツールバーはカタログのカテゴリ名。
        assertEquals("変換・学習", toolbarTitle(activity))

        // ライブ変換セクション。
        assertNotNull(findTextView(activity, "ライブ変換"))
        assertNotNull(findTextView(activity, "ライブ変換の待機時間"))

        // 変換エンジンセクション。
        assertNotNull(findTextView(activity, "表記文の補正"))
        assertNotNull(findTextView(activity, "曖昧語を自動で選択"))
        assertNotNull(findTextView(activity, "ライブ変換時に曖昧語の候補を表示"))
        assertNotNull(findTextView(activity, "カタカナ語の英語変換"))

        // 辞書・学習の項目は USER_DICT 画面へ移ったので、ここには無い。
        assertNull(findTextView(activity, "修正した語を自動で辞書に登録"))
        assertNull(findTextView(activity, "自動パーソナライズ学習"))
    }

    @Test
    fun liveConversionSliderHiddenWhenOffAndVisibleWhenOn() {
        // 既定は ON（500ms）なのでスライダーが見えている。
        NayutaSettings.liveDelayMs = NayutaSettings.DEFAULT_LIVE_DELAY
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.CONVERSION)

        // findTextView は GONE の親を持つ View を見つけないので、
        // スライダー行が隠れるとラベルも見つからなくなる。
        assertNotNull(findTextView(activity, "ライブ変換の待機時間"))

        // OFF にするとスライダー行が隠れる。
        val toggle = findSwitchFor(activity, "ライブ変換")
        toggle.performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals(0, NayutaSettings.liveDelayMs)
        assertNull(findTextView(activity, "ライブ変換の待機時間"))

        // ON に戻すとスライダー行が再び見える。
        toggle.performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertTrue(NayutaSettings.liveDelayMs > 0)
        assertNotNull(findTextView(activity, "ライブ変換の待機時間"))
        assertNotNull(findTextView(activity, "500ms"))
    }

    @Test
    fun liveConversionStartsOffAndToggleOnSyncsSliderValue() {
        NayutaSettings.liveDelayMs = 0
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.CONVERSION)

        assertNull(findTextView(activity, "ライブ変換の待機時間"))

        val toggle = findSwitchFor(activity, "ライブ変換")
        toggle.performClick()
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(NayutaSettings.DEFAULT_LIVE_DELAY, NayutaSettings.liveDelayMs)
        assertNotNull(findTextView(activity, "ライブ変換の待機時間"))
        assertNotNull(findTextView(activity, "500ms"))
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
    // 英字入力補助
    // ------------------------------------------------------------------

    @Test
    fun englishScreenShowsAssistFeaturesAndPrediction() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.ENGLISH)

        assertEquals("英字入力", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "数字行を表示"))
        assertNotNull(findTextView(activity, "自動で先頭を大文字に"))
        assertNotNull(findTextView(activity, "スペース 2 回でピリオド"))
        assertNotNull(findTextView(activity, "上部に記号バーを表示"))
        assertNotNull(findTextView(activity, "英単語予測・スペル補完"))
        assertNotNull(findTextView(activity, "カスタム英単語リスト"))

        // 英字配列はキーボード画面へ移ったので、ここには無い。
        assertNull(findTextView(activity, "英字配列"))
    }

    @Test
    fun englishWordsRowNavigatesToSubScreen() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.ENGLISH)

        // 「カスタム英単語リスト」行をタップするとサブ画面へ遷移する。
        val row = findTextView(activity, "カスタム英単語リスト")
        assertNotNull(row)
        val clickableRow = findClickableParent(row!!)
        assertNotNull(clickableRow)
        clickableRow!!.performClick()
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(SettingsScreen.ENGLISH_WORDS, activity.currentScreenForTest())
        assertEquals("カスタム英単語リスト", toolbarTitle(activity))
    }

    @Test
    fun englishWordsEditorSavesToRust() {
        NayutaRustBridge.setEnglishWords("alpha\nbeta")
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.ENGLISH_WORDS)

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
    // キーボード・外観
    // ------------------------------------------------------------------

    @Test
    fun keyboardScreenShowsLayoutAppearanceAndGestures() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.KEYBOARD)

        assertEquals("キーボード・操作", toolbarTitle(activity))

        // 配列セクション（英字配列もここに移動した）。
        assertNotNull(findTextView(activity, "かな入力の配列"))
        assertNotNull(findTextView(activity, "英字配列"))
        assertNotNull(findTextView(activity, "入力欄に応じて自動で切り替え"))

        // 見た目セクション。
        assertNotNull(findTextView(activity, "外観テーマ"))
        assertNotNull(findTextView(activity, "キーの高さ"))
        assertNotNull(findTextView(activity, "フリックガイド"))

        // 操作・ジェスチャーセクション。
        assertNotNull(findTextView(activity, "フリックの感度"))
        assertNotNull(findTextView(activity, "キー押下で振動"))
        assertNotNull(findTextView(activity, "スペースのスワイプでカーソル移動"))
        assertNotNull(findTextView(activity, "削除キーのスワイプで単語削除"))
    }

    // ------------------------------------------------------------------
    // 辞書・パーソナライズ
    // ------------------------------------------------------------------

    @Test
    fun userDictScreenShowsManagerRowAndLearningSection() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT)

        assertEquals("ユーザー辞書", toolbarTitle(activity))

        // ユーザー辞書セクション。
        assertNotNull(findTextView(activity, "登録語の管理"))
        assertNotNull(findTextView(activity, "修正した語を自動で辞書に登録"))
        assertNotNull(findTextView(activity, "登録語を先頭に固定"))

        // 端末内パーソナライズ学習セクション。
        assertNotNull(findTextView(activity, "自動パーソナライズ学習"))
        assertNotNull(findTextView(activity, "学習データの管理"))

        // 一覧・フォームはサブ画面へ移ったので、ここには無い。
        assertNull(findTextView(activity, "登録数: 0 語"))
        assertNull(findTextView(activity, "絞り込み"))
    }

    @Test
    fun userDictManagerRowNavigatesToSubScreen() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT)

        val row = findTextView(activity, "登録語の管理")
        assertNotNull(row)
        val clickableRow = findClickableParent(row!!)
        assertNotNull(clickableRow)
        clickableRow!!.performClick()
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(SettingsScreen.USER_DICT_MANAGER, activity.currentScreenForTest())
        assertEquals("ユーザー辞書", toolbarTitle(activity))
    }

    @Test
    fun learningManagerRowOpensDialog() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT)

        val row = findTextView(activity, "学習データの管理")
        assertNotNull(row)
        val clickableRow = findClickableParent(row!!)
        assertNotNull(clickableRow)
        clickableRow!!.performClick()
        shadowOf(Looper.getMainLooper()).idle()

        val dialog = ShadowDialog.getLatestDialog() as? AlertDialog
        assertNotNull(dialog)
        assertTrue(dialog!!.isShowing)
    }

    // ------------------------------------------------------------------
    // ユーザー辞書の管理（サブ画面）
    // ------------------------------------------------------------------

    @Test
    fun userDictManagerRegistersFiltersAndDeletesEntries() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT_MANAGER)

        assertEquals("ユーザー辞書", toolbarTitle(activity))
        assertNotNull(findTextView(activity, "登録数: 0 語"))
        assertNotNull(findTextView(activity, "登録した語はありません"))

        // 「新規登録」ボタンでダイアログを開き、品詞を選んで 1 語登録する。
        findButton(activity, "新規登録").performClick()
        shadowOf(Looper.getMainLooper()).idle()

        val dialog = ShadowDialog.getLatestDialog() as? AlertDialog
        assertNotNull(dialog)
        assertTrue(dialog!!.isShowing)

        // ダイアログ内の品詞チップ・入力欄を操作する。
        findChipInDialog(dialog, "地名").performClick()
        findEditTextInDialog(dialog, "読み")?.setText("さくら")
        findEditTextInDialog(dialog, "表記")?.setText("佐倉")
        dialog.getButton(DialogInterface.BUTTON_POSITIVE).performClick()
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
    fun userDictManagerClearsEverythingAfterConfirmation() {
        val app = RuntimeEnvironment.getApplication()
        val dictionary = UserDictionary.get(app)
        dictionary.clear()
        dictionary.add("てすと", "テスト")

        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT_MANAGER)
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

    @Test
    fun userDictManagerHasExportImportButtons() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.USER_DICT_MANAGER)

        findButton(activity, "TSV を書き出す")
        findButton(activity, "TSV を読み込む")
        findButton(activity, "すべて削除")
        findButton(activity, "新規登録")
    }

    // ------------------------------------------------------------------
    // 試打スペース・チュートリアル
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
    // アプリ情報・アップデート
    // ------------------------------------------------------------------

    @Test
    fun statusScreenShowsUpdateSettingsAndDetailsRow() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.STATUS)

        assertEquals("ステータス・アップデート", toolbarTitle(activity))

        // バージョンと更新確認。
        assertNotNull(findTextView(activity, "現在のバージョン"))
        assertNotNull(findTextView(activity, "起動時に更新を確認"))
        assertNotNull(findTextView(activity, "プレリリースも対象にする"))
        findButton(activity, "今すぐ確認")
        findButton(activity, "リリースノート")

        // エンジン診断への遷移行。
        assertNotNull(findTextView(activity, "システム詳細・プライバシー"))

        // エンジンの状態はサブ画面へ移ったので、ここには無い。
        assertNull(findTextView(activity, "エンジンの状態"))
        assertNull(findAnyText(activity, "入力内容は端末外に送信しません"))
    }

    @Test
    fun systemDetailsRowNavigatesToSubScreen() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.STATUS)

        val row = findTextView(activity, "システム詳細・プライバシー")
        assertNotNull(row)
        val clickableRow = findClickableParent(row!!)
        assertNotNull(clickableRow)
        clickableRow!!.performClick()
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(SettingsScreen.SYSTEM_DETAILS, activity.currentScreenForTest())
        assertEquals("システム詳細・プライバシー", toolbarTitle(activity))
    }

    @Test
    fun systemDetailsScreenShowsEngineStatusAndPrivacy() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.SYSTEM_DETAILS)

        assertEquals("システム詳細・プライバシー", toolbarTitle(activity))

        // エンジンの状態（`.so` が無いテストでは「利用できません」）。
        assertNotNull(findTextView(activity, "エンジンの状態"))
        assertNotNull(findTextView(activity, "利用できません（ネイティブ未読込）"))
        assertNotNull(findTextView(activity, "読み込み済みのモデル"))
        assertNotNull(findTextView(activity, "境界モデル なし ・ 表記補正 なし"))
        assertNotNull(findTextView(activity, "辞書語数"))
        assertNotNull(findTextView(activity, "0 語"))
        assertNotNull(findAnyText(activity, "学習の更新回数"))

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
    fun keepsSubScreenAcrossRecreation() {
        val controller = Robolectric.buildActivity(SettingsActivity::class.java).create()
        val before = controller.get()
        before.openScreenForTest(SettingsScreen.USER_DICT_MANAGER)
        assertEquals(SettingsScreen.USER_DICT_MANAGER, before.currentScreenForTest())

        val state = Bundle()
        controller.saveInstanceState(state).destroy()

        val recreated = Robolectric.buildActivity(SettingsActivity::class.java)
            .create(state)
            .get()
        assertEquals(SettingsScreen.USER_DICT_MANAGER, recreated.currentScreenForTest())
        assertEquals("ユーザー辞書", toolbarTitle(recreated))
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

    /** ダイアログ内のチップを文言で探す。 */
    private fun findChipInDialog(dialog: AlertDialog, text: String): Chip {
        val root = dialog.window?.decorView
            ?: throw AssertionError("ダイアログの View が取得できません")
        return findViewMatching(root, text) { it is Chip } as? Chip
            ?: throw AssertionError("ダイアログ内のチップ「$text」が見つかりません")
    }

    /** ダイアログ内の見出しの下にある EditText を探す。 */
    private fun findEditTextInDialog(dialog: AlertDialog, label: String): EditText? {
        val root = dialog.window?.decorView ?: return null
        val title = findViewByText(root, label) ?: return null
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

    /** 文言が一致し、[predicate] を満たす最初の表示中の View。 */
    private fun findViewMatching(
        root: View?,
        text: String,
        predicate: (View) -> Boolean,
    ): View? {
        if (root == null || root.visibility != View.VISIBLE) return null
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
     * 新規登録ダイアログにも同じ品詞名のチップがあるため、行を限定して探す。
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

    /**
     * [view] を含むクリック可能な親（categoryRow の行）を探す。
     * サブ画面へ遷移する行は、内側の TextView ではなく行全体がクリック領域。
     */
    private fun findClickableParent(view: View): View? {
        var current: View? = view
        while (current != null) {
            if (current.isClickable) return current
            current = current.parent as? View
        }
        return null
    }

    /** 画面に出ている（VISIBLE の）TextView を文言で探す。 */
    private fun findTextView(activity: SettingsActivity, text: String): TextView? =
        findViewByText(activity.window.decorView, text) as? TextView

    private fun findViewByText(root: View?, text: String): View? {
        if (root == null || root.visibility != View.VISIBLE) return null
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

    private fun findViewContaining(root: View?, contains: String): TextView? {
        if (root == null || root.visibility != View.VISIBLE) return null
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

    private fun findFirstEditText(root: View?): EditText? {
        if (root == null) return null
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
