package com.nayuta.ime

import android.os.Looper
import android.text.Editable
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.NayutaRustBridge
import org.robolectric.Robolectric
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows

/**
 * `NayutaImeService` を Robolectric 上で組み立てる共通の足場。
 *
 * Phase 4 で入力の状態機械は Rust（`crates/nayuta-session`）へ移ったので、
 * サービスのテストは「View のイベントが正しい `InputAction` になり、
 * 返ってきた `UiUpdate` が `InputConnection` へ正しく適用されるか」だけを見る。
 * そのため Rust 側は [FakeRustBridge]（本物の最小の写し）に差し替える。
 *
 * 実機の入力欄を模した [BaseInputConnection] をサービスへ掴ませるので、
 * 未確定テキストの置き換え・確定・削除は Android 実機と同じように本文へ反映される。
 */
internal class NayutaImeTestHarness {

    /** フェイクの Rust バックエンド（セッションの写しを含む）。 */
    val bridge = FakeRustBridge()

    private val application = RuntimeEnvironment.getApplication()
    private val view = EditText(application)

    /** 入力欄の本文（未確定・確定を問わない）。 */
    val editor: Editable get() = view.text

    /** `setComposingText` に渡された文字列の記録。 */
    val composingCalls = mutableListOf<String>()

    /** `commitText` に渡された文字列の記録。 */
    val committed = StringBuilder()

    /** `performEditorAction` に渡されたアクション ID の記録（送信・検索など）。 */
    val editorActions = mutableListOf<Int>()

    lateinit var service: NayutaImeService
        private set

    /** サービスを作り、`InputConnection` を実機と同じ [BaseInputConnection] にする。 */
    fun setUp() {
        // フェイクを先に入れてから設定を読み直す（設定は Rust の `config.toml` が正）
        NayutaRustBridge.setBackendForTest(bridge)
        NayutaSettings.resetForTest()
        NayutaSettings.init(application)
        // ライブ変換の遅延を切って、入力の直後に状態が確定するようにする
        NayutaSettings.liveDelayMs = 0

        service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val connection = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = editor

            override fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean {
                composingCalls.add(text.toString())
                return super.setComposingText(text, newCursorPosition)
            }

            override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
                committed.append(text)
                return super.commitText(text, newCursorPosition)
            }

            override fun performEditorAction(actionCode: Int): Boolean {
                editorActions.add(actionCode)
                return true
            }
        }
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
            .apply { isAccessible = true; set(service, connection) }
    }

    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
    }

    /** 入力欄へフォーカスした状態にする。 */
    fun startInput(
        inputType: Int = TYPE_TEXT,
        imeOptions: Int = 0,
    ) {
        val info = EditorInfo().apply {
            this.inputType = inputType
            this.imeOptions = imeOptions
        }
        // 実機では `InputMethodService` が入力欄の情報を保持している。
        // サービスは Enter の意味（改行 / エディタアクション）をここから決める。
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputEditorInfo")
            .apply { isAccessible = true; set(service, info) }
        service.onStartInputView(info, false)
        drain()
    }

    /**
     * ワーカーのキューとメインルーパーを空にする。
     *
     * Rust の呼び出しは単一スレッド、`UiUpdate` の適用はメインスレッドなので、
     * 両方を回してから状態を読む。
     */
    fun drain() {
        repeat(3) {
            service.awaitWorkerForTest()
            Shadows.shadowOf(Looper.getMainLooper()).idle()
        }
    }

    /** エディタの全文。 */
    fun text(): String = editor.toString()

    /** デバッグブリッジ（`docs/debug-bridge.md`）と同じ形の状態。 */
    fun snapshot(): Map<String, Any?> = service.debugSnapshot()

    fun state(): String = snapshot()["state"] as String

    fun reading(): String = snapshot()["reading"] as String

    fun mode(): String = snapshot()["mode"] as String

    fun segment(): Map<*, *> = snapshot()["segment"] as Map<*, *>

    companion object {
        /** `InputType.TYPE_CLASS_TEXT`。 */
        const val TYPE_TEXT = 0x00000001

        /** `TYPE_CLASS_TEXT | TYPE_TEXT_FLAG_MULTI_LINE`（Discord 等のメッセージ欄）。 */
        const val TYPE_TEXT_MULTILINE = 0x00020001

        /** `InputType.TYPE_TEXT_VARIATION_PASSWORD`。 */
        const val TYPE_TEXT_PASSWORD = 0x00000080

        /** `TYPE_CLASS_TEXT | TYPE_TEXT_VARIATION_URI`。 */
        const val TYPE_TEXT_URI = 0x00000011
    }
}
