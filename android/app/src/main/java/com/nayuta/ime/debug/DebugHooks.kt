package com.nayuta.ime.debug

import android.annotation.SuppressLint
import com.nayuta.ime.NayutaImeService
import com.nayuta.ime.keyboard.CandidateView
import com.nayuta.ime.keyboard.FlickKeyboardView

/**
 * デバッグサーバ（`app/src/debug`）から IME 本体へ届くようにするための最小の口。
 *
 * release ビルドでは誰も登録しないので、null のまま何も起きない。
 * ここに置くのは参照の登録・解除だけで、デバッグ用のロジックは
 * `app/src/debug` 側に閉じ込める。
 */
@SuppressLint("StaticFieldLeak") // debug 専用。サービス破棄時に detachService() で消す
object DebugHooks {

    @Volatile
    var service: NayutaImeService? = null
        private set

    /** 現在表示中のキーボード（設定変更で作り直されるたびに差し替わる）。 */
    @Volatile
    var keyboard: FlickKeyboardView? = null
        private set

    @Volatile
    var candidateBar: CandidateView? = null
        private set

    /** 直近のデバッグ操作のエラー（原因調査用）。 */
    @Volatile
    var lastError: String? = null

    fun attachService(service: NayutaImeService) {
        this.service = service
    }

    fun detachService(service: NayutaImeService) {
        if (this.service === service) this.service = null
        keyboard = null
        candidateBar = null
    }

    fun attachInputViews(keyboard: FlickKeyboardView?, candidates: CandidateView?) {
        this.keyboard = keyboard
        this.candidateBar = candidates
    }
}
