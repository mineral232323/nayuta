package com.nayuta.ime

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.view.inputmethod.InputMethodManager
import android.os.Bundle
import android.os.Debug
import android.os.Process
import android.text.InputType
import android.util.Log
import android.view.Gravity
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.nayuta.ime.converter.Converters
import com.nayuta.ime.rust.NayutaRustBridge

/**
 * キーボードの動作確認用の入力画面。
 *
 * 実機テストでメッセージアプリなどを使うと、連絡先や電話番号といった
 * 個人情報が画面に写り込む。テストは必ずこの画面で行う。
 *
 * 起動: アプリのアイコン、または
 *   adb shell am start -n com.nayuta.ime/.TestInputActivity
 *
 * 撮影用に「入力欄をキーボードの直前へ寄せる」モードがある:
 *   adb shell am start -n com.nayuta.ime/.TestInputActivity --es hero 1 --ei field_lines 2
 * 説明文を消し、入力欄を画面下（キーボードの直上）へ寄せる。LP の画面録画など、
 * 入力中の文字とキーボードを 1 枚に収めたいときに使う。
 */
class TestInputActivity : AppCompatActivity() {

    /** `--es hero 1` / `--ez hero true` のどちらでも真偽を読む。 */
    @Suppress("DEPRECATION") // 型を決め打ちしないので Bundle#get を使う
    private fun boolExtra(name: String): Boolean = when (val raw = intent.extras?.get(name)) {
        null -> false
        is Boolean -> raw
        is Number -> raw.toInt() != 0
        is String -> raw.isNotEmpty() && raw != "0" && raw != "false"
        else -> false
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (resources.displayMetrics.density * 16).toInt()

        // 撮影用: 入力欄を下へ寄せ、説明文を出さない
        val hero = boolExtra("hero")
        val fieldLines = intent.getIntExtra("field_lines", if (hero) 2 else 6).coerceIn(1, 12)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, if (hero) pad else pad * 3, pad, pad)
            // 背景色はテーマに任せる（ダーク/ライト両対応のため固定色をやめた）
            if (hero) gravity = Gravity.BOTTOM
        }

        if (!hero) {
            root.addView(
                TextView(this).apply {
                    text = "Nayuta テスト入力"
                    textSize = 20f
                },
            )
            root.addView(
                TextView(this).apply {
                    text = "この画面はアプリ内のテスト用です。個人情報は含みません。"
                    textSize = 12f
                    setPadding(0, pad / 2, 0, 0)
                },
            )
        } else {
            // 入力欄とキーボードの間の余白を潰す（上は詰めて下へ寄せる）
            root.addView(
                android.view.View(this),
                LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f),
            )
        }

        val field = EditText(this).apply {
            hint = "ここに入力してください"
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or
                InputType.TYPE_TEXT_FLAG_MULTI_LINE
            // `--es ime_action send` で、送信アクションを宣言した入力欄（Discord 等）を再現する。
            // 複数行でも Enter が改行になり、送信にならないことを実機で確かめるためのもの。
            imeOptions = when (intent.getStringExtra("ime_action")) {
                "send" -> EditorInfo.IME_ACTION_SEND
                "search" -> EditorInfo.IME_ACTION_SEARCH
                "done" -> EditorInfo.IME_ACTION_DONE
                else -> EditorInfo.IME_ACTION_NONE
            }
            minLines = fieldLines
            maxLines = fieldLines + 2
            setPadding(pad, pad, pad, pad)
        }
        root.addView(
            field,
            if (hero) {
                // 中身に合わせた高さで、キーボードの直上に置く
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                )
            } else {
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    0,
                    1f,
                ).apply { topMargin = pad }
            },
        )

        // キーボードの高さぶん下を空け、入力欄と重ならないようにする。
        // Android 15 以降は edge-to-edge が既定で、adjustResize では窓が縮まないため
        // IME のインセットを自分で padding に反映する（撮影用モードでは下を詰める）。
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars())
            val ime = insets.getInsets(android.view.WindowInsets.Type.ime())
            v.setPadding(
                pad,
                bars.top + if (hero) pad else pad * 3,
                pad,
                ime.bottom + if (hero) 0 else pad,
            )
            insets
        }
        setContentView(root)

        // 実機検証用の簡易ベンチマーク:
        //   adb shell am start -n com.nayuta.ime/.TestInputActivity         //       --es bench "きしゃする,にほんごのへんかんせいど" --ei bench_runs 3
        // 読みを変換して logcat (タグ NayutaBench) に結果と所要時間を出す。
        val bench = intent.getStringExtra("bench")
        if (!bench.isNullOrBlank()) {
            val readings = bench.split(",").map { it.trim() }.filter { it.isNotEmpty() }
            val runs = intent.getIntExtra("bench_runs", 1).coerceIn(1, 50)
            val appContext = applicationContext
            // 初回 convert は辞書・bigram・BERT のロードを含むので UI スレッドを塞がない
            Thread {
                val engine = Converters.get(appContext)
                val shown = StringBuilder()
                Log.d("NayutaBench", "start n=${readings.size} runs=$runs")
                for (reading in readings) {
                    var best: String? = null
                    for (i in 0 until runs) {
                        val t0 = System.nanoTime()
                        val res = engine.convert(reading, "")
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        if (i == 0) best = res.firstOrNull()
                        Log.d(
                            "NayutaBench",
                            "reading=$reading run=$i best=${res.firstOrNull()} " +
                                "n=${res.size} ms=%.1f".format(ms),
                        )
                    }
                    shown.append(reading).append(" -> ").append(best).append("\n")
                }
                Log.d("NayutaBench", "done")
                runOnUiThread { field.setText(shown.toString()) }
            }.start()
        }

        // メモリ内訳の計測用:
        //   adb shell am start -n com.nayuta.ime/.TestInputActivity --es mem 1
        if (intent.hasExtra("mem")) {
            val appContext = applicationContext
            Thread {
                fun heapMb(): Long {
                    val rt = Runtime.getRuntime()
                    return (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
                }
                fun nativeMb(): Long = Debug.getNativeHeapAllocatedSize() / (1024 * 1024)
                fun pssMb(): Long {
                    val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
                    val info = am.getProcessMemoryInfo(intArrayOf(Process.myPid())).firstOrNull()
                    return (info?.totalPss ?: 0) / 1024L
                }
                fun log(stage: String, extra: String = "") {
                    System.gc()
                    Thread.sleep(400)
                    Log.d(
                        "NayutaMem",
                        "$stage java=${heapMb()}MB native=${nativeMb()}MB pss=${pssMb()}MB $extra",
                    )
                }
                log("start")
                // 変換エンジンは Rust（libnayuta_android.so）に集約した。旧 v1 の
                // lexicon.ndict / bigram.bin / scorer.onnx は無いので、状態だけを出す。
                try {
                    Converters.get(appContext)
                    val status = NayutaRustBridge.status()
                    log(
                        "engine",
                        "status=${status.engineStatus} loaded=${status.engineLoaded} " +
                            "scorer=${status.hasScorer} refiner=${status.hasRefiner} dict=${status.userDictEntries}",
                    )
                } catch (e: Throwable) {
                    Log.d("NayutaMem", "engine skipped: ${e.message}")
                }
                log("done")
            }.start()
        }

        // テスト画面なので、開いたら必ずキーボードを出す。
        // フォーカスだけでは（recreate 直後などに）出ないことがある。
        field.requestFocus()
        field.post {
            val imm = getSystemService(InputMethodManager::class.java)
            imm?.showSoftInput(field, InputMethodManager.SHOW_IMPLICIT)
        }
    }

    /**
     * 開いたまま `--hero` などを付け直したときにレイアウトを作り直す。
     *
     * SINGLE_TOP で再利用されると onCreate が呼ばれず、extras が反映されないため。
     */
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        recreate()
    }
}
