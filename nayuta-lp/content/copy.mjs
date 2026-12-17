// Nayuta LP の文面（すべてここで決まる）
//
// ここを直して `npm run copy`（または `npm run build` / `npm run dev`。どちらも先に走る）を実行すると
// index.html が作り直されます。index.html は生成物なので直接編集しても次の生成で消えます。
//
// 決まりごと:
//   - 値は HTML としてそのまま入ります（<span class="muted"> や <br> も書けます）。エスケープはしません。
//   - 配列は index.template.html の {{#each …}} で並びます。並び順はここでの順番。
//   - 表示しない項目（候補リストの数字など）は省略できます。
//   - 文言を変えたら `node scripts/copy-lint.mjs`（スキルの lint）と `npm run build` を通してください。
//     見出しは名詞、ボタンは「動詞＋目的語」、1 画面 1 つの主張、がこのページの約束です。

const version = "0.3.4";

// 画面キーボードの設定（機能カードのトグル見本）
const toggles = [
  { label: "ライブ変換", sub: "入力が止まって 500ms で変換する", on: true },
  { label: "カタカナ語を英単語に変換", sub: "候補に英単語を混ぜる", on: false },
  // 英字カードの QWERTY 画面には数字行が出ている。見本のスイッチも同じ状態にしておく
  { label: "英字の上に数字行を出す", sub: "QWERTY のとき", on: true },
  { label: "振動フィードバック", sub: "キーを押したとき", on: true },
  { label: "フリックのヒント", sub: "キーの上に小さい文字を出す", on: false },
];

// 変換ウィンドウの候補（グループ見出しと行）
const candidates = [
  {
    group: "はし",
    rows: [
      { word: "橋", key: "1", cls: " is-on" },
      { word: "箸", key: "2" },
      { word: "端", key: "3" },
      { word: "はし", key: "4" },
    ],
  },
  {
    group: "わたる",
    rows: [{ word: "渡る" }, { word: "亘る" }, { word: "わたる" }],
  },
];

// メモの本文（1 行目だけ、変換中の「はし」に下線を引く）
const memo = [
  'この<span class="comp">はし</span><span class="caret"></span>をわたると、駅の前に出ます。',
  "ひだりにまがると、公園の入口です。",
  "しごとばは 3 階の奥です。",
  "10 時に うけつけ で。",
  "雨なら 2 階のカフェに います。",
  "よやくは 前の日までに。",
  "あとで したがきを なおします。",
];

export const copy = {
  site: { name: "Nayuta", version },

  meta: {
    title: "Nayuta 日本語IME",
    description:
      "Mozc 辞書、ruri-v3 意味ベクトル、ModernBERT-ja-70M を組み合わせた、Rust 製の 2 段構成・オンデバイス日本語IME。",
    ogTitle: "Nayuta 日本語IME",
    ogDescription:
      "純 Rust の Stage 1 デコーダと ModernBERT-ja-70M による 2 段構成。AJIMEE-200 で 76.00%（CPU 中央値 15.21 ms）、Android / Linux / Windows ベータ対応。",
    themeColor: "#dfdedb",
  },

  nav: {
    skip: "本文へスキップ",
    main: "メイン",
    menu: "メニュー",
    convert: "変換",
    convertLabel: "変換",
    convertLinks: [
      {
        title: "文脈で候補を選ぶ",
        sub: "意味ベクトルと ModernBERT で再評価",
        href: "#convert",
      },
      {
        // ユーザー辞書の話は「端末内」の節（privacy.notes）にある
        title: "よく使う語を残す",
        sub: "ユーザー辞書へ端末内で登録",
        href: "#privacy",
      },
    ],
    engineLabel: "しくみ",
    engineLinks: [
      {
        title: "2 段構成の変換",
        sub: "Rust デコーダと ModernBERT",
        href: "#engine",
      },
      {
        title: "オフライン動作と権限",
        sub: "変換と辞書は端末内",
        href: "#privacy",
      },
    ],
    menuCard: {
      label: "候補",
      words: ["橋", "箸", "端"],
      title: "設定は 500ms から",
      sub: "ライブ変換の待ち時間を選べます",
      // 見本のパネルに出す「設定」の 1 行（見出しの 500ms を絵でも示す）
      delayLabel: toggles[0].label,
      delay: "500 ms",
    },
    features: "機能",
    engine: "しくみ",
    privacy: "端末内",
    cta: "Nayuta をダウンロード",
  },

  hero: {
    pillVersion: `Nayuta ${version}`,
    pillNote: "Apache-2.0 · Android / Linux / Windows (Beta)",
    h1: "日本語入力のための、新しい変換エンジン。",
    lead: "Mozc 辞書、ruri-v3 意味ベクトル、ModernBERT-ja-70M。<br>Rust で書いた 2 段構成のかな漢字変換を、スマホでもデスクトップでも。",
    download: "Nayuta をダウンロード",
    how: "変換のしくみ",
    platforms: [
      "Android 8.0 以降",
      "Linux x64",
      "Windows ベータ",
      "macOS 準備中",
    ],
    windowAria:
      "Nayuta の入力画面。入力欄の「にほん」に、にほん・ニホン・日本の候補が並び、下に12キーのキーボードが出ている。",
    windowBar: {
      app: "Nayuta",
      doc: "メモ",
      mode: "かな",
      offline: "オフライン",
    },
    shot: "/assets/shots/word.png",
    shotAlt: "",
    // ヒーローの窓の動き。実機（Android, 1080x2340）で「にほんごのためのあたらしいへんかんえんじん」
    // を打って変換するところを録画し、入力欄＋キーボードだけに切り出したもの。
    // 実機で撮り直したら src と seconds を差し替えるだけでいい。
    // スマホと reduced motion では動かさず、shot（静止画）のまま止めておく。
    video: {
      src: "/assets/shots/hero.mp4",
      width: 600,
      height: 532,
      seconds: 4.5,
      pause: "デモを止める",
      play: "デモを再生する",
    },
  },

  convert: {
    h2: "候補の文脈選択",
    lead: "読みだけでは決められない漢字をStage 1 で意味ベクトルと連鎖テーブルから経路を作り、迷った文だけ ModernBERT-ja-70M で最大 4 経路を比較します。",
    link: "統合メモを読む",
    linkHref:
      "https://github.com/mineral232323/nayuta/blob/master/docs/v2-hybrid-integration.md",
    windowAria:
      "Nayuta の変換ウィンドウ。左の候補に橋・箸・端、右のメモで「はし」が変換中。",
    listHead: "候補",
    listChip: "文脈で並べ替え",
    memoHead: "メモ",
    memoChip: "かな",
    memo,
    bar: { app: "Nayuta", mode: "かな", offline: "オフライン" },
    candidates,
  },

  features: {
    h2: "入力の四つの機能",
    h2sub: "キー配列も待ち時間も、ここで決まります。",
    cards: [
      {
        title: "12キーで続けて打つ",
        text: "連続フリックと、キーの上をなぞるカーソル移動。指を離さずに打ち続けられます。",
        shot: "/assets/shots/kana.png",
        alt: "Nayuta の日本語12キー配列。あ・か・さ・た・な・は・ま・や・ら・わ の各列と、変換・削除のキー。",
      },
      {
        title: "英字は予測で打つ",
        text: "英単語の予測変換に、Shift と CapsLock、ダブルスペースでピリオド。",
        shot: "/assets/shots/qwerty.png",
        alt: "Nayuta の QWERTY 配列。数字の行と英字の行、空白・記号・確定のキー。",
      },
      {
        title: "文節を選び直す",
        text: "変換した文節を、その場で伸ばしたり縮めたりできます。",
        shot: "/assets/shots/convert.png",
        alt: "変換中の「日本」と、ひらがなのキーボード。",
      },
      {
        title: "設定を細かく決める",
        text: "キーの高さ、フリックのヒント、振動、ライブ変換の待ち時間。",
        toggles: {
          title: "キーボードと変換",
          // 本文が名指しする「キーの高さ」は、切替ではなく選択の 1 行（アプリの設定画面と同じ並び）
          height: { label: "キーの高さ", value: "大" },
          count: `${toggles.filter((t) => t.on).length} / ${toggles.length} オン`,
          rows: toggles,
        },
      },
    ],
  },

  engine: {
    h2: "2 段構成の変換エンジン",
    lead: "純 Rust のデコーダがゼロコピー mmap の辞書と意味ベクトルを走査し、双方向ビームで候補経路を生成。上位候補の差が小さい場合（発火率 55.95%）だけ、ModernBERT-ja-70M が前後の文脈と接続コストを統合して選び直します。",
    rows: [
      { name: "Mozc 辞書（.nv2b）", value: "115.5 万エントリ" },
      { name: "意味ベクトル（ruri-v3）", value: "128d Int8 / 36 万語" },
      { name: "疎連鎖テーブル", value: "94.1 万ペア" },
      { name: "AJIMEE-200（CPU / 実機）", value: "76.00% / 74.00%" },
      { name: "E2E 中央値（CPU / Galaxy S24）", value: "15.21 ms / 30.0 ms" },
    ],
    link: "構成と実測値を見る",
    linkHref:
      "https://github.com/mineral232323/nayuta/blob/master/docs/v2-hybrid-integration.md",
    card: {
      head: "Stage 1 と Stage 2 の役割",
      rows: [
        { in: "前段・境界/カタカナ予測", out: "494 KB" },
        { in: "Stage 1・Rust SIMD デコーダ", out: "5.23 ms" },
        { in: "Stage 2・ModernBERT-ja-70M", out: "発火率 55.95%" },
      ],
      foot: "外部クレート依存なしの Rust デコーダは ARM64 NEON / AVX-512BW / AVX2 に対応。Android 向け ONNX Runtime は 42 op の最小ビルド（6.6 MB）を同梱しています。",
      aria: "前段の境界・カタカナ予測モデル 494 KB、Stage 1 の Rust SIMD デコーダ単体中央値 5.23 ms、Stage 2 の ModernBERT-ja-70M は発火率 55.95%。",
    },
  },

  privacy: {
    h2: "オフライン動作と権限",
    lead: "変換とユーザー辞書の処理はすべて端末内で完結します。ネットワークを使うのは、GitHub Releases の更新確認（GET）だけです。",
    rows: [
      { name: "入力内容の外部送信", value: "なし" },
      { name: "Android の宣言権限", value: "INTERNET / 通知のみ" },
      { name: ".nv2b バンドル（最適化後）", value: "87.6 MB（mmap）" },
      { name: "ライセンス", value: "Apache-2.0" },
    ],
    notes: [
      "パスワード欄、シークレットモード（IME_FLAG_NO_PERSONALIZED_LEARNING）、NO_SUGGESTIONS、URL / メール欄ではユーザー辞書への書き込みを止めます。",
      "リリースビルドは読みや変換結果のログを出力しません。辞書とモデルは配布物に同梱しているため、初回からオフラインで動きます。",
    ],
    links: [
      { label: "プライバシーの説明を読む", href: "privacy.html" },
      {
        label: "ライセンスと帰属表示",
        href: "https://github.com/mineral232323/nayuta/blob/master/NOTICE",
      },
    ],
  },

  download: {
    h2: "対応環境と入れ方",
    osline: {
      android:
        "この端末は Android です。APK を入れて、画面キーボードに Nayuta を追加します。",
      linux: "この端末は Linux です。1 行のスクリプトで ~/.local に入ります。",
      windows: "この端末は Windows です。ベータ版のインストーラを使います。",
      macos: "macOS 版は準備中です。Android 版と Linux 版は今すぐ使えます。",
      other: "Android、Linux、Windows ベータ向けに配布しています。",
    },
    release: {
      aria: "Nayuta 0.3.4 の配布物。Android の app-release.apk、Linux の tar.gz と .deb、Windows のインストーラと zip、macOS は準備中。",
      version: `Nayuta ${version}`,
      tag: "最新",
      mine: "この端末",
      rows: [
        {
          os: "android",
          icon: "android",
          w: 256,
          h: 150,
          label: "Android",
          file: "app-release.apk",
        },
        {
          os: "linux",
          icon: "linux-tux",
          w: 246,
          h: 291,
          label: "Linux",
          file: "nayuta-linux-x64.tar.gz / .deb",
        },
        {
          os: "windows",
          icon: "windows",
          w: 256,
          h: 256,
          label: "Windows ベータ",
          file: "NayutaSetup-x64.exe / zip",
        },
        { os: "macos", label: "macOS", file: "準備中" },
      ],
      foot: "GitHub Releases で配布しています",
      link: "配布物を見る",
      linkHref: "https://github.com/mineral232323/nayuta/releases",
    },
    blocks: {
      android: {
        label: "Android は 3 手順",
        rows: [
          { name: "APK を開いて入れる", value: "初回のみ許可" },
          {
            name: "画面キーボードで Nayuta をオン",
            value: "設定 → 言語と入力",
          },
          { name: "入力欄の切替から選ぶ", value: "右下のアイコン" },
        ],
        notes: [
          "更新は通知から GitHub Releases を開き、APK を上書きインストールします。",
        ],
      },
      linux: {
        label: "Linux は 1 行で入ります",
        command:
          "curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash",
        notes: [
          '~/.local に入ります（sudo 不要）。fcitx5 は <span class="mono">fcitx5 -dr</span>、IBus は <span class="mono">ibus-daemon -drx</span> のあと、設定から Nayuta を追加してください。',
          '.deb を使う場合は <span class="mono">nayuta_&lt;version&gt;_amd64.deb</span> を入れてから、同じ手順で追加します。',
        ],
      },
      windows: {
        label: "Windows（ベータ）は 2 手順",
        rows: [
          { name: "NayutaSetup-x64.exe を実行", value: "TSF に自動登録" },
          {
            name: "日本語キーボードに Nayuta を追加",
            value: "設定 → 言語と地域",
          },
        ],
        notes: [
          'ベータ版です。既知の制約と検証手順はリポジトリの <span class="mono">frontends/windows/README.md</span> にあります。',
        ],
      },
      macos: {
        label: "macOS は準備中です",
        notes: [
          "配布はまだありません。Android 版と Linux 版は今すぐ使えます。",
        ],
      },
      other: {
        label: "配布物",
        notes: [
          "Android と Linux は安定版、Windows はベータ、macOS は準備中です。GitHub Releases から配布物を選んでください。",
        ],
      },
    },
    spec: [
      { name: "Android", value: "8.0 以降（APK）" },
      { name: "Linux", value: "Ubuntu 24.04+ / Debian 13+（x86_64）" },
      { name: "Windows ベータ", value: "10 1903+ / 11 推奨" },
    ],
    // ボタンの文言（端末に合わせて JS が差し替える）。{os} は上の 3 つ、それ以外は download の既定文言
    actions: {
      android: "Android 版をダウンロード",
      linux: "Linux 版を入れる",
      windows: "Windows 版をダウンロード（ベータ）",
    },
  },

  close: {
    h2: "Nayuta をダウンロード",
    lead: "Android と Linux は安定版、Windows はベータです。macOS は準備中です。",
    cta: "Nayuta をダウンロード",
    lede: "Mozc 辞書・ruri-v3・ModernBERT-ja-70M による 2 段構成の日本語IME。",
    columns: [
      {
        title: "変換",
        links: [
          { label: "候補を選ぶ", href: "#convert" },
          { label: "2 段構成のしくみ", href: "#engine" },
        ],
      },
      {
        title: "入力",
        links: [
          { label: "四つの機能", href: "#features" },
          { label: "オフライン動作と権限", href: "#privacy" },
        ],
      },
      {
        title: "対応",
        links: [
          { label: "対応環境と入れ方", href: "#download" },
          {
            // フッターに窓口は無いので、質問はリポジトリの Issues へ送る
            label: "お問い合わせ",
            href: "https://github.com/mineral232323/nayuta/issues",
          },
        ],
      },
      {
        title: "プロジェクト",
        links: [
          {
            label: "リポジトリ",
            href: "https://github.com/mineral232323/nayuta",
          },
          {
            label: "リリース",
            href: "https://github.com/mineral232323/nayuta/releases",
          },
          {
            label: "統合メモ",
            href: "https://github.com/mineral232323/nayuta/blob/master/docs/v2-hybrid-integration.md",
          },
        ],
      },
    ],
    copyright: "© 2026 Nayuta",
    legal: [
      { label: "プライバシー", href: "privacy.html" },
      { label: "利用条件", href: "terms.html" },
    ],
    credits: "記載の製品名・ロゴは各所有者の商標です。",
  },

  // 併設ページ（privacy.html / terms.html）。blocks は上から順に並ぶ小節。
  legal: {
    privacy: {
      title: "Nayuta: プライバシー",
      description: "Nayuta のオフライン動作、権限、端末内に残るデータの範囲。",
      h1: "プライバシー",
      blocks: [
        {
          p: "Nayuta は、入力内容と変換の記録を端末の外に送りません。変換に使う辞書とモデルは配布物に同梱しています。",
        },
        {
          h2: "端末の外に出るもの",
          p: "変換、候補の採点、ユーザー辞書の処理はすべて端末内で終わります。入力した文字列、変換した結果、クリップボードの中身を送信する処理はありません。",
        },
        {
          h2: "端末の中に残るもの",
          list: [
            "ユーザー辞書に登録した語（手動・確定時の自動登録）",
            "キーの高さやライブ変換の待ち時間などの設定",
          ],
        },
        {
          h2: "機密入力の扱い",
          p: "パスワード欄、シークレットモード（IME_FLAG_NO_PERSONALIZED_LEARNING）、NO_SUGGESTIONS、URL / メール欄ではユーザー辞書への書き込みを止めます。リリースビルドは読みや変換結果のログを出力しません。",
        },
        {
          h2: "更新の確認",
          p: "新しいバージョンの確認は、GitHub Releases の公開情報を読み取るだけです。入力内容は含みません。アプリ内での自動ダウンロードと自動インストールは行いません。",
        },
      ],
      links: [{ label: "トップへ戻る", href: "index.html" }],
    },
    terms: {
      title: "Nayuta: 利用条件",
      description: "Nayuta の配布物のライセンスと、ベータ版の扱い。",
      h1: "利用条件",
      blocks: [
        {
          p: "Nayuta の配布物は Apache License 2.0 で提供します。同梱する辞書・モデルの出典と条件は NOTICE に記載しています。",
        },
        {
          h2: "配布物",
          p: "Android の APK、Linux の tar.gz と .deb、Windows のインストーラと zip を GitHub Releases で配布します。ベータ版は予告なく仕様を変えることがあります。",
        },
        {
          h2: "商標",
          p: "記載の製品名・ロゴは各所有者の商標です。Nayuta はこれらの製品の提供者ではありません。",
        },
      ],
      links: [
        {
          label: "ライセンス全文",
          href: "https://github.com/mineral232323/nayuta/blob/master/LICENSE",
        },
        { label: "トップへ戻る", href: "index.html" },
      ],
    },
  },
};

export default copy;
