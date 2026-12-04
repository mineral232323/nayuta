# Phase 2（SurfaceRefiner BERT）ローカル GPU（RTX 5070 Ti）学習・評価 実行指示書

このドキュメントは、**ローカル GPU マシン（RTX 5070 Ti / 16GB VRAM）上の AI エージェントまたは作業者** へそのまま渡して、Phase 2（`B=1` 非自己回帰・表記ベース Refiner BERT）の本学習・ONNX 量子化・6 条件評価までを一気通貫で完了させるための手順書です。

---

## 1. ミッション（ゴール）

1. ブランチ `feat/surface-refiner` を最新状態でチェックアウトし、RTX 5070 Ti（CUDA 12.8 / `bf16`）で動く Python 環境を構築する。
2. `scripts/colab_train_refiner.py` を一気通貫で実行し、以下すべてを `logs/refiner/` に生成する:
   - アライメント済み学習データ（`train_refiner.jsonl`）
   - 12 層教師モデル（`teacher_12l.pt`）＋ 精度上限評価（`eval_teacher_12l.json`）
   - オンライン蒸留生徒 2 種:
     - `pretrained-1l`（層 `[0]`、約 15MB int8）→ `student_pretrained-1l.pt`, `refiner_pretrained-1l_int8.onnx`, `eval_pretrained-1l_int8.json`
     - `pretrained-2l`（連続層 `[0, 1]`、約 22MB int8）→ `student_pretrained-2l.pt`, `refiner_pretrained-2l_int8.onnx`, `eval_pretrained-2l_int8.json`
3. 完了後、**回収すべきファイル一覧（sha256・サイズ付き）** と **6 条件比較サマリ（EM / 増減内訳 / レイテンシ / UX `p_err` AUROC / ゲート掃引最良値 / Issue #14 定性例）** をユーザーに報告する。

### やってはいけないこと
- モデル設計・ハイパーパラメータの無断変更、不要なコード改変（環境起因で実行不能なバグに遭遇した場合のみ最小修正し、差分を必ず報告する）。
- `git push` や GitHub Release（`nayuta-assets`）へのアップロード（採用判定と Android 統合は別環境で行う）。

---

## 2. リポジトリ取得と環境構築

### 2.1 リポジトリ取得（または更新）

```bash
git clone -b feat/surface-refiner https://github.com/mineral232323/nayuta.git
cd nayuta
# すでに clone 済みの場合:
# git fetch origin && git checkout feat/surface-refiner && git pull --ff-only origin feat/surface-refiner
```

関連する設計書・実装:
- 設計書: `docs/surface-refiner.md`
- 実行スクリプト: `scripts/colab_train_refiner.py`
- 単体テスト: `tests/test_surface_refiner.py`

### 2.2 Python 仮想環境とパッケージ（RTX 5070 Ti 注意事項あり）

> **重要（Blackwell `sm_120` 制約）**: RTX 5070 Ti は `sm_120` アーキテクチャのため、PyTorch は必ず **CUDA 12.8（`cu128`）版** を入れること。`cu124` 以前だと `torch.cuda.is_available()` が `True` でも実行時に `no kernel image is available for execution on the device` で落ちる。

Linux / WSL の場合（`uv` 推奨。`uv` が無ければ `python3 -m venv .venv` + `pip` で可）:

```bash
uv venv --python 3.12
source .venv/bin/activate

# 1. PyTorch（必ず cu128 を指定）
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. その他依存（sudachidict-core と sudachidict-full の「両方」が必須）
uv pip install transformers onnx onnxruntime pyarrow sudachipy sudachidict-core sudachidict-full
```

Windows ネイティブ（PowerShell）の場合:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install transformers onnx onnxruntime pyarrow sudachipy sudachidict-core sudachidict-full
```

### 2.3 GPU 実計算チェック（必ず通してから次へ進む）

`is_available()` だけでなく **実際に GPU 上で `bf16` 行列積が通ること** を確認する:

```bash
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16); print('bf16 matmul ok:', (x @ x).sum().item())"
```

さらに単体テストが通ることも軽く確認する（約 2 秒）:

```bash
python -m unittest tests/test_surface_refiner.py -v
```

### 2.4 1 段目 + Phase 1 アセットの確保（事前確認必須）

6 条件評価のうち `phase1` / `phase1+phase2_pass1` / `phase1+phase2_mask` を含めるため、**開始前に以下の 5 ファイルが揃っていることを確認する**:

- `android/app/src/main/assets/dict/lexicon.ndict`
- `android/app/src/main/assets/dict/bigram.bin`
- `android/app/src/main/assets/model/scorer.onnx`
- `android/app/src/main/assets/model/vocab.txt`
- `android/app/src/main/assets/model/surface_reranker.onnx`（Phase 1 v2 `pretrained-1l`）

Linux / WSL / Git Bash では次を実行すれば 5 ファイルすべて自動でダウンロード＆sha256 検証される:

```bash
bash scripts/android/fetch_assets.sh
```

> Windows ネイティブで `bash` が使えない場合は、`scripts/android/fetch_assets.sh` を読み、記載されている GitHub Releases の URL と sha256 を使って Python 等で上記 5 ファイルをそのまま配置する（`surface_reranker.onnx` を入れ忘れると Phase 1 併用評価が抜けるので要注意）。

---

## 3. 本学習・蒸留・ONNX 量子化・6 条件評価の実行

`scripts/colab_train_refiner.py` は Colab 専用ではなくローカルでもそのまま動作し、**全ステップが冪等（完了済み出力ファイルがあればスキップ）** になっている。途中で止まっても同じコマンドを再実行すれば続きから再開できる。

```bash
python scripts/colab_train_refiner.py \
  --out-dir logs/refiner \
  --wiki-train-n 35000 \
  --sns-train-n 25000 \
  --data-limit 80000 \
  --data-workers 8 \
  --teacher-epochs 2 \
  --student-epochs 3 \
  --student-archs "pretrained-1l,pretrained-2l" \
  --eval-limit 500 \
  --threads 2
```

### 実行パラメータの補足
- `--data-workers`: 前段の `build_refiner_data.py`（CPU 並列）のワーカー数。物理コア数に応じて `6`〜`12` に調整可（Windows でメモリ不足になる場合は `4` に下げる）。
- `--threads 2`: ONNX CPU レイテンシ計測時のスレッド数（端末プロキシ条件なので `2` のまま維持）。
- ステップの所要時間目安（RTX 5070 Ti + デスクトップ CPU）:
  1. コーパス取得・評価セット生成: 数分（初回のみ、`data/` にキャッシュされる）
  2. `build_refiner_data.py`（約 60,000 文の 1 段目変換＋アライメント）: 約 5〜15 分（CPU コア数依存）
  3. `teacher-12l` 学習（2 epoch, `B=1`, `bf16`）＋ 評価: 約 5〜10 分
  4. `pretrained-1l` / `pretrained-2l` オンライン蒸留（各 3 epoch）＋ ONNX 量子化 ＋ 6 条件評価＋ゲート掃引: 各約 5〜10 分
- 実行中はログを監視し、エラーが出ずに全ステップ完了（`ALL DONE! artifacts in ...`）することを確認する。

---

## 4. 既知のトラブルと対処

| 症状 | 原因と対処 |
|---|---|
| `no kernel image is available for execution on the device` | PyTorch が `cu128` ではない。`torch` をアンインストールして `--index-url https://download.pytorch.org/whl/cu128` で入れ直す。 |
| `RuntimeError: SudachiDict を初期化できませんでした` | `sudachidict-core` または `sudachidict-full` が欠けている。両方インストールする。 |
| `phase1_onnx=(なし)` と表示される | `android/app/src/main/assets/model/surface_reranker.onnx` が無い。§2.4 の `fetch_assets.sh` を確認する（すでに `eval_*.json` が作られてしまった場合は該当 `eval_*.json` を消して再実行）。 |
| HuggingFace ダウンロードの一時エラー・タイムアウト | そのまま同じコマンドを再実行する（完了済みステップはスキップされる）。`.tmp` が残っていれば削除してから再実行。 |
| Windows で `ProcessPoolExecutor` のメモリ使用量が高い | `--data-workers 4` に下げて再実行する。 |

---

## 5. 完了後に確認・報告すること

完了したら以下のコマンドで全生成物のサイズ・sha256・6 条件サマリ・ゲート掃引最良値を集計し、ユーザーに分かりやすく報告する。

### 5.1 成果物の確認と回収用アーカイブ作成

回収が必要な重要ファイル（元環境へ渡すもの）:
- `logs/refiner/eval_teacher_12l.json`
- `logs/refiner/eval_pretrained-1l_int8.json`
- `logs/refiner/eval_pretrained-2l_int8.json`
- `logs/refiner/refiner_pretrained-1l_int8.onnx`
- `logs/refiner/refiner_pretrained-2l_int8.onnx`

（`.pt` や `train_refiner.jsonl` はサイズが大きいため、まずは上記 5 ファイルをまとめた zip `logs/refiner/nayuta-refiner-v1-results.zip` を作り、`.pt` は 5070 Ti 側にそのまま残しておくこと）

```bash
python -c "
import glob, hashlib, json, os, zipfile

out_dir = 'logs/refiner'
targets = [
    'eval_teacher_12l.json',
    'eval_pretrained-1l_int8.json',
    'eval_pretrained-2l_int8.json',
    'refiner_pretrained-1l_int8.onnx',
    'refiner_pretrained-2l_int8.onnx',
]
print('=== 成果物サイズ & sha256 ===')
zip_path = os.path.join(out_dir, 'nayuta-refiner-v1-results.zip')
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for name in targets:
        p = os.path.join(out_dir, name)
        assert os.path.exists(p), f'欠損: {p}'
        h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        print(f'  {name:36s} {os.path.getsize(p)/1e6:6.2f} MB  sha256={h}')
        zf.write(p, arcname=name)
print('zip:', zip_path, f'({os.path.getsize(zip_path)/1e6:.2f} MB)')

print('\n=== 6 条件比較サマリ ===')
datasets = ['wiki2000', 'sns2000', 'head_prior_wrong', 'suru_amb']
conds = ['stage1', 'phase1', 'phase2_pass1', 'phase2_mask', 'phase1+phase2_pass1', 'phase1+phase2_mask']
for ef in ['eval_teacher_12l.json', 'eval_pretrained-1l_int8.json', 'eval_pretrained-2l_int8.json']:
    data = json.load(open(os.path.join(out_dir, ef), encoding='utf-8'))
    print(f'\n--- {ef} (gamma_cand={(data.get(\"settings\") or {}).get(\"gamma_cand\")}) ---')
    for ds in datasets:
        res = (data.get('datasets') or {}).get(ds) or {}
        ux = res.get('ux') or {}
        print(f'[{ds}] UX AUROC={ux.get(\"auroc\")} AP={ux.get(\"ap\")} (spans={ux.get(\"num_spans\")}, err={ux.get(\"num_err_spans\")})')
        for c in conds:
            row = (res.get('conditions') or {}).get(c)
            if not row:
                continue
            print(f'  {c:20s} EM={row[\"em\"]*100:6.2f}% ({row.get(\"gain_pt\",0):+6.2f}pt) '
                  f'+{row[\"fixed\"]}/-{row[\"broken\"]}/chg={row[\"changed\"]} '
                  f'mask={row.get(\"mask_fire_rate\",0)*100:4.1f}% avg_ms={row.get(\"avg_ms\",0):5.2f}ms')
        # ゲート掃引で em_mask が最良だった設定を表示
        sweep = res.get('gate_sweep') or []
        if sweep:
            best = max(sweep, key=lambda x: (x['em_mask'], x['em_pass1']))
            print(f'  best gate_sweep: tau_mask={best[\"tau_mask\"]} tau_err={best[\"tau_err_apply\"]} '
                  f'tau_margin={best[\"tau_margin\"]} -> pass1={best[\"em_pass1\"]*100:.2f}% '
                  f'mask={best[\"em_mask\"]*100:.2f}% (fire={best[\"mask_fire_rate\"]*100:.1f}%)')
    qual = data.get('qualitative') or []
    if qual:
        print('  [Issue #14 定性例]')
        for q in qual:
            print(f'    {q.get(\"read\")} | s1={q.get(\"stage1\")} | p2={q.get(\"phase2_pass1\")} | mask={q.get(\"phase2_mask\")}')
"
```

### 5.2 最終レポートに含める項目
1. 実行環境（GPU 名・CUDA/PyTorch バージョン・学習所要時間・データ件数）
2. 上記スクリプトが出力した **成果物サイズ＆sha256** と **zip パス（`logs/refiner/nayuta-refiner-v1-results.zip`）**
3. **3 モデル（`teacher-12l` / `pretrained-1l` / `pretrained-2l`）× 4 評価セット × 6 条件** の表（EM・1 段目比 gain・`+fixed/-broken`・CPU `B=1` ms・UX `p_err` AUROC/AP・`gate_sweep` 最良値）
4. Issue #14 定性例の改善状況（特に `きしゃする` / `どうきはくうこうにちゃくりくした` / `みんいのそんちょう`）
5. 何かエラーや回避策が必要だった場合はその内容と差分
