#!/usr/bin/env python3
"""Google Colab（GPU）上で Phase 1 表記文リランカーの学習・蒸留・ONNX 化・評価を一気通貫で実行する。

想定実行手順（ローカルから `colab` CLI 経由）:
    colab new --gpu T4 -s nayuta-surface
    # リポジトリを同期した上で実行（または VM 内で git clone 済みならそのまま）
    colab exec -s nayuta-surface -f scripts/colab_train_surface.py

    # 完了後に生成物を回収し、必ず VM を停止する
    colab download -s nayuta-surface /content/drive/MyDrive/nayuta-surface-v2/surface_reranker_pretrained-2l.onnx android/app/src/main/assets/model/surface_reranker.onnx
    colab download -s nayuta-surface /content/drive/MyDrive/nayuta-surface-v2/eval_pretrained-2l_int8.json logs/surface/eval_pretrained-2l_int8.json
    colab stop -s nayuta-surface

出力先は ``--out-dir`` で指定する。省略時は Google Drive がマウント済み（``/content/drive/MyDrive``
が存在する）なら ``/content/drive/MyDrive/nayuta-surface-v2``、無ければ ``<repo-root>/logs/surface``
にフォールバックする。Drive 上に置くと VM が切断されても生成物が残る。

すべてのステップは出力ファイルが存在すればスキップする（冪等・途中再開可能）。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

# Drive がマウントされていれば生成物を Drive 配下に置く（VM 切断でも残る）。
# v1 の成果物（nayuta-surface）を消さずに残すため、v2 は別ディレクトリに書く。
DRIVE_ROOT = "/content/drive/MyDrive"
DRIVE_OUT_DIRNAME = "nayuta-surface-v2"
DEFAULT_STUDENT_ARCHS = "pretrained-2l,pretrained-1l,scratch-small"

# 生徒アーキテクチャごとの蒸留学習ハイパーパラメータ。
# pretrained-* は埋め込みが学習済みなので小さめの lr・短いエポックで足り、
# scratch-* は SVD 初期化から育てるため lr を大きくエポックも多めに取る。
PRETRAINED_STUDENT_HP = {
    "lr": "5e-5",
    "epochs": 4,
    "batch_sentences": 16,
    "grad_accum": 2,
}
SCRATCH_STUDENT_HP = {
    "lr": "3e-4",
    "epochs": 8,
    "batch_sentences": 32,
    "grad_accum": 1,
}
# v2 共通の蒸留設定。CLS 単独プーリングの伸び悩みを潰すため、
# 表記スパンの平均・最大も見る cls_surf_mean_max にし、教師の生スコア分布
# （水準 + 相対順序）も併せて転写する。
STUDENT_POOLING = "cls_surf_mean_max"
DISTILL_ALPHA = "0.3"
DISTILL_RAW_MSE = "0.5"
DISTILL_RAW_KL = "0.5"
DISTILL_TEMP = "2.0"
TEACHER_POOLING = "cls_surf_mean_max"


def resolve_out_dir(root: str, explicit: str) -> str:
    """生成物の保存先を決める（Drive があれば Drive、無ければリポジトリ内）。"""
    if explicit:
        return os.path.abspath(explicit)
    if os.path.isdir(DRIVE_ROOT):
        return os.path.join(DRIVE_ROOT, DRIVE_OUT_DIRNAME)
    return os.path.join(root, "logs/surface")


def build_student_train_cmd(
    py: str,
    arch: str,
    out_dir: str,
    train_jsonl: str,
    dev_jsonl: str,
    scratch_epochs: int,
    teacher_pt: str = "",
) -> list[str]:
    """生徒 1 アーキ分の蒸留学習コマンドを組み立てる（アーキ系統で HP を変える）。"""
    hp = dict(
        PRETRAINED_STUDENT_HP if arch.startswith("pretrained-") else SCRATCH_STUDENT_HP
    )
    if arch.startswith("scratch-"):
        hp["epochs"] = scratch_epochs
    cmd = [
        py, "-m", "train.train_surface_reranker",
        "--arch", arch,
        "--train", train_jsonl,
        "--dev", dev_jsonl,
        "--out", os.path.join(out_dir, f"student_{arch}.pt"),
        "--epochs", str(hp["epochs"]),
        "--batch-sentences", str(hp["batch_sentences"]),
        "--grad-accum", str(hp["grad_accum"]),
        "--lr", hp["lr"],
        "--pooling", STUDENT_POOLING,
        "--distill-alpha", DISTILL_ALPHA,
        "--distill-raw-mse", DISTILL_RAW_MSE,
        "--distill-raw-kl", DISTILL_RAW_KL,
        "--distill-temp", DISTILL_TEMP,
    ]
    if arch.startswith("pretrained-"):
        # 教師の埋め込みと等間隔層をコピーして初期化する（ゼロから蒸留しない）
        cmd += ["--layer-select", "even"]
        if teacher_pt:
            cmd += ["--init-from-teacher", teacher_pt]
    else:
        # 事前学習埋め込みを持たないランダム初期化生徒だけ SVD 初期化する
        cmd.append("--init-svd")
    return cmd


def run(cmd: list[str], cwd: str) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_kokkai_sentences(out_gz: str, row_groups: list[int], target: int) -> None:
    if os.path.exists(out_gz) and os.path.getsize(out_gz) > 1024:
        print(f"[skip] exists: {out_gz}", flush=True)
        return
    import pyarrow as pa
    import pyarrow.parquet as pq
    from train.fetch_corpus import dedupe_key, iter_sentences

    class HTTPRangeFile(io.IOBase):
        def __init__(self, url: str):
            self.url = url
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                self.size = int(r.headers["Content-Length"])
            self.pos = 0

        def readable(self) -> bool:
            return True

        def seekable(self) -> bool:
            return True

        def tell(self) -> int:
            return self.pos

        def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
            if whence == io.SEEK_SET:
                self.pos = offset
            elif whence == io.SEEK_CUR:
                self.pos += offset
            elif whence == io.SEEK_END:
                self.pos = self.size + offset
            return self.pos

        def read(self, n: int = -1) -> bytes:
            if n == 0 or self.pos >= self.size:
                return b""
            end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
            req = urllib.request.Request(
                self.url, headers={"Range": f"bytes={self.pos}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            self.pos += len(data)
            return data

    url = (
        "https://huggingface.co/datasets/Soma8622/kokkai_speech/"
        "resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet"
    )
    pf = pq.ParquetFile(pa.PythonFile(HTTPRangeFile(url), mode="r"))
    col = "speech" if "speech" in pf.schema_arrow.names else pf.schema_arrow.names[0]
    seen: set[bytes] = set()
    sents: list[str] = []
    for rg in row_groups:
        if rg >= pf.num_row_groups:
            break
        tbl = pf.read_row_group(rg, columns=[col])
        for text in tbl[col].to_pylist():
            if not text:
                continue
            for s in iter_sentences(text, "kokkai"):
                h = hashlib.blake2b(dedupe_key(s).encode("utf-8"), digest_size=8).digest()
                if h in seen:
                    continue
                seen.add(h)
                sents.append(s)
                if len(sents) >= target:
                    break
            if len(sents) >= target:
                break
        print(f"  kokkai rg={rg} sents={len(sents)}", flush=True)
        if len(sents) >= target:
            break

    os.makedirs(os.path.dirname(out_gz) or ".", exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8") as fout:
        for s in sents:
            fout.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    print(f"wrote {out_gz}: {len(sents)} sentences", flush=True)


def ensure_wiki_shard(repo_root: str, shard_idx: int) -> str:
    from huggingface_hub import hf_hub_download

    raw_dir = os.path.join(repo_root, "data/raw")
    fname = f"20231101.ja/train-{shard_idx:05d}-of-00015.parquet"
    dest = os.path.join(raw_dir, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"[skip] exists: {dest}", flush=True)
        return dest
    os.makedirs(raw_dir, exist_ok=True)
    return hf_hub_download(
        repo_id="wikimedia/wikipedia",
        repo_type="dataset",
        filename=fname,
        local_dir=raw_dir,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab GPU で Phase 1 リランカーを学習・蒸留・評価")
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument(
        "--out-dir",
        default="",
        help=(
            "生成物の保存先。省略時は /content/drive/MyDrive があれば "
            "/content/drive/MyDrive/nayuta-surface-v2、無ければ <repo-root>/logs/surface"
        ),
    )
    ap.add_argument(
        "--student-archs",
        default=DEFAULT_STUDENT_ARCHS,
        help=(
            "蒸留する生徒アーキテクチャ（カンマ区切り）。"
            "pretrained-{1,2,3,4}l / scratch-small / scratch-tiny が使える"
        ),
    )
    ap.add_argument("--wiki-train-n", type=int, default=35000, help="学習用 Wikipedia 文数")
    ap.add_argument("--sns-train-n", type=int, default=25000, help="学習用 国会会議録 文数")
    ap.add_argument("--nbest-workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    ap.add_argument("--teacher-epochs", type=int, default=2)
    ap.add_argument(
        "--student-epochs",
        type=int,
        default=SCRATCH_STUDENT_HP["epochs"],
        help="scratch-* 生徒のエポック数（pretrained-* は 4 固定）",
    )
    ap.add_argument("--eval-limit", type=int, default=500, help="4 評価セットの文数上限（0=全件）")
    args = ap.parse_args()

    root = os.path.abspath(args.repo_root)
    sys.path.insert(0, root)
    py = sys.executable

    out_dir = resolve_out_dir(root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"out_dir={out_dir}", flush=True)

    student_archs = [a.strip() for a in args.student_archs.split(",") if a.strip()]
    if not student_archs:
        raise SystemExit("--student-archs が空です")
    for arch in student_archs:
        if not (arch.startswith("pretrained-") or arch.startswith("scratch-")):
            raise SystemExit(f"未対応の生徒アーキテクチャです: {arch}")
    print(f"student_archs={student_archs}", flush=True)

    # 1. アセット取得
    scorer_onnx = os.path.join(root, "android/app/src/main/assets/model/scorer.onnx")
    if not os.path.exists(scorer_onnx):
        run(["bash", "scripts/android/fetch_assets.sh"], cwd=root)

    # 2. 評価 4 セット生成（shard 14 + kokkai rg 0）
    wiki_eval_pq = ensure_wiki_shard(root, 14)
    if not os.path.exists(os.path.join(root, "data/eval/wiki2000.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki",
                "--glob", wiki_eval_pq,
                "--out", "data/eval/wiki2000.jsonl",
                "--n", "2000", "--seed", "42", "--pool-factor", "5",
            ],
            cwd=root,
        )

    sns_eval_gz = os.path.join(root, "data/corpus/sns/sns_eval_raw.jsonl.gz")
    ensure_kokkai_sentences(sns_eval_gz, [0], target=10000)
    if not os.path.exists(os.path.join(root, "data/eval/sns2000.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "sns",
                "--glob", sns_eval_gz,
                "--exclude-jsonl", "data/eval/wiki2000.jsonl",
                "--out", "data/eval/sns2000.jsonl",
                "--n", "2000", "--seed", "42", "--pool-factor", "3",
            ],
            cwd=root,
        )

    if not os.path.exists(os.path.join(root, "data/eval/head_prior_wrong.jsonl")):
        run(
            [
                py, "-m", "train.make_head_eval",
                "--lexicon", "android/app/src/main/assets/dict/lexicon.ndict",
                "--out", "data/eval/head_prior_wrong.jsonl",
            ],
            cwd=root,
        )

    if not os.path.exists(os.path.join(root, "data/eval/suru_amb.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki",
                "--glob", wiki_eval_pq,
                "--exclude-jsonl", "data/eval/wiki2000.jsonl",
                "--out", "data/eval/_wiki_suru_pool.jsonl",
                "--n", "25000", "--seed", "123", "--pool-factor", "1",
            ],
            cwd=root,
        )
        run(
            [
                py, "-m", "train.make_suru_eval",
                "--input", "data/eval/_wiki_suru_pool.jsonl",
                "--lexicon", "android/app/src/main/assets/dict/lexicon.ndict",
                "--out", "data/eval/suru_amb.jsonl",
                "--limit", "300",
            ],
            cwd=root,
        )
        Path(os.path.join(root, "data/eval/_wiki_suru_pool.jsonl")).unlink(missing_ok=True)

    # 3. 学習ソース準備（評価と別シャード: wiki shard 0 + kokkai rg 1, 2）
    eval_exclude = ",".join(
        [
            "data/eval/wiki2000.jsonl",
            "data/eval/sns2000.jsonl",
            "data/eval/head_prior_wrong.jsonl",
            "data/eval/suru_amb.jsonl",
        ]
    )
    wiki_train_pq = ensure_wiki_shard(root, 0)
    wiki_train_src = os.path.join(out_dir, "src_wiki_train.jsonl")
    if not os.path.exists(wiki_train_src):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki",
                "--glob", wiki_train_pq,
                "--exclude-jsonl", eval_exclude,
                "--out", wiki_train_src,
                "--n", str(args.wiki_train_n), "--seed", "101", "--pool-factor", "1",
            ],
            cwd=root,
        )

    sns_train_gz = os.path.join(root, "data/corpus/sns/sns_train_raw.jsonl.gz")
    ensure_kokkai_sentences(sns_train_gz, [1, 2, 3], target=max(args.sns_train_n * 2, 40000))
    sns_train_src = os.path.join(out_dir, "src_sns_train.jsonl")
    if not os.path.exists(sns_train_src):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "sns",
                "--glob", sns_train_gz,
                "--exclude-jsonl", eval_exclude,
                "--out", sns_train_src,
                "--n", str(args.sns_train_n), "--seed", "102", "--pool-factor", "1",
            ],
            cwd=root,
        )

    # 4. 1 段目 N-best 生成
    nbest_all = os.path.join(out_dir, "train_nbest.jsonl")
    if not os.path.exists(nbest_all):
        run(
            [
                py, "-m", "train.build_surface_nbest",
                "--input", f"{wiki_train_src},{sns_train_src}",
                "--exclude-jsonl", eval_exclude,
                "--out", nbest_all,
                "--top-k", "8",
                "--hard-keep", "1.0",
                "--easy-keep", "0.35",
                "--workers", str(args.nbest_workers),
                "--threads", "1",
            ],
            cwd=root,
        )

    # 5. 教師モデル（12 層事前学習 char-BERT）fine-tune + 教師スコア付与
    teacher_pt = os.path.join(out_dir, "teacher_12l.pt")
    train_with_teacher = os.path.join(out_dir, "train_with_teacher.jsonl")
    dev_with_teacher = os.path.join(out_dir, "dev_with_teacher.jsonl")
    if not (os.path.exists(teacher_pt) and os.path.exists(train_with_teacher)):
        run(
            [
                py, "-m", "train.train_surface_reranker",
                "--arch", "pretrained",
                "--train", nbest_all,
                "--out", teacher_pt,
                "--epochs", str(args.teacher_epochs),
                "--batch-sentences", "16",
                "--grad-accum", "2",
                "--lr", "3e-5",
                "--pooling", TEACHER_POOLING,
                "--dump-teacher-out", train_with_teacher,
                "--dump-teacher-dev-out", dev_with_teacher,
            ],
            cwd=root,
        )

    # 6. 生徒モデルを複数アーキ並列比較: 蒸留 → ONNX 化（int8）→ 4 評価セット評価
    #    どのステップも生成物があればスキップするので、中断しても続きから再開できる。
    done: list[tuple[str, str, str, str]] = []
    for arch in student_archs:
        student_pt = os.path.join(out_dir, f"student_{arch}.pt")
        fp32_onnx = os.path.join(out_dir, f"surface_reranker_{arch}_fp32.onnx")
        int8_onnx = os.path.join(out_dir, f"surface_reranker_{arch}.onnx")
        eval_json = os.path.join(out_dir, f"eval_{arch}_int8.json")

        # 6-1. 蒸留学習
        if os.path.exists(student_pt):
            print(f"[skip] exists: {student_pt}", flush=True)
        else:
            run(
                build_student_train_cmd(
                    py,
                    arch,
                    out_dir,
                    train_with_teacher,
                    dev_with_teacher,
                    args.student_epochs,
                    teacher_pt,
                ),
                cwd=root,
            )

        # 6-2. ONNX エクスポート + int8 量子化
        if os.path.exists(int8_onnx):
            print(f"[skip] exists: {int8_onnx}", flush=True)
        else:
            run(
                [
                    py, "-m", "train.export_surface_onnx",
                    "--checkpoint", student_pt,
                    "--fp32-out", fp32_onnx,
                    "--out", int8_onnx,
                ],
                cwd=root,
            )

        # 6-3. 4 評価セット評価（int8 ONNX）
        if os.path.exists(eval_json):
            print(f"[skip] exists: {eval_json}", flush=True)
        else:
            run(
                [
                    py, "-m", "train.eval_surface_reranker",
                    "--surface-onnx", int8_onnx,
                    "--limit", str(args.eval_limit),
                    "--top-k", "8",
                    "--taus", "0,1.5,2.0,3.0,5.0",
                    "--out-json", eval_json,
                ],
                cwd=root,
            )
        done.append((arch, student_pt, int8_onnx, eval_json))

    # 7. 教師 12 層の評価（生徒比較の基準）
    teacher_eval = os.path.join(out_dir, "eval_teacher_12l.json")
    if os.path.exists(teacher_eval):
        print(f"[skip] exists: {teacher_eval}", flush=True)
    else:
        run(
            [
                py, "-m", "train.eval_surface_reranker",
                "--surface-ckpt", teacher_pt,
                "--limit", str(args.eval_limit),
                "--top-k", "8",
                "--taus", "0,2.0,3.0",
                "--out-json", teacher_eval,
            ],
            cwd=root,
        )

    print(f"\nALL DONE! artifacts in {out_dir}", flush=True)
    print(f"  teacher: {teacher_pt}", flush=True)
    print(f"  teacher eval: {teacher_eval}", flush=True)
    for arch, student_pt, int8_onnx, eval_json in done:
        print(f"  {arch}: {student_pt} / {int8_onnx} / {eval_json}", flush=True)


if __name__ == "__main__":
    main()
