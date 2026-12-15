#!/usr/bin/env python3
"""2 段目 表記 Refiner（`surface_refiner.onnx`）を再学習なしで軽くする。

やることは 2 つだけ。どちらも学習済みの数値を捨てない（量子化・再学習なし）。

1. **量子化漏れの FP32 重みを FP16 で格納する**
   `export_refiner_onnx.py --exclude-mlp-wo` により、MLP 出力射影
   （`mlp/Wo`）と各ヘッドの重みが INT8 動的量子化から外れて FP32 のまま
   残っている。重みを FP16 で持ち、`Cast` で FP32 に戻してから `MatMul`
   に渡す（ORT の最適化でロード時に定数畳み込みされる）。FP16 の仮数は
   10 bit なので相対誤差は 5e-4 程度で、表記選択は変わらない。

2. **語彙の長尾を落として埋め込み行列を切り詰める**
   `tok_embeddings` は `[102400, 384]` の UINT8 で 37.5 MiB を占める。
   語彙のうち日本語 IME の 2 段目が実際に読むのは、辞書（読み・表記・
   見出し）と実文（Wikipedia / web）を Unigram 分割したときに現れる
   52,535 語 + 特殊トークン + 1 文字 piece + `<0xXX>` バイトフォールバック
   だけ。残りは捨てて ID を詰め直す。

   どの語を残すかは `refiner_vocab_keep.b64`（102,400 bit = 12.8 KiB の
   ビットマスク）に固定してある。CI でも同じ結果になるよう、corpus を
   持たない環境でも再現できる形にしてある（`--build-mask` で再生成する）。

   分割が変わらない根拠: Unigram の Viterbi は経路の対数確率和を最大化する。
   残した piece のスコアは変えず、`unk` のスコア（`min_score - 10`）も
   `min_score` の piece を必ず残すことで不変にしてあるため、**最良経路が
   捨てた piece を使わないテキストは分割が完全に一致する**（corpus 全体で
   検証済み）。corpus 外のテキスト（顔文字など）は 1 文字 / バイト
   フォールバックに落ちるため分割が変わり得る。

使い方::

    python3 scripts/assets/slim_refiner.py \
        --onnx android/app/src/main/assets/model/surface_refiner.onnx \
        --vocab android/app/src/main/assets/model/unigram_vocab.tsv \
        --verify

    # keep マスクを作り直す（要 transformers / tokenizers / nv2b + data）
    python3 scripts/assets/slim_refiner.py --build-mask \
        --bundle android/app/src/main/assets/dict/nayuta_v2_p6.nv2b \
        --corpus data/lexicon_v3_wiki12m.tsv --corpus data/valid_v3.jsonl

`fetch_assets.sh` / `fetch_assets.py` から取得直後に呼ばれる。既に軽量化
済みなら何もせず 0 で終わる（冪等）。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
from pathlib import Path

KEEP_MASK_PATH = Path(__file__).with_name("refiner_vocab_keep.b64")

#: 特殊トークン。ID が変わると `SurfaceRefiner` の扱いが壊れるので必ず残す。
SPECIALS = ("<unk>", "<s>", "</s>", "<pad>", "<sep>", "<mask>")

#: これ以上の要素数を持つ FP32 重みだけ FP16 にする（LayerNorm などは対象外）。
MIN_FP16_ELEMS = 1024

#: `MatMul` の重み入力の位置。
MATMUL_WEIGHT_INPUTS = {"MatMul": 1, "Gemm": 1}


def use_utf8_stdio() -> None:
    """日本語のログを Windows（cp1252）でも落とさずに出す。

    `fetch_assets.py` から子プロセスとして呼ばれると stdout がパイプになり、
    Windows ではロケール既定のコードページ（cp1252）で `print` が
    `UnicodeEncodeError` になる。CI の Windows ジョブで実際に落ちたため、
    起動直後に標準出力・標準エラーを UTF-8 に付け替える。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def human(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MiB"


def read_keep_mask(path: Path) -> list[bool]:
    """keep ビットマスク（1 bit = 1 piece、軽量化前の語彙順）を読む。"""
    raw = base64.b64decode("".join(path.read_text(encoding="ascii").split()))
    mask: list[bool] = []
    for byte in raw:
        for bit in range(8):
            mask.append(bool((byte >> bit) & 1))
    if not mask:
        raise SystemExit(f"error: {path} が空です")
    return mask


def load_vocab(path: Path) -> tuple[list[str], list[float]]:
    pieces: list[str] = []
    scores: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        tab = line.rfind("\t")
        if tab <= 0 or tab >= len(line) - 1:
            raise SystemExit(f"error: {path}: 行が壊れています: {line[:40]}")
        pieces.append(line[:tab])
        scores.append(float(line[tab + 1 :]))
    return pieces, scores


def is_control_piece(piece: str) -> bool:
    """`<s>` / `<mask>` / `<0xXX>` / `<|system|>` のような制御トークン。

    語彙の先頭に固まっている特殊トークンと byte_fallback 用の `<0xXX>` を
    まとめて拾う。ID が変わると意味が変わるので必ず残す。
    """
    return len(piece) >= 3 and piece.startswith("<") and piece.endswith(">")


# --------------------------------------------------------------------------- #
# ONNX の加工
# --------------------------------------------------------------------------- #


def embedding_initializers(graph, vocab_size: int) -> list:
    """先頭次元が語彙数と一致する 1D/2D の初期化子（埋め込みとその scale 類）。"""
    found = []
    for tensor in graph.initializer:
        dims = list(tensor.dims)
        if not dims or dims[0] != vocab_size:
            continue
        if len(dims) > 2:
            continue
        found.append(tensor)
    return found


def slice_vocab(model, vocab_size: int, keep: list[bool]) -> int:
    """埋め込みを行単位で切り詰める。切り詰めた行数を返す。"""
    import numpy as np
    from onnx import numpy_helper

    graph = model.graph
    targets = embedding_initializers(graph, vocab_size)
    if not targets:
        raise SystemExit("error: 語彙数と一致する埋め込み初期化子が見つかりません")
    index = np.array([i for i, k in enumerate(keep) if k], dtype=np.int64)
    dropped = vocab_size - int(index.size)
    for tensor in targets:
        array = numpy_helper.to_array(tensor)
        sliced = np.take(array, index, axis=0)
        new = numpy_helper.from_array(sliced, tensor.name)
        tensor.CopyFrom(new)
    return dropped


def cast_fp32_weights_to_fp16(model) -> tuple[int, int]:
    """`MatMul` の FP32 重みを FP16 + `Cast` に置き換える。(件数, 節約バイト) を返す。"""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    consumers: dict[str, list[tuple[int, int]]] = {}
    for node_index, node in enumerate(graph.node):
        for input_index, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node_index, input_index))

    converted = 0
    saved = 0
    new_nodes = []
    for tensor in list(graph.initializer):
        if tensor.data_type != TensorProto.FLOAT:
            continue
        count = int(np.prod(tensor.dims)) if tensor.dims else 0
        if count < MIN_FP16_ELEMS:
            continue
        users = consumers.get(tensor.name, [])
        if not users:
            continue
        # 重みとして `MatMul` / `Gemm` にだけ渡っているものに限る
        if not all(
            graph.node[node_index].op_type in MATMUL_WEIGHT_INPUTS
            and MATMUL_WEIGHT_INPUTS[graph.node[node_index].op_type] == input_index
            for node_index, input_index in users
        ):
            continue
        values = numpy_helper.to_array(tensor)
        half = values.astype(np.float16)
        fp16_name = tensor.name + "__fp16"
        graph.initializer.append(
            numpy_helper.from_array(half, fp16_name)
        )
        cast_out = tensor.name + "__fp32"
        new_nodes.append(
            helper.make_node(
                "Cast",
                [fp16_name],
                [cast_out],
                name=f"restore_fp32__{tensor.name}",
                to=TensorProto.FLOAT,
            )
        )
        for node_index, input_index in users:
            graph.node[node_index].input[input_index] = cast_out
        # 元の FP32 初期化子を差し替える
        for position, existing in enumerate(graph.initializer):
            if existing.name == tensor.name:
                del graph.initializer[position]
                break
        converted += 1
        saved += count * 2
    if new_nodes:
        for node in reversed(new_nodes):
            graph.node.insert(0, node)
    return converted, saved


def set_metadata(model, key: str, value: str) -> None:
    for entry in model.metadata_props:
        if entry.key == key:
            entry.value = value
            return
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = value


# --------------------------------------------------------------------------- #
# keep マスクの生成
# --------------------------------------------------------------------------- #


def build_keep_mask(bundle: str, corpora: list[str], out: Path) -> int:
    """corpus を Unigram 分割して「使われる piece」を集め、ビットマスクを書く。"""
    import numpy as np
    from transformers import AutoTokenizer

    vocab_path = Path(__file__).resolve().parents[2] / "android/app/src/main/assets/model/unigram_vocab.tsv"
    pieces, scores = load_vocab(vocab_path)
    tokenizer = AutoTokenizer.from_pretrained(
        "sbintuitions/modernbert-ja-70m", cache_dir=".cache/huggingface"
    )
    backend = tokenizer.backend_tokenizer
    used: set[int] = set()

    def consume(texts, label: str) -> None:
        texts = list(texts)
        for start in range(0, len(texts), 20000):
            batch = texts[start : start + 20000]
            for encoded in backend.encode_batch(batch, add_special_tokens=False):
                used.update(encoded.ids)
        print(f"    {label}: 累計 {len(used)} 語", flush=True)

    if bundle:
        data = Path(bundle).read_bytes()
        magic, _ver, _flags, _total, dir_off, n_sec, _res = struct.unpack_from(
            "<4sHHQQII", data, 0
        )
        sections = {}
        for i in range(n_sec):
            name, offset, length, _elem, _rsv = struct.unpack_from(
                "<16sQQII", data, dir_off + i * 40
            )
            sections[name.split(b"\0", 1)[0].decode()] = (offset, length)

        def strings(bytes_name: str, offsets_name: str) -> list[str]:
            offset, length = sections[bytes_name]
            off_offset, off_length = sections[offsets_name]
            buf = data[offset : offset + length]
            offsets = np.frombuffer(
                data[off_offset : off_offset + off_length], dtype="<u4"
            )
            return [
                buf[offsets[i] : offsets[i + 1]].decode("utf-8", "ignore")
                for i in range(len(offsets) - 1)
            ]

        consume(strings("s_bytes", "s_offs"), "表記")
        consume(strings("r_bytes", "r_offs"), "読み")
        consume(strings("l_bytes", "l_offs"), "見出し")

    for path in corpora:
        target = Path(path)
        if not target.exists():
            print(f"warning: corpus が見つかりません: {target}", file=sys.stderr)
            continue
        columns: list[list[str]] = []
        with target.open(encoding="utf-8") as handle:
            for line in handle:
                if target.suffix == ".jsonl":
                    text = json.loads(line)
                    if not columns:
                        columns = [[], [], []]
                    columns[0].append(text.get("ctx", ""))
                    columns[0].append(text.get("read", ""))
                    for _reading, surface in text.get("words", []):
                        columns[0].append(surface)
                elif target.suffix == ".tsv":
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 2:
                        continue
                    if not columns:
                        columns = [[], []]
                    for index in range(min(2, len(parts))):
                        columns[index].append(parts[index])
        for index, column in enumerate(columns):
            consume(column, f"{target.name}[{index}]")

    mask = [False] * len(pieces)
    for index, piece in enumerate(pieces):
        if is_control_piece(piece) or len(piece) == 1:
            mask[index] = True
        elif index in used:
            mask[index] = True
    # `unk` スコア（min_score - 10）を変えないため、最小スコアの piece は残す
    mask[int(np.argmin(np.array(scores)))] = True
    packed = np.packbits(np.array(mask, dtype=np.uint8), bitorder="little")
    encoded = base64.b64encode(packed.tobytes()).decode("ascii")
    out.write_text("\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76)) + "\n")
    kept = sum(mask)
    print(f"==> {out}: {kept} / {len(pieces)} 語を残しました")
    return kept


# --------------------------------------------------------------------------- #
# 検証
# --------------------------------------------------------------------------- #


def verify(before_path: Path, after_path: Path, keep: list[bool], old_vocab: int) -> None:
    """FP16 化 + 語彙切り詰めの前後で出力が一致することを確かめる。"""
    import numpy as np
    import onnxruntime as ort

    keep_index = [i for i, k in enumerate(keep) if k]
    rng = np.random.default_rng(0)
    batch, seq, spans = 2, 33, 3
    new_vocab = len(keep_index)

    # 論理的な（残した語の）ID を作り、旧モデルには元 ID を流す
    logical = {
        "input_ids": rng.integers(0, new_vocab, (batch, seq), dtype=np.int64),
        "cand_ids": rng.integers(0, new_vocab, (batch, spans, 8, 12), dtype=np.int64),
        "read_ids": rng.integers(0, new_vocab, (batch, spans, 16), dtype=np.int64),
    }
    logical["attention_mask"] = np.ones((batch, seq), dtype=np.int64)
    logical["cand_mask"] = np.ones((batch, spans, 8, 12), dtype=np.int64)
    logical["read_mask"] = np.ones((batch, spans, 16), dtype=np.int64)
    logical["starts"] = np.array([[0, 5, 9]] * batch, dtype=np.int64)
    logical["ends"] = np.array([[4, 8, 12]] * batch, dtype=np.int64)

    mapping = np.array(keep_index, dtype=np.int64)
    old = {k: (mapping[v] if k in ("input_ids", "cand_ids", "read_ids") else v) for k, v in logical.items()}

    sess_old = ort.InferenceSession(str(before_path), providers=["CPUExecutionProvider"])
    sess_new = ort.InferenceSession(str(after_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess_old.get_outputs()]
    outs_old = sess_old.run(names, old)
    outs_new = sess_new.run(names, logical)
    worst = 0.0
    for name, a, b in zip(names, outs_old, outs_new):
        diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        scale = float(np.max(np.abs(a)) + 1e-9)
        print(f"    {name}: max|diff|={diff:.3e} (相対 {diff / scale:.3e})")
        worst = max(worst, diff / scale)
    if worst > 1e-2:
        raise SystemExit(f"error: 出力の相対誤差が大きすぎます ({worst:.3e})")
    print(f"    ok: 旧語彙 {old_vocab} -> 新語彙 {new_vocab}")


# --------------------------------------------------------------------------- #
# 本体
# --------------------------------------------------------------------------- #


def main(argv: list[str]) -> int:
    use_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", help="surface_refiner.onnx")
    parser.add_argument("--vocab", help="unigram_vocab.tsv")
    parser.add_argument("--keep-mask", default=str(KEEP_MASK_PATH))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true", help="onnxruntime で前後比較する")
    parser.add_argument("--build-mask", action="store_true", help="keep マスクを再生成する")
    parser.add_argument("--bundle", default="", help="--build-mask 用の .nv2b")
    parser.add_argument("--corpus", action="append", default=[], help="--build-mask 用の TSV/JSONL")
    args = parser.parse_args(argv)

    if args.build_mask:
        out = Path(args.keep_mask)
        build_keep_mask(args.bundle, args.corpus, out)
        return 0

    if not args.onnx or not args.vocab:
        parser.error("--onnx と --vocab が必要です（--build-mask 以外）")

    try:
        import onnx
        from onnx import TensorProto
    except ImportError:
        print(
            "error: python3 に onnx が必要です"
            "（`pip install onnx` か `uv run python3 scripts/assets/slim_refiner.py ...`）",
            file=sys.stderr,
        )
        return 1

    onnx_path = Path(args.onnx)
    vocab_path = Path(args.vocab)
    pieces, _scores = load_vocab(vocab_path)
    model = onnx.load(str(onnx_path))
    graph = model.graph

    embedding = None
    for tensor in graph.initializer:
        if list(tensor.dims)[:1] == [len(pieces)]:
            if tensor.data_type in (TensorProto.UINT8, TensorProto.INT8, TensorProto.FLOAT):
                if len(tensor.dims) == 2:
                    embedding = tensor
                    break
    if embedding is None:
        # 埋め込みが語彙数と一致しない = 既に切り詰め済み（冪等に成功させる）
        print(f"==> {onnx_path.name}: 軽量化済み（語彙 {len(pieces)} 語）")
        return 0
    vocab_size = len(pieces)

    mask = read_keep_mask(Path(args.keep_mask))  # 軽量化前の語彙数ぶんの固定長
    kept_total = sum(mask)
    if vocab_size == kept_total:
        # 既に軽量化済み（マスクを当てた後の語彙数と一致する）
        print(f"==> {onnx_path.name}: 軽量化済み（語彙 {vocab_size} 語）")
        return 0
    if len(mask) != vocab_size:
        raise SystemExit(
            f"error: 語彙数 {vocab_size} が keep マスクの長さ {len(mask)} と一致しません"
            "（軽量化前の語彙を渡してください）"
        )
    keep = mask
    for name in SPECIALS:
        if name not in pieces:
            raise SystemExit(f"error: 語彙に {name} がありません")
        if not keep[pieces.index(name)]:
            raise SystemExit(f"error: 特殊トークン {name} が間引かれています")
    if all(keep):
        raise SystemExit("error: keep マスクが全部 true です")

    fp32_before = sum(
        int(t.ByteSize())
        for t in graph.initializer
        if t.data_type == TensorProto.FLOAT and int(t.ByteSize()) >= MIN_FP16_ELEMS * 4
    )
    size_before = onnx_path.stat().st_size
    kept = sum(keep)
    print(
        f"==> {onnx_path.name}: 語彙 {vocab_size} -> {kept}"
        f" / FP16 対象 {human(fp32_before)} / 現在 {human(size_before)}"
    )

    dropped = slice_vocab(model, vocab_size, keep)
    converted, saved = cast_fp32_weights_to_fp16(model)
    set_metadata(model, "vocab_size", str(kept))
    print(f"    語彙 {dropped} 語を削除 / FP32 重み {converted} 個を FP16 化（-{human(saved)}）")

    # keep した語だけの TSV（行番号 = 新しいトークン ID）
    kept_pieces = [piece for piece, k in zip(pieces, keep) if k]
    lines = []
    for piece, score in zip(kept_pieces, [s for s, k in zip(_scores, keep) if k]):
        lines.append(f"{piece}\t{score}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")

    onnx_bytes = model.SerializeToString()
    if args.dry_run:
        print(f"    --dry-run: 想定 {human(len(onnx_bytes))} / 語彙 {human(len(payload))}")
        return 0

    if args.verify:
        tmp_onnx = onnx_path.with_suffix(".slim.verify.onnx")
        tmp_onnx.write_bytes(onnx_bytes)
        try:
            verify(onnx_path, tmp_onnx, keep, vocab_size)
        finally:
            tmp_onnx.unlink(missing_ok=True)

    tmp_vocab = vocab_path.with_suffix(".slim.tmp")
    tmp_vocab.write_bytes(payload)
    os.replace(tmp_vocab, vocab_path)
    tmp_onnx = onnx_path.with_suffix(".slim.tmp")
    tmp_onnx.write_bytes(onnx_bytes)
    os.replace(tmp_onnx, onnx_path)
    print(
        f"    書き換え完了: モデル {human(onnx_path.stat().st_size)}"
        f" / 語彙 {human(vocab_path.stat().st_size)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
