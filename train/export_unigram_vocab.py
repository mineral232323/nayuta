"""ModernBERT-ja の Unigram 語彙を端末用 TSV に書き出す。

    python -m train.export_unigram_vocab

入力: ``sbintuitions/modernbert-ja-70m`` の ``tokenizer.json``（``Unigram`` モデル）

出力: ``android/app/src/main/assets/model/unigram_vocab.tsv``

形式（UTF-8 TSV、行番号がそのままトークン ID）::

    <piece>\t<score>

Android 側（``UnigramVocab.kt``）はこのファイルから

- ``piece`` の前方一致トライ（サブワード分割用）
- ``score``（対数確率。Viterbi の加算コスト）
- ``<0xXX>`` の ID（``byte_fallback`` 用）

を読み、SentencePiece Unigram と同じ Viterbi 分割を再現する。そのため書き出し時に
``transformers`` の ``AutoTokenizer`` と分割結果が完全一致することを検証する
（``--skip-verify`` を付けたときだけ省略）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_MODEL = "sbintuitions/modernbert-ja-70m"
DEFAULT_OUT = "android/app/src/main/assets/model/unigram_vocab.tsv"

#: 語彙に無い 1 文字に与えるペナルティ（``min_score - 10.0``）。SentencePiece と同じ。
UNK_PENALTY = 10.0

#: 検証に使う文字列。ASCII・空白・漢字交じり・絵文字（バイトフォールバック）を含める。
VERIFY_SAMPLES: Sequence[str] = (
    "",
    "日本語",
    "日本語の変換精度",
    "ニューギャラリーの開館",
    "4月1日 50cm",
    " abc ABC 123",
    "民意の村長",
    "きょうは いい 天気ですね。",
    "東京大学の研究チームが新しい素材を発表した。",
    "Nayuta は Android 用の日本語 IME です。",
    "私は昨日、空港に着陸した飛行機を見た。",
    "🎉",
    "🫠",
    "🤖🫠",
    "𠮟る",
    "a🫠b",
    "ﾃｽﾄ ①㈱",
)


def _tokenizer_json_path(model_name: str) -> str:
    """``tokenizer.json`` のローカルパスを返す（無ければ取得する）。"""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(model_name, "tokenizer.json", local_files_only=True)
    except Exception:  # ローカルに無いときだけ取りに行く
        return hf_hub_download(model_name, "tokenizer.json")


def load_unigram_model(model_name: str) -> Tuple[List[str], List[float], int, bool]:
    """``tokenizer.json`` から ``(pieces, scores, unk_id, byte_fallback)`` を読む。

    Raises:
        ValueError: モデルが ``Unigram`` でない、または ``vocab`` が壊れている場合。
    """
    with open(_tokenizer_json_path(model_name), "r", encoding="utf-8") as f:
        doc = json.load(f)
    model = doc["model"]
    if model.get("type") != "Unigram":
        raise ValueError(f"{model_name} は Unigram ではありません: {model.get('type')!r}")
    vocab = model["vocab"]
    pieces = [str(p) for p, _ in vocab]
    scores = [float(s) for _, s in vocab]
    # 行番号 = トークン ID で書き出すので、TSV の区切り文字が piece に混ざると壊れる
    for i, p in enumerate(pieces):
        if any(c in p for c in "\t\n\r"):
            raise ValueError(f"piece {i} ({p!r}) にタブ・改行が含まれています")
        if p == "":
            raise ValueError(f"piece {i} が空文字です")
    return pieces, scores, int(model.get("unk_id", 0)), bool(model.get("byte_fallback", False))


def build_trie(pieces: Sequence[str], scores: Sequence[float]) -> Dict[int, list]:
    """コードポイント単位の前方一致トライを作る（``{cp: [children, id, score]}``）。

    子は ``dict`` なので、``UnigramVocab.kt`` の ``IntArray`` トライと同じ探索になる。
    """
    root: list = [{}, -1, 0.0]
    for i, p in enumerate(pieces):
        node = root
        for cp in map(ord, p):
            nxt = node[0].get(cp)
            if nxt is None:
                nxt = [{}, -1, 0.0]
                node[0][cp] = nxt
            node = nxt
        node[1] = i
        node[2] = scores[i]
    return root


def encode_reference(
    root: list,
    scores: Sequence[float],
    byte_ids: Dict[int, int],
    unk_id: int,
    text: str,
) -> List[int]:
    """SentencePiece Unigram の Viterbi 分割（Android 実装の参照モデル）。

    ``UnigramVocab.kt`` と 1 対 1 で対応させるため、``UnigramVocab.encode`` と
    同じ手順（コードポイント・``min_score - 10.0`` の unk スコア・バイトフォールバック）
    で書いてある。
    """
    if not text:
        return []
    cps = [ord(c) for c in text.replace(" ", "\u2581")]
    n = len(cps)
    unk_score = min(scores) - UNK_PENALTY
    best = [float("-inf")] * (n + 1)
    back = [-1] * (n + 1)
    ids = [-1] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == float("-inf"):
            continue
        node = root
        matched = False
        for j in range(i, n):
            node = node[0].get(cps[j])
            if node is None:
                break
            if node[1] >= 0:
                matched = True
                s = best[i] + node[2]
                if s > best[j + 1]:
                    best[j + 1] = s
                    back[j + 1] = i
                    ids[j + 1] = node[1]
        if not matched:
            # どの piece も始まらない 1 文字は unk（min_score - 10.0）で必ず通す
            s = best[i] + unk_score
            if s > best[i + 1]:
                best[i + 1] = s
                back[i + 1] = i
                ids[i + 1] = -1

    out: List[int] = []
    pos = n
    while pos > 0:
        start = back[pos]
        tid = ids[pos]
        if start < 0:
            raise RuntimeError(f"Viterbi の後退で行き止まり: {text!r}")
        if tid < 0:
            # 未知文字は UTF-8 のバイト列に展開する（byte_fallback）。後退中なので前に積む
            chunk = [byte_ids.get(b, unk_id) for b in chr(cps[start]).encode("utf-8")]
            out = chunk + out
        else:
            out.insert(0, tid)
        pos = start
    return out


def encode_ctx_reference(
    root: list,
    scores: Sequence[float],
    byte_ids: Dict[int, int],
    unk_id: int,
    ctx: str,
    max_ctx: int,
) -> List[int]:
    """文脈の末尾 ``max_ctx`` サブワードだけを残す（``SubwordRefinerVocab.encode_ctx`` と同一）。"""
    if not ctx:
        return []
    return encode_reference(root, scores, byte_ids, unk_id, ctx[-max(2 * max_ctx, max_ctx) :])[
        -max_ctx:
    ]


def _byte_ids(pieces: Sequence[str]) -> Dict[int, int]:
    """``<0xXX>`` の piece から ``byte -> token id`` を作る。"""
    out: Dict[int, int] = {}
    for i, p in enumerate(pieces):
        if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
            try:
                out[int(p[3:5], 16)] = i
            except ValueError:
                continue
    return out


def write_tsv(pieces: Sequence[str], scores: Sequence[float], out: str) -> None:
    """``piece\\tscore`` を 1 行 1 トークンで書き出す。"""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for p, s in zip(pieces, scores):
            # float32 は 9 桁の有効数字で往復できるので、その範囲で短く書く
            f.write(f"{p}\t{s:.9g}\n")


def read_tsv(path: str) -> Tuple[List[str], List[float]]:
    """書き出した TSV を読み戻す（検証・デバッグ用）。"""
    pieces: List[str] = []
    scores: List[float] = []
    with open(path, "r", encoding="utf-8", newline="\n") as f:
        for line in f.read().split("\n"):
            if not line:
                continue
            p, s = line.rsplit("\t", 1)
            pieces.append(p)
            scores.append(float(s))
    return pieces, scores


def verify(out: str, model_name: str, pieces: Sequence[str], scores: Sequence[float]) -> None:
    """書き出した TSV 由来の分割が ``AutoTokenizer`` と完全一致することを確かめる。"""
    import numpy as np
    from transformers import AutoTokenizer

    r_pieces, r_scores = read_tsv(out)
    if r_pieces != list(pieces):
        raise AssertionError("TSV の piece 列が書き出し元と一致しません")
    # 書き出すのは float32 精度なので、float32 として一致すればよい（9 桁で往復可能）
    if any(
        np.float32(a) != np.float32(b) for a, b in zip(r_scores, scores)
    ):
        raise AssertionError("TSV のスコアが書き出し元と一致しません")

    root = build_trie(r_pieces, r_scores)
    byte_ids = _byte_ids(r_pieces)
    unk = 0
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    for text in VERIFY_SAMPLES:
        want = tok.encode(text, add_special_tokens=False)
        got = encode_reference(root, r_scores, byte_ids, unk, text)
        if want != got:
            raise AssertionError(f"分割が一致しません: {text!r} want={want} got={got}")
    print(f"verified: {len(VERIFY_SAMPLES)} サンプルが AutoTokenizer と完全一致")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-verify", action="store_true", help="AutoTokenizer との照合を省略する")
    args = ap.parse_args()

    pieces, scores, unk_id, byte_fallback = load_unigram_model(args.model)
    if not byte_fallback:
        print("警告: byte_fallback が無効なトークナイザです", file=sys.stderr)
    write_tsv(pieces, scores, args.out)
    size = os.path.getsize(args.out)
    print(f"unigram vocab: {args.out} ({len(pieces)} tokens, {size / 1e6:.2f}MB, unk_id={unk_id})")

    if not args.skip_verify:
        verify(args.out, args.model, pieces, scores)


if __name__ == "__main__":
    main()
