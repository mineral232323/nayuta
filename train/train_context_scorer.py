"""Phase 2: Dual-Encoder 文脈付き Stage 1（``context_lattice_scorer``）の学習。

Phase 1 で入れた 2 つのエンコーダ（``ContextEncoder`` / ``WordEncoder``）を、
**辞書ラティスのハード負例**で学習する。狙いは「読みの並び」ではなく
「文脈と語の適合」で Stage 1 の候補を選べるようにすること。

学習データの作り方（リーク防止込み）
------------------------------------
1. ``data/train_v3.jsonl`` を等間隔サンプリングして ``--limit`` 文読む。
2. **固定評価セットと完全一致する文を落とす**（``prep_data.load_excluded`` と
   同じ ``crc32(read + "\\t" + gold)`` キー）。対象は
   ``wiki2000`` / ``sns2000`` / ``head_prior_wrong`` / ``suru_amb``。
3. **AJIMEE-Bench と重なる文も落とす**。``evaluation_items.json`` の
   ``input``（カタカナ→ひらがなに直した読み）・``expected_output``・
   ``original_text`` を NFKC 正規化し、完全一致に加えて **部分文字列一致** も
   8/12 文字 n-gram 集合との突き合わせで判定する（学習文が AJIMEE 文の一部で
   あるケースを O(1) の辞書引きで検出するため）。
4. 除外した文数を種類別に表示する（``eval_excluded`` / ``ajimee_excluded``）。

ハード負例（1 正解語 = 1 グループ）
-----------------------------------
文をラティス（``lattice_v4.build_arcs``）に落とし、
``beam_search_bigram(beam=32, want=48, delta=1.0)`` で競合仮説を作る。各正解語
``[s, e)`` について

* **同一スパン同音異義語**: 同じ ``(s, e)`` のほかの表記（``戦闘`` vs ``先頭``）
* **重なり誤分割**: 競合経路に現れる ``[s2, e2)`` が ``[s, e)`` と重なる弧
  （``s2 < e and s < e2``）。文節境界の誤りを直接学習させる。

を負例として集め、各候補の **統計的局所コスト**（辞書コスト、直前の正解語が
分かっているときは bigram 条件付けコスト）も一緒に保存する。学習側は

    score = -prior_scale * local_stat_cost
            + logit_scale * (w_local * dot_local + w_global * dot_global)

の **Cost-Fused InfoNCE + Margin Ranking** を主損失にし、さらに
``dot_local`` だけ / ``dot_global`` だけの **補助 InfoNCE** を足して
``v_ctx_local``/``v_word_local`` と ``v_ctx_global``/``v_word_global`` が
別々の信号を学ぶようにする。

``word_id`` 正則化
------------------
頻度上位 ``--n-word-ids`` 件に ``word_id`` を振り（0 は UNK）、学習時に
``word_id_dropout``（既定 0.4）で落とす。これにより ``UserDictionary`` の
未知語（``word_id=0``）でも表記・読み・品詞・事前コストだけで妥当な
文脈ベクトルになる。

出力
----
* ``logs/context_stage1/context_scorer.pt`` — チェックポイント
* ``logs/context_stage1/word_table_fp32.npz`` / ``word_table_int8.npz``（+ ``.tsv``）
* ``logs/context_stage1/context_encoder.onnx``

使い方::

    # キャッシュ構築 → 学習 → 書き出し（既定）
    .venv/bin/python -m train.train_context_scorer

    # キャッシュだけ作り直す
    .venv/bin/python -m train.train_context_scorer --stage cache --workers 12

注意: ``uv run python`` は CUDA 版 torch を CPU 版で上書きするため使わない。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.context_lattice_scorer import (  # noqa: E402
    ContextEncoder,
    PosIdHelper,
    WordEmbeddingTable,
    WordEncoder,
    WordEntry,
    WordInputBuilder,
    export_context_encoder_onnx,
)
from train.conv import kata2hira, normalize  # noqa: E402
from train.evaluate_bigram import beam_search_bigram  # noqa: E402
from train.prep_data import crc32, load_excluded  # noqa: E402
from train.scorer import CharVocab  # noqa: E402

# ---------------------------------------------------------------------------
# 既定値
# ---------------------------------------------------------------------------

LEXICON = "android/app/src/main/assets/dict/lexicon.ndict"
BIGRAM = "android/app/src/main/assets/dict/bigram.bin"
VOCAB = "android/app/src/main/assets/model/vocab.txt"
TRAIN_JSONL = "data/train_v3.jsonl"
VALID_JSONL = "data/valid_v3.jsonl"
FREQ_TSV = "data/lexicon_v3corpus.tsv"
AJIMEE = ".cache/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json"
OUT_DIR = "logs/context_stage1"
#: 文字埋め込みの初期値に使う既存 Stage 1 モデル（無ければ乱数のまま学習する）
WARM_EMB = "models/scorer_v3.pt"

#: 評価セット（学習から完全一致を除く）。
EVAL_SETS: Tuple[str, ...] = (
    "data/eval/wiki2000.jsonl",
    "data/eval/sns2000.jsonl",
    "data/eval/head_prior_wrong.jsonl",
    "data/eval/suru_amb.jsonl",
)

BEAM = 32
WANT = 48
DELTA = 1.0
MAX_SPAN_LEN = 24
MAX_CANDIDATES = 8

MAX_CTX = 64  # 端末の scorer.onnx と同じ左文脈長
MAX_READ = 64
SURF_LEN = 16  # WordEncoder.max_surface_len
READING_LEN = 32  # WordEncoder.max_reading_len

MAX_HOM_NEG = 6  # 同一スパン同音異義語の負例上限
MAX_OVERLAP_NEG = 6  # 重なり誤分割の負例上限

#: リーク判定に使う n-gram 長（短い正解文にも対応するため 8 も持つ）。
NGRAM_LENS: Tuple[int, ...] = (8, 12)

#: 開発セット（較正用）として valid_v3 の先頭何文を予約するか。
DEV_OFFSET = 0
DEV_LIMIT = 400


# ---------------------------------------------------------------------------
# リーク防止
# ---------------------------------------------------------------------------


def _grams(text: str, n: int) -> Iterable[str]:
    """文字 n-gram を列挙する（``len(text) <= n`` なら全体 1 件）。"""
    if not text:
        return
    if len(text) <= n:
        yield text
        return
    for i in range(len(text) - n + 1):
        yield text[i : i + n]


@dataclass
class AjimeeGuard:
    """AJIMEE-Bench との重なりを判定する。

    ``keys`` は ``(読み, 表記)`` の完全一致キー、``grams`` は n 文字 n-gram 集合。
    学習文の表記先頭 n 文字が集合に入っていれば「AJIMEE 文の一部」とみなす。
    """

    keys: Dict[int, str] = field(default_factory=dict)
    grams: Dict[int, Dict[str, str]] = field(default_factory=dict)
    reading_grams: Dict[int, Dict[str, str]] = field(default_factory=dict)
    n_items: int = 0

    def blocked(self, read: str, gold: str) -> Optional[str]:
        """除外理由を返す（除外しないなら ``None``）。"""
        reason = self.keys.get(crc32(read + "\t" + gold))
        if reason:
            return reason
        surface = normalize(gold)
        if surface:
            for n in NGRAM_LENS:
                if len(surface) < n:
                    continue
                hit = self.grams.get(n, {}).get(surface[:n])
                if hit:
                    return hit
        reading = normalize(read)
        if reading:
            for n in NGRAM_LENS:
                if len(reading) < n:
                    continue
                hit = self.reading_grams.get(n, {}).get(reading[:n])
                if hit:
                    return hit
        return None


def build_ajimee_guard(path: str) -> AjimeeGuard:
    """``evaluation_items.json`` からリーク判定用の索引を作る。"""
    guard = AjimeeGuard(grams={n: {} for n in NGRAM_LENS}, reading_grams={n: {} for n in NGRAM_LENS})
    if not path or not os.path.exists(path):
        return guard
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    guard.n_items = len(items)
    for item in items:
        raw = normalize(str(item.get("input") or ""))
        read = kata2hira(raw)
        texts = [raw]
        texts += [normalize(str(x)) for x in item.get("expected_output") or []]
        texts += [normalize(str(x)) for x in item.get("splitted_input_for_limited_input_length") or []]
        original = normalize(str(item.get("original_text") or ""))
        if original:
            texts.append(original)
        for text in texts:
            for n in NGRAM_LENS:
                for g in _grams(text, n):
                    guard.grams[n].setdefault(g, f"ajimee_surface_ngram{n}")
        for n in NGRAM_LENS:
            for g in _grams(read, n):
                guard.reading_grams[n].setdefault(g, f"ajimee_reading_ngram{n}")
        # 完全一致（読み + 表記 / 読み + 原文）
        for expected in item.get("expected_output") or []:
            exp = normalize(str(expected))
            guard.keys.setdefault(crc32(read + "\t" + exp), "ajimee_exact")
            guard.keys.setdefault(crc32(read + "\t" + kata2hira(exp)), "ajimee_exact")
        if original:
            guard.keys.setdefault(crc32(read + "\t" + original), "ajimee_original")
    return guard


def load_eval_exclusions(paths: Sequence[str]) -> Tuple[Dict[str, set], set]:
    """固定評価セットごとの除外キー集合と、その和集合を返す。

    ``prep_data.load_excluded`` と同じキー（``crc32(読み + "\\t" + 表記)``）を使う。
    """
    per_set: Dict[str, set] = {}
    union: set = set()
    for path in paths:
        keys = load_excluded([path])
        per_set[path] = keys
        union |= keys
    return per_set, union


# ---------------------------------------------------------------------------
# 品詞キャッシュ・word_id
# ---------------------------------------------------------------------------


def load_pos_cache(path: str) -> Dict[str, int]:
    """``表記<TAB>品詞id`` のキャッシュを読む（無ければ空）。"""
    out: Dict[str, int] = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out


def save_pos_cache(path: str, cache: Dict[str, int]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for surface, pos_id in cache.items():
            f.write(f"{surface}\t{pos_id}\n")


def fill_pos_cache(
    cache: Dict[str, int], surfaces: Iterable[str], helper: Optional[PosIdHelper] = None
) -> Dict[str, int]:
    """未登録の表記だけ SudachiPy で品詞判定してキャッシュを埋める。"""
    missing = [s for s in dict.fromkeys(surfaces) if s and s not in cache]
    if not missing:
        return cache
    h = helper or PosIdHelper()
    for surface in missing:
        cache[surface] = h.id_of(surface)
    return cache


def build_word_id_map(
    lex: Any, freq_path: str, n_word_ids: int
) -> Dict[Tuple[str, str], int]:
    """頻度上位の辞書エントリに ``1..n_word_ids-1`` の ``word_id`` を振る。

    頻度は ``data/lexicon_v3corpus.tsv``（``読み<TAB>表記<TAB>頻度``）を使う。
    端末辞書に存在する ``(読み, 表記)`` だけを対象にし、0 は UNK に予約する。
    ``n_word_ids <= 1`` なら空（``word_id`` 無効）。
    """
    if n_word_ids <= 1:
        return {}
    freq: Dict[Tuple[str, str], int] = {}
    if freq_path and os.path.exists(freq_path):
        with open(freq_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                try:
                    count = int(parts[2])
                except ValueError:
                    continue
                freq[(parts[0], parts[1])] = count
    known = {
        (reading, cand.surface)
        for reading, cands in lex.entries.items()
        for cand in cands[:MAX_CANDIDATES]
    }
    out: Dict[Tuple[str, str], int] = {}
    for key, _count in sorted(
        ((k, v) for k, v in freq.items() if k in known),
        key=lambda kv: (-kv[1], kv[0]),
    ):
        if len(out) + 1 >= n_word_ids:
            break
        out[key] = len(out) + 1
    return out


def build_lexicon_entries(
    lex: Any,
    pos_cache: Dict[str, int],
    word_id_map: Dict[Tuple[str, str], int],
    *,
    topk: int = MAX_CANDIDATES,
) -> List[WordEntry]:
    """端末辞書の全 ``(読み, 表記)`` から ``WordEntry`` 列を作る。"""
    out: List[WordEntry] = []
    for reading, cands in lex.entries.items():
        for cand in cands[:topk]:
            out.append(
                WordEntry(
                    reading=reading,
                    surface=cand.surface,
                    pos_id=pos_cache.get(cand.surface, 0),
                    prior_cost=float(cand.cost),
                    word_id=word_id_map.get((reading, cand.surface), 0),
                )
            )
    return out


# ---------------------------------------------------------------------------
# ハード負例データセットの構築（マルチプロセス）
# ---------------------------------------------------------------------------

_WORKER: Dict[str, Any] = {}


@dataclass
class CacheConfig:
    """キャッシュ構築の設定。"""

    lexicon: str = LEXICON
    bigram: str = BIGRAM
    vocab: str = VOCAB
    freq_tsv: str = FREQ_TSV
    n_word_ids: int = 32768
    max_ctx: int = MAX_CTX
    max_read: int = MAX_READ
    max_hom_neg: int = MAX_HOM_NEG
    max_overlap_neg: int = MAX_OVERLAP_NEG


def _worker_init(cfg: CacheConfig) -> None:
    """ワーカープロセスで辞書・bigram・語彙を 1 回だけ読み込む。"""
    lex = lattice_v4.NdictLexicon(cfg.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(cfg.bigram)
    vocab = CharVocab(cfg.vocab)
    word_id_map = build_word_id_map(lex, cfg.freq_tsv, cfg.n_word_ids)
    _WORKER.clear()
    _WORKER.update(cfg=cfg, lex=lex, lm=lm, vocab=vocab, word_id_map=word_id_map)


def _candidate_cost(lm: Any, prev: Optional[str], arc: Any, delta: float) -> float:
    """弧 1 本の局所コスト（``beam_search`` と同じ規則で bigram 条件付けする）。"""
    if prev is None:
        return float(arc.cost)
    conn = lm.conn(prev, arc.cand.surface, delta)
    return float(conn) if conn is not None else float(arc.cost) + delta


def sentence_example(
    rec: Dict[str, Any],
    lex: Any,
    lm: Any,
    *,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = DELTA,
    max_hom_neg: int = MAX_HOM_NEG,
    max_overlap_neg: int = MAX_OVERLAP_NEG,
) -> Optional[Dict[str, Any]]:
    """1 文から「正解語 + ハード負例」グループを作る（リーク判定は呼び出し側）。

    戻り値の ``groups`` の各要素は
    ``(start, end, gold, [(start, end, surface, prior_cost, stat_cost), ...])`` で、
    候補列の先頭が必ず正解。負例が 0 件の語は捨てる（損失に寄与しないため）。
    """
    read = rec.get("read") or ""
    words = rec.get("words") or []
    if not read or not words:
        return None
    if "".join(str(w[0]) for w in words) != read:
        return {"skip": "read_mismatch"}

    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=MAX_SPAN_LEN,
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    if n != len(read):
        return {"skip": "bad_lattice"}
    paths = beam_search_bigram(n, by_start, beam=beam, want=want, lm=lm, delta=delta)
    if not paths:
        return {"skip": "no_path"}

    # スパン -> {表記: 弧}（ラティスに実在する弧だけを負例の供給源にする）
    span_arcs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for i in sorted(by_start):
        for a in by_start[i]:
            span_arcs.setdefault((a.start, a.end), {})[a.cand.surface] = a

    # 競合経路の弧（経路順 = スコア順。重なり負例の優先度に使う）
    comp: Dict[Tuple[int, int], List[str]] = {}
    for path in paths:
        for a in path:
            lst = comp.setdefault((a.start, a.end), [])
            if a.cand.surface not in lst:
                lst.append(a.cand.surface)

    groups: List[Tuple[int, int, str, List[Tuple[int, int, str, float, float]]]] = []
    stats = {"gold": 0, "missing": 0, "no_neg": 0}
    pos = 0
    prev_gold: Optional[str] = None
    for rd, surf in words:
        rd = str(rd)
        surf = str(surf)
        start, end = pos, pos + len(rd)
        pos = end
        if start == end:
            continue
        stats["gold"] += 1
        cands = span_arcs.get((start, end))
        if not cands or surf not in cands:
            stats["missing"] += 1
            continue

        def entry(s: int, e: int, surface: str) -> Tuple[int, int, str, float, float]:
            arc = span_arcs[(s, e)][surface]
            return (
                s,
                e,
                surface,
                float(arc.cost),
                _candidate_cost(lm, prev_gold, arc, delta),
            )

        cand_list = [entry(start, end, surf)]
        negatives: List[Tuple[int, int, str, float, float]] = []

        # 同一スパン同音異義語（辞書コスト昇順 = 強い負例から）
        for alt in sorted(cands, key=lambda s: cands[s].cost):
            if alt == surf or len(negatives) >= max_hom_neg:
                continue
            negatives.append(entry(start, end, alt))

        # 重なり誤分割（境界を共有するものを優先）
        overlap: List[Tuple[int, int, str]] = []
        for (s2, e2), surfs in comp.items():
            if not (s2 < end and start < e2) or (s2, e2) == (start, end):
                continue
            for alt in surfs:
                if alt in span_arcs.get((s2, e2), {}):
                    overlap.append((s2, e2, alt))
        overlap.sort(key=lambda t: (t[0] != start) + (t[1] != end))
        taken = 0
        for s2, e2, alt in overlap:
            if taken >= max_overlap_neg:
                break
            negatives.append(entry(s2, e2, alt))
            taken += 1

        if not negatives:
            stats["no_neg"] += 1
            prev_gold = surf
            continue
        groups.append((start, end, surf, cand_list + negatives))
        prev_gold = surf
    return {"groups": groups, "n": n, "read": read, "stats": stats}


def _pack_sentence(
    ctx: str,
    read: str,
    groups: Sequence[Any],
    *,
    vocab: CharVocab,
    cfg: CacheConfig,
    surf_vocab: Dict[str, int],
    surf_rows: List[str],
    word_id_map: Dict[Tuple[str, str], int],
) -> Dict[str, np.ndarray]:
    """1 文ぶんを固定長の NumPy 配列へ詰める。"""
    ctx_ids = vocab.encode(ctx)[-cfg.max_ctx :] if cfg.max_ctx > 0 else []
    read_ids = vocab.encode(read)[: cfg.max_read]
    ctx_row = np.zeros((cfg.max_ctx,), dtype=np.int16)  # 左詰め（末尾が直近の文脈）
    if ctx_ids:
        ctx_row[-len(ctx_ids) :] = np.asarray(ctx_ids, dtype=np.int16)
    read_row = np.zeros((cfg.max_read,), dtype=np.int16)
    if read_ids:
        read_row[: len(read_ids)] = np.asarray(read_ids, dtype=np.int16)

    g_start: List[int] = []
    g_end: List[int] = []
    c_surf: List[int] = []
    c_start: List[int] = []
    c_end: List[int] = []
    c_prior: List[float] = []
    c_stat: List[float] = []
    c_wid: List[int] = []
    ptr: List[int] = [0]
    for start, end, _gold, cands in groups:
        g_start.append(start)
        g_end.append(end)
        for s, e, surface, prior, stat in cands:
            idx = surf_vocab.get(surface)
            if idx is None:
                idx = len(surf_rows)
                surf_vocab[surface] = idx
                surf_rows.append(surface)
            c_surf.append(idx)
            c_start.append(s)
            c_end.append(e)
            c_prior.append(prior)
            c_stat.append(stat)
            c_wid.append(word_id_map.get((read[s:e], surface), 0))
        ptr.append(len(c_surf))
    return {
        "ctx": ctx_row,
        "ctx_len": np.int16(len(ctx_ids)),
        "read": read_row,
        "read_len": np.int16(len(read_ids)),
        "g_start": np.asarray(g_start, dtype=np.int16),
        "g_end": np.asarray(g_end, dtype=np.int16),
        "ptr": np.asarray(ptr, dtype=np.int64),
        "c_surf": np.asarray(c_surf, dtype=np.int32),
        "c_start": np.asarray(c_start, dtype=np.int16),
        "c_end": np.asarray(c_end, dtype=np.int16),
        "c_prior": np.asarray(c_prior, dtype=np.float32),
        "c_stat": np.asarray(c_stat, dtype=np.float32),
        "c_wid": np.asarray(c_wid, dtype=np.int32),
    }


def _shard_task(task: Tuple[int, str, List[str]]) -> Dict[str, Any]:
    """1 シャード（文のリスト）を処理して ``.npz`` / ``.json`` に保存する。"""
    shard_id, out_dir, lines = task
    cfg: CacheConfig = _WORKER["cfg"]
    lex = _WORKER["lex"]
    lm = _WORKER["lm"]
    vocab: CharVocab = _WORKER["vocab"]
    word_id_map: Dict[Tuple[str, str], int] = _WORKER["word_id_map"]

    surf_vocab: Dict[str, int] = {}
    surf_rows: List[str] = []
    ctx_rows: List[np.ndarray] = []
    read_rows: List[np.ndarray] = []
    ctx_lens: List[int] = []
    read_lens: List[int] = []
    g_sent: List[int] = []
    g_start: List[int] = []
    g_end: List[int] = []
    g_ptr: List[int] = [0]
    c_surf: List[int] = []
    c_start: List[int] = []
    c_end: List[int] = []
    c_prior: List[float] = []
    c_stat: List[float] = []
    c_wid: List[int] = []
    stats: Dict[str, int] = {}
    sent_idx = 0

    def bump(key: str, k: int = 1) -> None:
        stats[key] = stats.get(key, 0) + k

    for line in lines:
        rec = json.loads(line)
        got = sentence_example(rec, lex, lm)
        if got is None:
            bump("empty")
            continue
        if "skip" in got:
            bump(got["skip"])
            continue
        for k, v in got["stats"].items():
            bump(k, int(v))
        groups = got["groups"]
        if not groups:
            bump("no_group")
            continue
        packed = _pack_sentence(
            rec.get("ctx") or "",
            got["read"],
            groups,
            vocab=vocab,
            cfg=cfg,
            surf_vocab=surf_vocab,
            surf_rows=surf_rows,
            word_id_map=word_id_map,
        )
        ctx_rows.append(packed["ctx"])
        read_rows.append(packed["read"])
        ctx_lens.append(int(packed["ctx_len"]))
        read_lens.append(int(packed["read_len"]))
        g_sent.extend([sent_idx] * len(groups))
        g_start.extend(packed["g_start"].tolist())
        g_end.extend(packed["g_end"].tolist())
        base = g_ptr[-1]
        g_ptr.extend((packed["ptr"][1:] + base).tolist())
        c_surf.extend(packed["c_surf"].tolist())
        c_start.extend(packed["c_start"].tolist())
        c_end.extend(packed["c_end"].tolist())
        c_prior.extend(packed["c_prior"].tolist())
        c_stat.extend(packed["c_stat"].tolist())
        c_wid.extend(packed["c_wid"].tolist())
        sent_idx += 1

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"shard_{shard_id:05d}.npz")
    np.savez(
        path,
        ctx_ids=np.stack(ctx_rows) if ctx_rows else np.zeros((0, cfg.max_ctx), np.int16),
        ctx_len=np.asarray(ctx_lens, dtype=np.int16),
        read_ids=np.stack(read_rows) if read_rows else np.zeros((0, cfg.max_read), np.int16),
        read_len=np.asarray(read_lens, dtype=np.int16),
        g_sent=np.asarray(g_sent, dtype=np.int32),
        g_start=np.asarray(g_start, dtype=np.int16),
        g_end=np.asarray(g_end, dtype=np.int16),
        g_ptr=np.asarray(g_ptr, dtype=np.int64),
        c_surf=np.asarray(c_surf, dtype=np.int32),
        c_start=np.asarray(c_start, dtype=np.int16),
        c_end=np.asarray(c_end, dtype=np.int16),
        c_prior=np.asarray(c_prior, dtype=np.float32),
        c_stat=np.asarray(c_stat, dtype=np.float32),
        c_wid=np.asarray(c_wid, dtype=np.int32),
    )
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({"surfaces": surf_rows, "stats": stats}, f, ensure_ascii=False)
    return {
        "path": path,
        "n_sent": sent_idx,
        "n_group": len(g_sent),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# データ読み込み・リーク除去・統合
# ---------------------------------------------------------------------------


def estimate_total_lines(path: str, sample_lines: int = 200_000) -> int:
    """行数を概算する（先頭サンプルの平均行長からファイルサイズで割る）。"""
    size = os.path.getsize(path)
    n = 0
    b = 0
    with open(path, "rb") as f:
        for line in f:
            n += 1
            b += len(line)
            if n >= sample_lines:
                break
    if n == 0 or b == 0:
        return 0
    return max(1, int(round(size / (b / n))))


def iter_sampled_lines(
    path: str,
    *,
    limit: int,
    offset: int = 0,
    stride: Optional[int] = None,
    block: int = 4096,
) -> Iterable[List[str]]:
    """``offset`` 文読み飛ばしたうえで ``stride`` 文おきに ``limit`` 文を返す。

    学習データは先頭が Wikipedia ばかりなので等間隔サンプリングでドメインを
    混ぜる。``block`` 行ずつまとめて yield する。
    """
    if stride is None:
        total = estimate_total_lines(path)
        stride = max(1, total // max(limit, 1))
    picked: List[str] = []
    seen = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            seen += 1
            if (seen - 1) % stride:
                continue
            picked.append(line)
            if len(picked) >= limit:
                break
            if len(picked) % block == 0:
                yield picked
                picked = []
    if picked:
        yield picked


def filter_lines(
    blocks: Iterable[List[str]],
    *,
    eval_keys: Dict[str, set],
    guard: AjimeeGuard,
    max_read: int,
) -> Tuple[List[str], Dict[str, Any]]:
    """評価セット・AJIMEE と重なる文を落とす（件数を種類別に数える）。"""
    kept: List[str] = []
    stats: Dict[str, Any] = {
        "read": 0,
        "eval_excluded": 0,
        "ajimee_excluded": 0,
        "long_read": 0,
        "per_eval_set": {path: 0 for path in eval_keys},
    }
    for block in blocks:
        for line in block:
            rec = json.loads(line)
            read = rec.get("read") or ""
            words = rec.get("words") or []
            if not read or not words:
                continue
            gold = "".join(str(w[1]) for w in words)
            key = crc32(read + "\t" + gold)
            hit = False
            for path, keys in eval_keys.items():
                if key in keys:
                    stats["per_eval_set"][path] += 1
                    hit = True
            if hit:
                stats["eval_excluded"] += 1
                continue
            reason = guard.blocked(read, gold)
            if reason:
                stats["ajimee_excluded"] += 1
                stats[f"reason::{reason}"] = stats.get(f"reason::{reason}", 0) + 1
                continue
            if len(read) > max_read:
                stats["long_read"] += 1
                continue
            kept.append(line)
            stats["read"] += 1
    return kept, stats


def merge_shards(
    shard_paths: Sequence[str],
    out_npz: str,
    out_meta: str,
    *,
    pos_cache: Dict[str, int],
    vocab: CharVocab,
) -> Dict[str, Any]:
    """シャードを 1 つの ``.npz`` に統合し、表記語彙を全体 id に振り直す。"""
    surf_vocab: Dict[str, int] = {}
    surf_rows: List[str] = []
    metas: List[Dict[str, Any]] = []
    for path in shard_paths:
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            metas.append(json.load(f))
        for surface in metas[-1]["surfaces"]:
            if surface not in surf_vocab:
                surf_vocab[surface] = len(surf_rows)
                surf_rows.append(surface)

    keys = (
        "ctx_ids",
        "ctx_len",
        "read_ids",
        "read_len",
        "g_start",
        "g_end",
        "c_start",
        "c_end",
        "c_prior",
        "c_stat",
        "c_wid",
    )
    acc: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    g_sent: List[np.ndarray] = []
    g_ptr: List[np.ndarray] = []
    c_surf: List[np.ndarray] = []
    sent_base = 0
    cand_base = 0
    stats: Dict[str, int] = {}
    for path, meta in zip(shard_paths, metas):
        z = np.load(path)
        for k in keys:
            acc[k].append(z[k])
        g_sent.append(z["g_sent"].astype(np.int32) + sent_base)
        g_ptr.append(z["g_ptr"][1:].astype(np.int64) + cand_base)
        remap = np.asarray([surf_vocab[s] for s in meta["surfaces"]], dtype=np.int32)
        c_surf.append(remap[z["c_surf"]] if z["c_surf"].size else z["c_surf"])
        sent_base += int(z["ctx_ids"].shape[0])
        cand_base += int(z["g_ptr"][-1])
        for k, v in meta["stats"].items():
            stats[k] = stats.get(k, 0) + int(v)

    arrays: Dict[str, np.ndarray] = {
        k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in acc.items()
    }
    arrays["g_sent"] = np.concatenate(g_sent) if g_sent else np.zeros((0,), np.int32)
    arrays["g_ptr"] = np.concatenate([np.zeros((1,), np.int64)] + g_ptr)
    arrays["c_surf"] = np.concatenate(c_surf) if c_surf else np.zeros((0,), np.int32)

    # 表記の文字 id（WordEncoder の入力）と品詞 id を先に作っておく
    surf_char = np.zeros((len(surf_rows), SURF_LEN), dtype=np.int16)
    surf_len = np.zeros((len(surf_rows),), dtype=np.int8)
    surf_pos = np.zeros((len(surf_rows),), dtype=np.int8)
    for i, surface in enumerate(surf_rows):
        ids = vocab.encode(surface)[:SURF_LEN]
        surf_len[i] = len(ids)
        if ids:
            surf_char[i, : len(ids)] = np.asarray(ids, dtype=np.int16)
        surf_pos[i] = pos_cache.get(surface, 0)
    arrays["surf_char_ids"] = surf_char
    arrays["surf_len"] = surf_len
    arrays["surf_pos"] = surf_pos

    os.makedirs(os.path.dirname(out_npz) or ".", exist_ok=True)
    np.savez(out_npz, **arrays)
    info = {
        "n_sent": int(arrays["ctx_ids"].shape[0]),
        "n_group": int(arrays["g_sent"].shape[0]),
        "n_cand": int(arrays["c_surf"].shape[0]),
        "n_surface": len(surf_rows),
        "stats": stats,
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump({"info": info, "surfaces": surf_rows}, f, ensure_ascii=False)
    return info


# ---------------------------------------------------------------------------
# 学習用データセット
# ---------------------------------------------------------------------------


class PairCache:
    """``*_pairs.npz`` を読み、グループ単位のミニバッチを組み立てる。"""

    def __init__(self, npz_path: str, meta_path: str, vocab: CharVocab) -> None:
        z = np.load(npz_path)
        self.ctx_ids = z["ctx_ids"]
        self.ctx_len = z["ctx_len"]
        self.read_ids = z["read_ids"]
        self.read_len = z["read_len"]
        self.g_sent = z["g_sent"]
        self.g_start = z["g_start"]
        self.g_end = z["g_end"]
        self.g_ptr = z["g_ptr"]
        self.c_surf = z["c_surf"]
        self.c_start = z["c_start"]
        self.c_end = z["c_end"]
        self.c_prior = z["c_prior"]
        self.c_stat = z["c_stat"]
        self.c_wid = z["c_wid"]
        self.surf_char_ids = z["surf_char_ids"]
        self.surf_len = z["surf_len"]
        self.surf_pos = z["surf_pos"]
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        self.surfaces: List[str] = meta["surfaces"]
        self.info: Dict[str, Any] = meta["info"]
        self.pad_id = int(vocab.pad)
        self.cls_id = int(vocab.cls)
        self.sep_id = int(vocab.sep)

    @property
    def n_sent(self) -> int:
        return int(self.ctx_ids.shape[0])

    @property
    def n_group(self) -> int:
        return int(self.g_sent.shape[0])

    @property
    def group_hard(self) -> np.ndarray:
        """「辞書の最安候補が正解ではない」グループか（= 文脈が無いと解けない）。

        学習データの大半は「辞書の prior 最上位が正解」なので、そのまま平均すると
        「常に prior を選ぶ」退化解に落ちる（実際にそうなった）。prior が外れる
        グループを重く扱うためのフラグを、候補の `c_prior` から機械的に作る。
        """
        if not hasattr(self, "_group_hard"):
            ptr = self.g_ptr
            prior = self.c_prior
            pos_prior = prior[ptr[:-1]]
            mins = np.minimum.reduceat(prior, ptr[:-1])
            self._group_hard = pos_prior > mins + 1e-6
        return self._group_hard

    @property
    def sent_group_ptr(self) -> np.ndarray:
        """文 id -> その文のグループ範囲（``g_sent`` は昇順に並んでいる）。"""
        if not hasattr(self, "_sent_ptr"):
            self._sent_ptr = np.searchsorted(
                self.g_sent, np.arange(self.n_sent + 1, dtype=np.int64)
            )
        return self._sent_ptr


def group_weights(cache: PairCache, easy_weight: float = 0.1) -> np.ndarray:
    """グループの損失重み（prior が外れるグループを 1.0、それ以外を `easy_weight`）。"""
    key = float(easy_weight)
    cached = getattr(cache, "_gw_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w = np.where(cache.group_hard, 1.0, key).astype(np.float32)
    cache._gw_cache = (key, w)
    return w


def groups_of_sentences(cache: PairCache, sids: np.ndarray) -> np.ndarray:
    """文 id 列を、それらの文が持つ全グループ id 列へ展開する。"""
    ptr = cache.sent_group_ptr
    sids = np.asarray(sids, dtype=np.int64)
    lens = ptr[sids + 1] - ptr[sids]
    base = np.repeat(
        ptr[sids] - np.concatenate(([0], np.cumsum(lens)[:-1])), lens
    )
    return np.arange(int(lens.sum()), dtype=np.int64) + base


@dataclass
class Batch:
    """1 ミニバッチ分（すべてデバイス上）。"""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    read_offsets: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    span_mask: torch.Tensor
    span_row: torch.Tensor
    group_of_cand: torch.Tensor
    pos_idx: torch.Tensor
    n_group: int
    surface_ids: torch.Tensor
    surface_mask: torch.Tensor
    reading_ids: torch.Tensor
    reading_mask: torch.Tensor
    pos_ids: torch.Tensor
    prior_costs: torch.Tensor
    word_ids: torch.Tensor
    stat_cost: torch.Tensor
    group_weight: torch.Tensor
    group_key: torch.Tensor
    #: 各グループの正解候補の表記 id（同じ表記どうしを負例にしないためのマスク用）
    pos_surf: torch.Tensor


def assemble_batch(
    cache: PairCache,
    gids: np.ndarray,
    device: torch.device,
    *,
    max_ctx: int,
    max_read: int,
    easy_weight: float = 0.1,
) -> Batch:
    """グループ id 列から 1 ミニバッチを作る（文脈は 1 文 1 行に畳む）。"""
    gids = np.asarray(gids, dtype=np.int64)
    ptr = cache.g_ptr
    starts_ptr = ptr[gids]
    counts = ptr[gids + 1] - starts_ptr
    total = int(counts.sum())
    # バッチ内の候補列はグループ順に連結されるので、グループ先頭は累積和で求まる
    local_start = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    base = np.repeat(starts_ptr - local_start, counts)
    cand_idx = np.arange(total, dtype=np.int64) + base
    group_of_cand = np.repeat(np.arange(gids.size, dtype=np.int64), counts)

    gsent = cache.g_sent[gids].astype(np.int64)
    sent = np.unique(gsent)
    n_sent = int(sent.size)
    sent_inv = np.searchsorted(sent, gsent)

    gstart = cache.g_start[gids].astype(np.int64)
    gend = cache.g_end[gids].astype(np.int64)
    code = (sent_inv << 40) | (gstart << 20) | gend
    uniq, inv = np.unique(code, return_inverse=True)
    span_sent = uniq >> 40
    span_start = (uniq >> 20) & ((1 << 20) - 1)
    span_end = uniq & ((1 << 20) - 1)
    per_sent = np.bincount(span_sent, minlength=n_sent)
    smax = max(1, int(per_sent.max()))
    offsets = np.concatenate(([0], np.cumsum(per_sent)[:-1]))
    rank = np.arange(uniq.size, dtype=np.int64) - offsets[span_sent]
    span_row = offsets[sent_inv] + rank[inv]

    # --- 文脈系列: [CLS] ctx[-max_ctx:] [SEP] read[:max_read] [SEP] ---
    ctx_rows = cache.ctx_ids[sent][:, -max_ctx:] if max_ctx > 0 else np.zeros((n_sent, 0), np.int16)
    ctx_lens = np.minimum(cache.ctx_len[sent].astype(np.int64), max_ctx)
    read_rows = cache.read_ids[sent][:, :max_read] if max_read > 0 else np.zeros((n_sent, 0), np.int16)
    read_lens = np.minimum(cache.read_len[sent].astype(np.int64), max_read)
    seq_lens = 1 + ctx_lens + 1 + read_lens + 1
    lmax = int(seq_lens.max())
    input_ids = np.full((n_sent, lmax), cache.pad_id, dtype=np.int64)
    attention = np.zeros((n_sent, lmax), dtype=np.int64)
    for r in range(n_sent):
        c = int(ctx_lens[r])
        rd = int(read_lens[r])
        p = 0
        input_ids[r, p] = cache.cls_id
        attention[r, p] = 1
        p += 1
        if c:
            input_ids[r, p : p + c] = ctx_rows[r, -c:]
            attention[r, p : p + c] = 1
            p += c
        input_ids[r, p] = cache.sep_id
        attention[r, p] = 1
        p += 1
        if rd:
            input_ids[r, p : p + rd] = read_rows[r, :rd]
            attention[r, p : p + rd] = 1
            p += rd
        input_ids[r, p] = cache.sep_id
        attention[r, p] = 1
    read_offsets = 2 + ctx_lens

    starts_2d = np.zeros((n_sent, smax), dtype=np.int64)
    ends_2d = np.zeros((n_sent, smax), dtype=np.int64)
    mask_2d = np.zeros((n_sent, smax), dtype=np.int64)
    starts_2d[span_sent, rank] = span_start
    ends_2d[span_sent, rank] = span_end
    mask_2d[span_sent, rank] = 1

    # --- 候補側: 表記・読み・品詞・コスト ---
    surf_local = cache.c_surf[cand_idx]
    cs = cache.c_start[cand_idx].astype(np.int64)
    ce = cache.c_end[cand_idx].astype(np.int64)
    sent_of_cand = sent_inv[group_of_cand]
    read_pad = np.zeros((n_sent, max(max_read, 1)), dtype=np.int16)
    if max_read > 0:
        read_pad[:, :] = read_rows[:, :max_read]
    offs = np.arange(READING_LEN, dtype=np.int64)
    # グループ（= 正解語のスパン）の読み。同じ読みのグループ同士を
    # バッチ内負例にするためのキー（表記だけでは解けない＝文脈が要る比較）。
    g_ridx = np.minimum(gstart[:, None] + offs[None, :], read_pad.shape[1] - 1)
    g_read = read_pad[sent_inv[:, None], g_ridx] * (
        offs[None, :] < (gend - gstart)[:, None]
    )
    _, group_key = np.unique(np.ascontiguousarray(g_read), axis=0, return_inverse=True)
    ridx = np.minimum(cs[:, None] + offs[None, :], read_pad.shape[1] - 1)
    # `sent_of_cand` は既に候補ごとの文 index なので、もう一度 `group_of_cand` で
    # 引くと別の文の読みを拾ってしまう（候補の読みが全部ずれる）。
    reading_ids = read_pad[sent_of_cand[:, None], ridx]
    reading_mask = (offs[None, :] < (ce - cs)[:, None]).astype(np.int64)

    def to(a: np.ndarray, dtype: torch.dtype = torch.long) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    return Batch(
        input_ids=to(input_ids),
        attention_mask=to(attention),
        read_offsets=to(read_offsets),
        starts=to(starts_2d),
        ends=to(ends_2d),
        span_mask=to(mask_2d),
        span_row=to(span_row),
        group_of_cand=to(group_of_cand),
        pos_idx=to(local_start),
        n_group=int(gids.size),
        surface_ids=to(cache.surf_char_ids[surf_local]),
        surface_mask=to(
            (np.arange(SURF_LEN)[None, :] < cache.surf_len[surf_local][:, None]).astype(np.int64)
        ),
        reading_ids=to(reading_ids),
        reading_mask=to(reading_mask),
        pos_ids=to(cache.surf_pos[surf_local]),
        prior_costs=to(cache.c_prior[cand_idx], torch.float32),
        word_ids=to(cache.c_wid[cand_idx]),
        stat_cost=to(cache.c_stat[cand_idx], torch.float32),
        group_weight=to(group_weights(cache, easy_weight)[gids], torch.float32),
        group_key=to(group_key.reshape(-1)),
        pos_surf=to(surf_local[local_start]),
    )


# ---------------------------------------------------------------------------
# 損失
# ---------------------------------------------------------------------------


def segment_logsumexp(x: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
    """グループごとの ``log(sum(exp(x)))``（グループは連続していなくてよい）。"""
    mx = torch.full((n_groups,), float("-inf"), device=x.device, dtype=x.dtype)
    mx = mx.scatter_reduce(0, group, x, reduce="amax", include_self=True)
    ex = torch.exp(x - mx[group])
    total = torch.zeros((n_groups,), device=x.device, dtype=x.dtype).scatter_add_(
        0, group, ex
    )
    return mx + torch.log(total.clamp_min(1e-12))


@dataclass
class LossConfig:
    """損失の重み。"""

    margin: float = 0.5
    w_margin: float = 0.2
    w_aux: float = 0.3
    aux_scale: float = 8.0
    w_inbatch: float = 1.0
    inbatch_chunk: int = 1024
    #: 文脈ベクトルの退化（全グループで同じ方向）を崩す正則化の重み
    w_collapse: float = 1.0


def inbatch_infonce(
    scales: FusionScales,
    c_local: torch.Tensor,
    c_global: torch.Tensor,
    w_local: torch.Tensor,
    w_global: torch.Tensor,
    group_key: torch.Tensor,
    pos_surf: torch.Tensor,
    *,
    chunk: int = 1024,
) -> torch.Tensor:
    """同じ読みを持つグループ同士を対応づける対称 InfoNCE（CLIP 形式）。

    グループ内負例は表記（surface）が違うため、**語側だけ**で正解を作れてしまう
    （＝文脈を見なくても当たる）。同じ表記を別の文脈で選び分けることを強制するには、
    「文脈ベクトル c_i は語ベクトル w_i とだけ内積が大きい」制約が要る。
    ここではバッチ内の (c_i, w_j) すべてを突き合わせ、行方向・列方向の両方で
    クロスエントロピーを取る。

    負例は **同じ読み かつ 正解の表記が違う** グループに限る。正解の表記が同じ
    （``の -> の`` / ``する -> する``）グループは語ベクトルが同一なので、互いを
    負例にすると「同じ語を弾け」という学習になってしまう（実際にそうなっていた）。
    """
    n = int(c_local.shape[0])
    if n < 2:
        return c_local.new_zeros(())
    label = torch.arange(n, device=c_local.device)

    same = (group_key[:, None] == group_key[None, :]) & (
        pos_surf[:, None] != pos_surf[None, :]
    )
    same.fill_diagonal_(True)
    # 1 件しか無い読みは比較相手が居ない（対角だけ）ので除外する
    rows = torch.nonzero(same.sum(1) > 1).flatten()
    if rows.numel() == 0:
        return c_local.new_zeros(())

    def _ce_masked(left_l, left_g, right_l, right_g) -> torch.Tensor:
        loss = c_local.new_zeros(())
        for i in range(0, int(rows.numel()), max(1, chunk)):
            idx = rows[i : i + chunk]
            sim = scales.ib_scale() * scales.mix_raw(
                left_l[idx] @ right_l.t(),
                left_g[idx] @ right_g.t(),
            )
            sim = sim.masked_fill(~same[idx], -1e4)
            loss = loss + F.cross_entropy(sim, label[idx], reduction="sum")
        return loss / int(rows.numel())

    return 0.5 * (
        _ce_masked(c_local, c_global, w_local, w_global)
        + _ce_masked(w_local, w_global, c_local, c_global)
    )


def context_uniformity(x: torch.Tensor, *, sample: int = 256) -> torch.Tensor:
    """正規化済み文脈ベクトルの「ばらつき」を促す項（平均 cos^2）。

    全グループが同じ方向に縮退すると 1.0 に近づく。平均ベクトルのノルムだけを見る
    形だと「向きは同じで僅かに違う」状態を許してしまい、`logit_scale` を上げて
    差分を増幅する逃げ道が残る（実測で cos≈0.9999 のままだった）。
    ここでは**ペアの cos^2 を直接**下げるので、縮退は損失にそのまま出る。
    計算量を抑えるため、グループ数が多いときはサンプリングする。
    """
    n = int(x.shape[0])
    if n < 2:
        return x.new_zeros(())
    if n > sample:
        idx = torch.randperm(n, device=x.device)[:sample]
        x = x[idx]
    unit = torch.nn.functional.normalize(x.float(), dim=-1)
    gram = unit @ unit.t()
    off = ~torch.eye(int(unit.shape[0]), dtype=torch.bool, device=unit.device)
    return (gram[off] ** 2).mean() * 0.5


def dual_encoder_loss(
    score: torch.Tensor,
    dot_local: torch.Tensor,
    dot_global: torch.Tensor,
    batch: Batch,
    cfg: LossConfig,
    *,
    scales: Optional[FusionScales] = None,
    pos_ctx: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    pos_word: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Cost-Fused InfoNCE + Margin Ranking + 補助 InfoNCE + バッチ内 InfoNCE。"""
    group = batch.group_of_cand
    pos = batch.pos_idx
    gw = batch.group_weight
    gw_sum = gw.sum().clamp_min(1e-6)
    # prior が外れるグループ（文脈が無いと解けない）を重く見る
    ce_fused = -(((score[pos] - segment_logsumexp(score, group, batch.n_group)) * gw).sum() / gw_sum)

    pair = score[pos][group] - score
    is_neg = torch.arange(score.numel(), device=score.device) != pos[group]
    if bool(is_neg.any()):
        neg_w = gw[group][is_neg]
        margin_loss = (
            (torch.relu(cfg.margin - pair)[is_neg] * neg_w).sum() / neg_w.sum().clamp_min(1e-6)
        )
    else:
        margin_loss = torch.zeros((), device=score.device)

    lse_l = segment_logsumexp(dot_local * cfg.aux_scale, group, batch.n_group)
    ce_local = -(((dot_local * cfg.aux_scale)[pos] - lse_l) * gw).sum() / gw_sum
    lse_g = segment_logsumexp(dot_global * cfg.aux_scale, group, batch.n_group)
    ce_global = -(((dot_global * cfg.aux_scale)[pos] - lse_g) * gw).sum() / gw_sum

    ce_inbatch = torch.zeros((), device=score.device)
    if cfg.w_inbatch > 0 and scales is not None and pos_ctx is not None and pos_word is not None:
        ce_inbatch = inbatch_infonce(
            scales,
            pos_ctx[0],
            pos_ctx[1],
            pos_word[0],
            pos_word[1],
            batch.group_key,
            batch.pos_surf,
            chunk=cfg.inbatch_chunk,
        )

    collapse = torch.zeros((), device=score.device)
    if cfg.w_collapse > 0 and pos_ctx is not None:
        collapse = context_uniformity(pos_ctx[0]) + context_uniformity(pos_ctx[1])

    total = (
        ce_fused
        + cfg.w_margin * margin_loss
        + cfg.w_aux * (ce_local + ce_global)
        + cfg.w_inbatch * ce_inbatch
        + cfg.w_collapse * collapse
    )
    parts = {
        "loss": float(total.detach()),
        "ce_fused": float(ce_fused.detach()),
        "margin": float(margin_loss.detach()),
        "ce_local": float(ce_local.detach()),
        "ce_global": float(ce_global.detach()),
        "ce_inbatch": float(ce_inbatch.detach()),
        "collapse": float(collapse.detach()),
    }
    return total, parts


def top1_hits(score: torch.Tensor, batch: Batch) -> Tuple[int, int]:
    """グループ内 1 位が正解（= 先頭候補）だった件数とグループ数。"""
    mx = torch.full(
        (batch.n_group,), float("-inf"), device=score.device, dtype=score.dtype
    ).scatter_reduce(0, batch.group_of_cand, score, reduce="amax", include_self=True)
    ok = score[batch.pos_idx] >= mx
    return int(ok.sum()), int(batch.n_group)


# ---------------------------------------------------------------------------
# モデル・学習ループ
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """学習設定。"""

    d_model: int = 192
    nhead: int = 4
    dim_feedforward: int = 384
    num_layers: int = 3
    dropout: float = 0.1
    word_d_model: int = 128
    d_local: int = 64
    d_global: int = 64
    n_word_ids: int = 32768
    word_id_dropout: float = 0.4
    max_ctx: int = MAX_CTX
    max_read: int = MAX_READ
    batch_sent: int = 512
    epochs: int = 6
    lr: float = 1.0e-3
    weight_decay: float = 0.01
    warmup: float = 0.05
    grad_clip: float = 1.0
    bf16: bool = True
    easy_weight: float = 0.1
    seed: int = 42
    warm_emb: str = WARM_EMB


def build_models(vocab_size: int, cfg: TrainConfig) -> Tuple[ContextEncoder, WordEncoder]:
    """``ContextEncoder`` と ``WordEncoder`` を設定から組み立てる。"""
    ctx = ContextEncoder(
        vocab_size,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        dim_feedforward=cfg.dim_feedforward,
        num_layers=cfg.num_layers,
        max_seq_len=max(cfg.max_ctx + cfg.max_read + 8, 160),
        max_ctx=cfg.max_ctx,
        max_read=cfg.max_read,
        d_local=cfg.d_local,
        d_global=cfg.d_global,
        dropout=cfg.dropout,
        pad_id=0,
    )
    word = WordEncoder(
        vocab_size,
        d_model=cfg.word_d_model,
        d_local=cfg.d_local,
        d_global=cfg.d_global,
        n_word_ids=cfg.n_word_ids,
        max_surface_len=SURF_LEN,
        max_reading_len=READING_LEN,
        dropout=cfg.dropout,
        pad_id=0,
        word_id_dropout=cfg.word_id_dropout,
    )
    return ctx, word


def warm_start_embedding(
    ctx_enc: ContextEncoder,
    path: str,
) -> Dict[str, Any]:
    """``ContextEncoder.emb`` を既存 Stage 1 モデルの文字埋め込みで初期化する。

    ``scorer_v3.pt`` の ``encoder.embeddings.word_embeddings.weight`` は
    ``(語彙数, 384)``。これを SVD 打ち切りで ``d_model`` 次元に射影して初期値にする
    （左文脈に出る稀な漢字が、学習初期から意味のある表現を持つようにするため）。
    ファイルが無い・語彙数が違う・キーが無い場合は乱数のまま（学習は続行）。
    """
    out: Dict[str, Any] = {"path": path, "applied": False, "reason": ""}
    if not path:
        out["reason"] = "disabled"
        return out
    if not os.path.exists(path):
        out["reason"] = "missing"
        return out
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    key = "encoder.embeddings.word_embeddings.weight"
    if not isinstance(state, dict) or key not in state:
        out["reason"] = "no_embedding"
        return out
    src = state[key].detach().float()
    n_src, d_src = int(src.shape[0]), int(src.shape[1])
    n_dst, d_dst = int(ctx_enc.emb.num_embeddings), int(ctx_enc.emb.embedding_dim)
    if n_src != n_dst:
        out["reason"] = f"vocab_mismatch {n_src} != {n_dst}"
        return out
    if d_src >= d_dst:
        # 右特異ベクトルの上位 `d_dst` 本へ射影（= SVD 打ち切り）
        _u, _s, vh = torch.linalg.svd(src, full_matrices=False)
        proj = src @ vh[:d_dst].t()
    else:
        proj = torch.zeros((n_src, d_dst), dtype=src.dtype)
        proj[:, :d_src] = src
    # `nn.Embedding` の既定初期化（標準偏差 1）にスケールを戻す。射影すると
    # 行ノルムが 1/√d 程度まで落ち、既定初期化の `pos_emb`（ノルム ~√d）に
    # 埋もれて文字の情報が消える（実測で hidden の cos が 0.9999 になった）。
    std = float(proj[1:].std()) if n_src > 1 else 0.0
    if std > 1e-6:
        proj = proj / std
    with torch.no_grad():
        ctx_enc.emb.weight.copy_(proj.to(ctx_enc.emb.weight.dtype))
        if ctx_enc.emb.padding_idx is not None:
            ctx_enc.emb.weight[int(ctx_enc.emb.padding_idx)].zero_()
    out.update({"applied": True, "src_dim": d_src, "dst_dim": d_dst})
    return out


class FusionScales(torch.nn.Module):
    """``score = -prior_scale*c + logit_scale*(w_local*dl + w_global*dg)`` の重み。

    ``w_local`` / ``w_global`` は正のまま和で正規化する（凸結合）ので、
    ``logit_scale`` が全体の温度、``prior_scale`` が統計コストの効き具合になる。
    """

    def __init__(self) -> None:
        super().__init__()
        self.log_prior = torch.nn.Parameter(torch.tensor(math.log(0.2)))
        self.log_logit = torch.nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_c = torch.nn.Parameter(torch.tensor(0.0))
        self.log_f = torch.nn.Parameter(torch.tensor(0.0))
        # バッチ内 InfoNCE はクラス数が数千になるので、グループ内 CE とは
        # 温度を分ける（logit_scale=4 では softmax が平坦すぎて学習できない）。
        self.log_ib = torch.nn.Parameter(torch.tensor(math.log(25.0)))

    def mix_raw(self, dot_local: torch.Tensor, dot_global: torch.Tensor) -> torch.Tensor:
        """温度を掛ける前の内積の凸結合（`w_local` / `w_global` の比だけ使う）。"""
        w_local = torch.exp(self.log_c)
        w_global = torch.exp(self.log_f)
        return (w_local * dot_local + w_global * dot_global) / (w_local + w_global)

    def mix(self, dot_local: torch.Tensor, dot_global: torch.Tensor) -> torch.Tensor:
        """統計コスト項を除いた内積の混合（`logit_scale` 倍まで）。"""
        return torch.exp(self.log_logit) * self.mix_raw(dot_local, dot_global)

    def ib_scale(self) -> torch.Tensor:
        """バッチ内 InfoNCE の温度（クラス数に合わせて別に学ぶ）。"""
        return torch.exp(self.log_ib)

    def forward(
        self, dot_local: torch.Tensor, dot_global: torch.Tensor, stat_cost: torch.Tensor
    ) -> torch.Tensor:
        prior_scale = torch.exp(self.log_prior)
        return -prior_scale * stat_cost + self.mix(dot_local, dot_global)

    def summary(self) -> Dict[str, float]:
        with torch.no_grad():
            return {
                "prior_scale": float(torch.exp(self.log_prior)),
                "logit_scale": float(torch.exp(self.log_logit)),
                "w_local": float(torch.exp(self.log_c)),
                "w_global": float(torch.exp(self.log_f)),
                "ib_scale": float(torch.exp(self.log_ib)),
            }


def evaluate_cache(
    cache: PairCache,
    ctx_enc: ContextEncoder,
    word_enc: WordEncoder,
    scales: FusionScales,
    device: torch.device,
    *,
    max_ctx: int,
    max_read: int,
    batch_sent: int,
    limit_sent: int = 2000,
) -> Dict[str, float]:
    """検証用キャッシュでグループ内 1 位正解率を測る（fused / local / global）。"""
    was_ctx, was_word = ctx_enc.training, word_enc.training
    ctx_enc.eval()
    word_enc.eval()
    n_sent = min(cache.n_sent, limit_sent)
    hits = {"fused": 0, "local": 0, "global": 0}
    total = 0
    with torch.no_grad():
        for i in range(0, n_sent, batch_sent):
            sids = np.arange(i, min(i + batch_sent, n_sent), dtype=np.int64)
            gids = groups_of_sentences(cache, sids)
            if gids.size == 0:
                continue
            batch = assemble_batch(
                cache, gids, device, max_ctx=max_ctx, max_read=max_read
            )
            v_cl, v_cg = ctx_enc(
                batch.input_ids,
                batch.attention_mask,
                batch.read_offsets,
                batch.starts,
                batch.ends,
            )
            w_l, w_g = word_enc(
                batch.surface_ids,
                batch.surface_mask,
                batch.reading_ids,
                batch.reading_mask,
                batch.pos_ids,
                batch.prior_costs,
                batch.word_ids,
            )
            flat_l = v_cl.float().reshape(-1, v_cl.shape[-1])
            flat_g = v_cg.float().reshape(-1, v_cg.shape[-1])
            row = batch.span_row[batch.group_of_cand]
            dl = (flat_l[row] * w_l.float()).sum(-1)
            dg = (flat_g[row] * w_g.float()).sum(-1)
            score = scales(dl, dg, batch.stat_cost)
            for key, tensor in (("fused", score), ("local", dl), ("global", dg)):
                hits[key] += top1_hits(tensor, batch)[0]
            total += batch.n_group
    ctx_enc.train(was_ctx)
    word_enc.train(was_word)
    out = {f"top1_{k}": round(v / max(total, 1), 4) for k, v in hits.items()}
    out["n_group"] = total
    return out


def train_model(
    train_cache: PairCache,
    val_cache: Optional[PairCache],
    *,
    vocab_size: int,
    cfg: TrainConfig,
    out_path: str,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Dual-Encoder を学習してチェックポイントを保存する。"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx_enc, word_enc = build_models(vocab_size, cfg)
    warm = warm_start_embedding(ctx_enc, cfg.warm_emb)
    ctx_enc.to(device)
    word_enc.to(device)
    scales = FusionScales().to(device)

    params = (
        list(ctx_enc.parameters()) + list(word_enc.parameters()) + list(scales.parameters())
    )
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(train_cache.n_sent / cfg.batch_sent))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return cfg.lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t)))

    loss_cfg = LossConfig()
    use_bf16 = cfg.bf16 and device.type == "cuda"

    def log(msg: str) -> None:
        print(msg, flush=True)

    history: List[Dict[str, Any]] = []
    t_start = time.time()
    step = 0
    log(
        f"[train] device={device} groups={train_cache.n_group} sent={train_cache.n_sent} "
        f"steps/epoch={steps_per_epoch} total={total_steps} bf16={use_bf16} "
        f"batch_sent={cfg.batch_sent} easy_weight={cfg.easy_weight}"
    )
    log(f"[train] warm_emb {json.dumps(warm, ensure_ascii=False)}")
    for epoch in range(cfg.epochs):
        perm = np.random.permutation(train_cache.n_sent)
        run: Dict[str, float] = {}
        n_batch = 0
        t0 = time.time()
        for i in range(0, train_cache.n_sent, cfg.batch_sent):
            gids = groups_of_sentences(train_cache, perm[i : i + cfg.batch_sent])
            if gids.size == 0:
                continue
            batch = assemble_batch(
                train_cache,
                gids,
                device,
                max_ctx=cfg.max_ctx,
                max_read=cfg.max_read,
                easy_weight=cfg.easy_weight,
            )
            lr = lr_at(step)
            for group in opt.param_groups:
                group["lr"] = lr
            ctx_enc.train()
            word_enc.train()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                v_cl, v_cg = ctx_enc(
                    batch.input_ids,
                    batch.attention_mask,
                    batch.read_offsets,
                    batch.starts,
                    batch.ends,
                )
                w_l, w_g = word_enc(
                    batch.surface_ids,
                    batch.surface_mask,
                    batch.reading_ids,
                    batch.reading_mask,
                    batch.pos_ids,
                    batch.prior_costs,
                    batch.word_ids,
                )
            flat_l = v_cl.float().reshape(-1, v_cl.shape[-1])
            flat_g = v_cg.float().reshape(-1, v_cg.shape[-1])
            row = batch.span_row[batch.group_of_cand]
            # グループ g の文脈ベクトルは span_row[g]（= g 番目のスパン行）
            pos_row = batch.span_row
            dl = (flat_l[row] * w_l.float()).sum(-1)
            dg = (flat_g[row] * w_g.float()).sum(-1)
            score = scales(dl, dg, batch.stat_cost)
            loss, parts = dual_encoder_loss(
                score,
                dl,
                dg,
                batch,
                loss_cfg,
                scales=scales,
                pos_ctx=(flat_l[pos_row], flat_g[pos_row]),
                pos_word=(w_l.float()[batch.pos_idx], w_g.float()[batch.pos_idx]),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + v
            n_batch += 1
            step += 1
            if n_batch % 50 == 0:
                log(
                    f"[train] ep={epoch + 1} step={step}/{total_steps} lr={lr:.2e} "
                    + " ".join(
                        f"{k}={run[k] / n_batch:.4f}"
                        for k in ("loss", "ce_fused", "ce_inbatch")
                    )
                )
        msg: Dict[str, Any] = {
            "epoch": epoch + 1,
            "sec": round(time.time() - t0, 1),
            **{k: round(v / max(n_batch, 1), 4) for k, v in run.items()},
            **{f"s_{k}": round(v, 3) for k, v in scales.summary().items()},
        }
        if val_cache is not None and val_cache.n_group > 0:
            msg.update(
                evaluate_cache(
                    val_cache,
                    ctx_enc,
                    word_enc,
                    scales,
                    device,
                    max_ctx=cfg.max_ctx,
                    max_read=cfg.max_read,
                    batch_sent=cfg.batch_sent,
                )
            )
        history.append(msg)
        log(f"[valid] ep={epoch + 1} {json.dumps(msg, ensure_ascii=False)}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(
        {
            "context_encoder": ctx_enc.state_dict(),
            "word_encoder": word_enc.state_dict(),
            "scales": scales.state_dict(),
            "train_config": cfg.__dict__,
            "history": history,
            "scales_summary": scales.summary(),
            "warm_start": warm,
        },
        out_path,
    )
    log(f"[train] wrote {out_path} ({time.time() - t_start:.1f}s)")
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(
                {"history": history, "config": cfg.__dict__},
                f,
                ensure_ascii=False,
                indent=2,
            )
    return {
        "history": history,
        "scales": scales.summary(),
        "checkpoint": out_path,
        "warm_start": warm,
        "sec": round(time.time() - t_start, 1),
    }


# ---------------------------------------------------------------------------
# 書き出し（word table / ONNX）
# ---------------------------------------------------------------------------


def build_tables(
    *,
    checkpoint: str,
    lex: Any,
    vocab: CharVocab,
    pos_cache: Dict[str, int],
    word_id_map: Dict[Tuple[str, str], int],
    out_dir: str,
    topk: int = MAX_CANDIDATES,
    batch_size: int = 8192,
) -> Dict[str, Any]:
    """全辞書エントリの語ベクトルを FP32 / INT8 で書き出す。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = TrainConfig(**state["train_config"])
    _ctx_enc, word_enc = build_models(vocab.size, cfg)
    word_enc.load_state_dict(state["word_encoder"])
    word_enc.to(device).eval()

    entries = build_lexicon_entries(lex, pos_cache, word_id_map, topk=topk)
    t0 = time.time()
    builder = WordInputBuilder(
        vocab,
        max_surface_len=SURF_LEN,
        max_reading_len=READING_LEN,
        n_word_ids=cfg.n_word_ids,
    )
    table = WordEmbeddingTable.build(
        word_enc, builder, entries, batch_size=batch_size, device=device
    )
    fp32_path = os.path.join(out_dir, "word_table_fp32.npz")
    table.save(fp32_path)
    fp32_bytes = int(table.local.nbytes + table.glob.nbytes)
    n_entries = max(len(entries), 1)
    info: Dict[str, Any] = {
        "n_entries": len(entries),
        "bytes_per_word_fp32": fp32_bytes // n_entries,
        "fp32_total_mb": round(fp32_bytes / 1024 / 1024, 1),
        "build_sec": round(time.time() - t0, 1),
    }
    print(f"[table] FP32 {info['n_entries']} 件 {info['fp32_total_mb']} MB", flush=True)

    table.quantize_()
    int8_path = os.path.join(out_dir, "word_table_int8.npz")
    table.save(int8_path)
    int8_bytes = int(table.local.nbytes + table.glob.nbytes)
    info.update(
        {
            "bytes_per_word_int8": int8_bytes // n_entries,
            "int8_total_mb": round(int8_bytes / 1024 / 1024, 1),
        }
    )
    print(f"[table] INT8 {info['int8_total_mb']} MB ({int8_path})", flush=True)
    with open(os.path.join(out_dir, "word_table_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def build_cache(
    *,
    which: str,
    source: str,
    out_npz: str,
    out_meta: str,
    cache_dir: str,
    limit: int,
    offset: int,
    eval_keys: Dict[str, set],
    guard: AjimeeGuard,
    cfg: CacheConfig,
    vocab: CharVocab,
    pos_cache_path: str,
    workers: int,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """学習データをハード負例つきで構築し、``*_pairs.npz`` に統合する。"""
    if os.path.exists(out_npz) and os.path.exists(out_meta) and not rebuild:
        with open(out_meta, encoding="utf-8") as f:
            info = json.load(f)["info"]
        print(f"[cache] reuse {out_npz} {json.dumps(info, ensure_ascii=False)}", flush=True)
        return info

    t0 = time.time()
    kept: List[str] = []
    stats: Dict[str, Any] = {}
    for block in iter_sampled_lines(source, limit=limit, offset=offset):
        part, st = filter_lines(
            [block], eval_keys=eval_keys, guard=guard, max_read=cfg.max_read
        )
        kept.extend(part)
        for k, v in st.items():
            if k == "per_eval_set":
                continue
            stats[k] = stats.get(k, 0) + int(v)
        for path, v in st["per_eval_set"].items():
            key = f"excluded::{os.path.basename(path)}"
            stats[key] = stats.get(key, 0) + int(v)
    print(
        f"[leak] {which}: kept={len(kept)} "
        f"eval_excluded={stats.get('eval_excluded', 0)} "
        f"ajimee_excluded={stats.get('ajimee_excluded', 0)} "
        f"long_read={stats.get('long_read', 0)} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    print(
        "[leak] "
        + json.dumps(
            {k: v for k, v in stats.items() if k.startswith("excluded::")},
            ensure_ascii=False,
        ),
        flush=True,
    )
    print(
        "[leak] "
        + json.dumps(
            {k: v for k, v in stats.items() if k.startswith("reason::")},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not kept:
        raise SystemExit(f"[cache] {which}: 学習文が 0 件になりました")

    os.makedirs(os.path.join(cache_dir, which), exist_ok=True)
    n_workers = max(1, min(workers, os.cpu_count() or 1))
    chunk = max(1, math.ceil(len(kept) / n_workers))
    # train / valid でシャード名が衝突しないよう、種別ごとのサブディレクトリに置く
    shard_dir = os.path.join(cache_dir, which)
    tasks = [
        (i, shard_dir, kept[i * chunk : (i + 1) * chunk])
        for i in range(n_workers)
        if kept[i * chunk : (i + 1) * chunk]
    ]
    t1 = time.time()
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_worker_init, initargs=(cfg,)
    ) as ex:
        for res in ex.map(_shard_task, tasks):
            results.append(res)
            print(
                f"[cache] {os.path.basename(res['path'])} "
                f"sent={res['n_sent']} group={res['n_group']}",
                flush=True,
            )
    merged: Dict[str, int] = {}
    for res in results:
        for k, v in res["stats"].items():
            merged[k] = merged.get(k, 0) + int(v)
    print(
        f"[cache] {which} built {sum(r['n_sent'] for r in results)} 文 / "
        f"{sum(r['n_group'] for r in results)} グループ in {time.time() - t1:.1f}s",
        flush=True,
    )
    print(f"[cache] stats {json.dumps(merged, ensure_ascii=False)}", flush=True)

    pos_cache = load_pos_cache(pos_cache_path)
    all_surfaces: List[str] = []
    for res in results:
        with open(os.path.splitext(res["path"])[0] + ".json", encoding="utf-8") as f:
            all_surfaces.extend(json.load(f)["surfaces"])
    t2 = time.time()
    fill_pos_cache(pos_cache, all_surfaces)
    save_pos_cache(pos_cache_path, pos_cache)
    print(f"[cache] pos_cache {len(pos_cache)} 件 ({time.time() - t2:.1f}s)", flush=True)

    info = merge_shards(
        [res["path"] for res in results],
        out_npz,
        out_meta,
        pos_cache=pos_cache,
        vocab=vocab,
    )
    info["leak"] = {k: v for k, v in stats.items() if not k.startswith("per_")}
    info["leak"]["stats"] = merged
    with open(out_meta, encoding="utf-8") as f:
        payload = json.load(f)
    payload["info"] = info
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[cache] merged {out_npz} {json.dumps(info['leak'], ensure_ascii=False)}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Encoder 文脈付き Stage 1 の学習")
    ap.add_argument("--stage", default="all", choices=["all", "cache", "train", "export"])
    ap.add_argument("--train-jsonl", default=TRAIN_JSONL)
    ap.add_argument("--valid-jsonl", default=VALID_JSONL)
    ap.add_argument("--lexicon", default=LEXICON)
    ap.add_argument("--bigram", default=BIGRAM)
    ap.add_argument("--vocab", default=VOCAB)
    ap.add_argument("--freq-tsv", default=FREQ_TSV)
    ap.add_argument("--ajimee", default=AJIMEE)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=150000)
    ap.add_argument("--val-limit", type=int, default=2000)
    ap.add_argument(
        "--val-offset",
        type=int,
        default=DEV_OFFSET + DEV_LIMIT,
        help="valid_v3 の先頭は較正用に予約するので、検証はその次から使う",
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-word-ids", type=int, default=32768)
    ap.add_argument("--word-id-dropout", type=float, default=0.4)
    ap.add_argument("--batch-sent", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument(
        "--easy-weight",
        type=float,
        default=0.1,
        help="辞書の prior どおりで解けるグループの損失重み（prior が外れる群は 1.0）",
    )
    ap.add_argument(
        "--warm-emb",
        default=WARM_EMB,
        help="文字埋め込みの初期値に使う既存モデル（空文字で乱数初期化）",
    )
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, "cache")
    train_npz = os.path.join(out_dir, "train_pairs.npz")
    train_meta = os.path.join(out_dir, "train_pairs.json")
    val_npz = os.path.join(out_dir, "valid_pairs.npz")
    val_meta = os.path.join(out_dir, "valid_pairs.json")
    pos_cache_path = os.path.join(out_dir, "pos_cache.tsv")
    ckpt = os.path.join(out_dir, "context_scorer.pt")

    vocab = CharVocab(args.vocab)
    cache_cfg = CacheConfig(
        lexicon=args.lexicon,
        bigram=args.bigram,
        vocab=args.vocab,
        freq_tsv=args.freq_tsv,
        n_word_ids=args.n_word_ids,
    )

    tcfg = TrainConfig(
        d_model=args.d_model,
        num_layers=args.layers,
        n_word_ids=args.n_word_ids,
        word_id_dropout=args.word_id_dropout,
        max_ctx=cache_cfg.max_ctx,
        max_read=cache_cfg.max_read,
        batch_sent=args.batch_sent,
        epochs=args.epochs,
        lr=args.lr,
        bf16=not args.no_bf16,
        easy_weight=args.easy_weight,
        seed=args.seed,
        warm_emb=args.warm_emb,
    )

    if args.stage in ("all", "cache"):
        t0 = time.time()
        eval_keys, _union = load_eval_exclusions(EVAL_SETS)
        guard = build_ajimee_guard(args.ajimee)
        print(
            f"[leak] eval keys={sum(len(v) for v in eval_keys.values())} "
            f"ajimee items={guard.n_items} grams12={len(guard.grams.get(12, {}))} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        build_cache(
            which="train",
            source=args.train_jsonl,
            out_npz=train_npz,
            out_meta=train_meta,
            cache_dir=cache_dir,
            limit=args.limit,
            offset=0,
            eval_keys=eval_keys,
            guard=guard,
            cfg=cache_cfg,
            vocab=vocab,
            pos_cache_path=pos_cache_path,
            workers=args.workers,
            rebuild=args.rebuild_cache,
        )
        build_cache(
            which="valid",
            source=args.valid_jsonl,
            out_npz=val_npz,
            out_meta=val_meta,
            cache_dir=cache_dir,
            limit=args.val_limit,
            offset=args.val_offset,
            eval_keys=eval_keys,
            guard=guard,
            cfg=cache_cfg,
            vocab=vocab,
            pos_cache_path=pos_cache_path,
            workers=min(args.workers, 8),
            rebuild=args.rebuild_cache,
        )
        if args.stage == "cache":
            return

    if args.stage in ("all", "train"):
        train_cache = PairCache(train_npz, train_meta, vocab)
        val_cache = PairCache(val_npz, val_meta, vocab) if os.path.exists(val_npz) else None
        result = train_model(
            train_cache,
            val_cache,
            vocab_size=vocab.size,
            cfg=tcfg,
            out_path=ckpt,
            log_path=os.path.join(out_dir, "train_log.json"),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if args.stage == "train":
            return

    # --- 書き出し ---
    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    word_id_map = build_word_id_map(lex, args.freq_tsv, args.n_word_ids)
    with open(os.path.join(out_dir, "word_ids.tsv"), "w", encoding="utf-8") as f:
        for (reading, surface), wid in word_id_map.items():
            f.write(f"{reading}\t{surface}\t{wid}\n")
    print(f"[export] word_id_map {len(word_id_map)} 件", flush=True)

    pos_cache = load_pos_cache(pos_cache_path)
    t0 = time.time()
    fill_pos_cache(
        pos_cache, (cand.surface for cands in lex.entries.values() for cand in cands)
    )
    save_pos_cache(pos_cache_path, pos_cache)
    print(f"[export] pos_cache {len(pos_cache)} 件 ({time.time() - t0:.1f}s)", flush=True)

    table_info = build_tables(
        checkpoint=ckpt,
        lex=lex,
        vocab=vocab,
        pos_cache=pos_cache,
        word_id_map=word_id_map,
        out_dir=out_dir,
    )

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model_cfg = TrainConfig(**state["train_config"])
    ctx_enc, _word_enc = build_models(vocab.size, model_cfg)
    ctx_enc.load_state_dict(state["context_encoder"])
    ctx_enc.eval()  # dropout を止める（ONNX との数値一致を確認するため）
    onnx_path = os.path.join(out_dir, "context_encoder.onnx")
    export_context_encoder_onnx(onnx_path, ctx_enc)
    size_mb = round(os.path.getsize(onnx_path) / 1024 / 1024, 2)
    print(f"[export] {onnx_path} ({size_mb} MB)", flush=True)

    # ONNX と torch の数値一致を確認する
    from train.context_lattice_scorer import OnnxContextEncoderRunner, encode_context_input

    ctx_text = "これは文脈のテストです"
    read_text = "きょうはいいてんきですね"
    ids, read_off, _used = encode_context_input(vocab, ctx_text, read_text)
    spans = [(0, 2), (0, 4), (2, 6), (4, 9)]
    runner = OnnxContextEncoderRunner(onnx_path, threads=2)
    np_l, np_g = runner.span_vectors(ids, spans, read_off)
    with torch.no_grad():
        t_l, t_g = ctx_enc(
            torch.tensor([ids]),
            torch.ones(1, len(ids), dtype=torch.long),
            torch.tensor([read_off]),
            torch.tensor([[s for s, _ in spans]]),
            torch.tensor([[e for _, e in spans]]),
        )
    diff = float(np.abs(np_l - t_l[0].numpy()).max())
    print(f"[export] onnx vs torch max|diff|={diff:.3e}", flush=True)

    summary = {
        "checkpoint": ckpt,
        "onnx": onnx_path,
        "onnx_mb": size_mb,
        "onnx_vs_torch_max_diff": diff,
        "table": table_info,
        "history": state.get("history"),
        "scales": state.get("scales_summary"),
        "train_config": state["train_config"],
        "n_word_ids": args.n_word_ids,
    }
    with open(os.path.join(out_dir, "export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
