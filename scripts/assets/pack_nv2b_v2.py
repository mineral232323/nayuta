#!/usr/bin/env python3
"""`NV2B` バンドルを version 2 の詰めたレイアウトに組み替える。

version 1 のバンドルは 1 セクションあたりの冗長性が大きく、APK に非圧縮で
入るぶんがそのまま配布容量になっていた。ここでは **値を 1 つも変えずに**
（デコード結果が完全一致する形で）次の 7 点を詰める。

| 変更 | v1 | v2 |
| --- | --- | --- |
| 読みバケット | `bucket_starts` + `bucket_counts` (u32 x 2) | `bucket_offs` (u32, N+1) |
| 表記グループ | `ortho_groups` (i32, -1 = 無し) | `ortho16` (u16, 0xffff = 無し) |
| エントリ | `entries` (16 B: sid/lid/rid/cost/sem) | `entry_words` (12 B にパック) |
| 辞書形オフセット | `l_offs` (u32 x N, 82% が空) | `l_bits` + `l_rank` + `l_vals` (疎) |
| 表記オフセット | `s_offs` (u32 x N) | `s_bases` + `s_lens` (32 件ブロック) |
| 読みオフセット | `r_offs` (u32 x N) | `r_bases` + `r_lens` (32 件ブロック) |
| 同音 residual 行 | `hr_entry_{q,scales,bias}` (全行) | `hr_rows_*` (非ゼロ行だけ) |

実測（`nayuta_v2_p6.nv2b`）: 105.87 MB -> 87.42 MB (-18.45 MB)。変換結果は
デコーダの候補列・デコードが完全一致する（読み手は version 2 も 1 も読める）。

使い方::

    python3 scripts/assets/pack_nv2b_v2.py <bundle>            # 組み替える
    python3 scripts/assets/pack_nv2b_v2.py --dry-run <bundle>  # 結果だけ表示
    python3 scripts/assets/pack_nv2b_v2.py --check <bundle>    # 検証のみ

`fetch_assets.sh` / `fetch_assets.py` が `slim_nv2b.py` の直後に呼ぶ。既に
version 2 なら何もせず 0 で終わる（冪等）。
"""

from __future__ import annotations

import argparse
import struct
import sys

MAGIC = b"NV2B"
VERSION_V1 = 1
VERSION_V2 = 2
HEADER_LEN = 32
DIR_ENTRY_LEN = 40
NAME_LEN = 16
ALIGN = 8
PARAM_COUNT = 20

#: ブロック間引きオフセットのブロックサイズ（`1 << SHIFT` 件）。
OFFSET_BLOCK_SHIFT = 5
OFFSET_BLOCK = 1 << OFFSET_BLOCK_SHIFT

#: 辞書形の有無ビットセットの rank を置く間隔（件）。読み手
#: (`crates/nayuta-decoder/src/index.rs`) の `LEMMA_RANK_SHIFT` と一致させる。
LEMMA_RANK_SHIFT = 6
LEMMA_RANK_BLOCK = 1 << LEMMA_RANK_SHIFT

#: `params` の添字（`crates/nayuta-decoder/src/bundle.rs` の `param` と一致）。
P_N_READINGS = 0
P_N_ENTRIES = 1
P_N_SURFACES = 2
P_HR_RES_DIM = 15
P_HR_VOCAB = 16

#: v1 でだけ存在するセクション（v2 では別の形に置き換わる）。
V1_ONLY = (
    "bucket_starts",
    "bucket_counts",
    "ortho_groups",
    "entries",
    "l_offs",
    "s_offs",
    "r_offs",
    "hr_entry_q",
    "hr_entry_scales",
    "hr_entry_bias",
)

#: v2 で新しく足すセクション。
V2_SECTIONS = (
    "bucket_offs",
    "ortho16",
    "entry_words",
    "l_bits",
    "l_rank",
    "l_vals",
    "s_bases",
    "s_lens",
    "r_bases",
    "r_lens",
    "hr_rows_idx",
    "hr_rows_q",
    "hr_rows_scales",
    "hr_rows_bias",
)

#: エントリをパックするときの上限（超えたらエラーにする）。
MAX_SURFACE_ID = (1 << 20) - 1
MAX_ID = (1 << 12) - 1
MAX_COST = (1 << 14) - 1
MAX_SEM = (1 << 17) - 2  # `sem_id + 1` を 17 bit に収める（-1 は 0）


class Bundle:
    """読み込み済みの `NV2B`（検証付き）。"""

    def __init__(self, data: bytes, source: str) -> None:
        self.data = data
        self.source = source
        if len(data) < HEADER_LEN:
            raise SystemExit(f"error: {source}: ヘッダが短すぎます")
        magic, version, flags, total, dir_off, n_sec, res = struct.unpack_from(
            "<4sHHQQII", data, 0
        )
        if magic != MAGIC:
            raise SystemExit(f"error: {source}: マジックが NV2B ではありません")
        if total != len(data):
            raise SystemExit(
                f"error: {source}: 総長が一致しません（ヘッダ {total} / 実長 {len(data)}）"
            )
        self.version = version
        self.flags = flags
        self.reserved = res
        self.names: list[str] = []
        self.meta: dict[str, tuple[int, int, int, int]] = {}
        for i in range(n_sec):
            base = dir_off + i * DIR_ENTRY_LEN
            if base + DIR_ENTRY_LEN > len(data):
                raise SystemExit(f"error: {source}: セクション表が範囲外です")
            raw_name = data[base : base + NAME_LEN]
            name = raw_name.split(b"\0", 1)[0].decode("ascii")
            offset, length, elem_size, rsv = struct.unpack_from("<QQII", data, base + 16)
            if offset + length > len(data):
                raise SystemExit(f"error: {source}: セクション {name} が範囲外です")
            self.names.append(name)
            self.meta[name] = (offset, length, elem_size, rsv)
        params = self.meta.get("params")
        if params is None or params[1] != PARAM_COUNT * 8:
            raise SystemExit(f"error: {source}: params セクションが不正です")
        self.params = list(struct.unpack_from(f"<{PARAM_COUNT}Q", data, params[0]))

    def has(self, name: str) -> bool:
        return name in self.meta

    def raw(self, name: str) -> bytes:
        offset, length, _elem, _rsv = self.meta[name]
        return self.data[offset : offset + length]

    def u32(self, name: str) -> list[int]:
        raw = self.raw(name)
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))

    def i32(self, name: str) -> list[int]:
        raw = self.raw(name)
        return list(struct.unpack(f"<{len(raw) // 4}i", raw))

    def i16(self, name: str) -> list[int]:
        raw = self.raw(name)
        return list(struct.unpack(f"<{len(raw) // 2}h", raw))


# --------------------------------------------------------------------------- #
# v1 -> v2 の変換
# --------------------------------------------------------------------------- #


def pack_entries_v1(entries: bytes, n_entries: int) -> tuple[bytes, list[tuple[int, int, int, int, int]]]:
    """`entries` (16 B) を `entry_words` (3 x u32) に詰める。

    - w0 = surface_id (20 bit) | left_id (12 bit)
    - w1 = right_id (12 bit) | word_cost (14 bit) | sem_id + 1 の下位 6 bit
    - w2 = sem_id + 1 の上位 32 bit
    """
    if len(entries) != n_entries * 16:
        raise SystemExit("error: entries の長さが params と一致しません")
    words = [0] * (n_entries * 3)
    decoded: list[tuple[int, int, int, int, int]] = []
    for idx, (sid, lid, rid, cost, sem) in enumerate(struct.iter_unpack("<IHHii", entries)):
        if sid > MAX_SURFACE_ID:
            raise SystemExit(f"error: surface_id が 20 bit を超えています ({sid})")
        if lid > MAX_ID or rid > MAX_ID:
            raise SystemExit(f"error: 連接 id が 12 bit を超えています ({lid}, {rid})")
        if cost < 0 or cost > MAX_COST:
            raise SystemExit(f"error: word_cost が 14 bit に収まりません ({cost})")
        if sem < -1 or sem > MAX_SEM:
            raise SystemExit(f"error: sem_id が 17 bit に収まりません ({sem})")
        packed_sem = sem + 1
        base = idx * 3
        words[base] = sid | (lid << 20)
        words[base + 1] = rid | (cost << 12) | ((packed_sem & 0x3F) << 26)
        words[base + 2] = packed_sem >> 6
        decoded.append((sid, lid, rid, cost, sem))
    raw = struct.pack(f"<{len(words)}I", *words)
    return raw, decoded


def block_offsets(offsets: list[int]) -> tuple[bytes, bytes]:
    """単調増加のオフセット列を `bases` (u32) + `lens` (u8) に分ける。"""
    n = len(offsets) - 1
    if n < 1:
        raise SystemExit("error: オフセット列が短すぎます")
    bases = [offsets[i] for i in range(0, n, OFFSET_BLOCK)]
    bases.append(offsets[n])
    lens = bytearray(n)
    for i in range(n):
        delta = offsets[i + 1] - offsets[i]
        if delta < 0 or delta > 255:
            raise SystemExit(f"error: オフセット差が u8 に収まりません ({i}: {delta})")
        lens[i] = delta
    return struct.pack(f"<{len(bases)}I", *bases), bytes(lens)


def lemma_tables(l_offs: list[int], l_bytes_len: int) -> tuple[bytes, bytes, bytes, list[tuple[int, int]]]:
    """`l_offs` を「有無ビットセット + rank + 値」に分ける。

    `l_offs` は単調増加で、空の辞書形のあいだは値が変わらない。そこで
    「辞書形を持つか」を 1 bit に、開始オフセットを詰めた配列に落とす。
    読み手は rank（1024 件ごとの累積）から添字を引く。
    """
    n_surf = len(l_offs) - 1
    bits = bytearray((n_surf + 7) // 8)
    if l_offs[0] != 0:
        raise SystemExit("error: l_offs の先頭が 0 ではありません")
    vals = [0]
    ranges: list[tuple[int, int]] = []
    for i in range(n_surf):
        start, end = l_offs[i], l_offs[i + 1]
        if end > l_bytes_len or start > end:
            raise SystemExit(f"error: l_offs が範囲外です ({i})")
        if end > start:
            bits[i >> 3] |= 1 << (i & 7)
            vals.append(end)
            ranges.append((start, end))
    if vals[-1] != l_bytes_len:
        raise SystemExit("error: 辞書形の末尾が l_bytes の長さと一致しません")

    n_rank = (n_surf + LEMMA_RANK_BLOCK - 1) // LEMMA_RANK_BLOCK + 1
    rank: list[int] = []
    total = 0
    for block in range(n_rank):
        rank.append(total)
        start = block << LEMMA_RANK_SHIFT
        end = min(start + LEMMA_RANK_BLOCK, n_surf)
        for i in range(start, end):
            total += (bits[i >> 3] >> (i & 7)) & 1
    return (
        bytes(bits),
        struct.pack(f"<{len(rank)}I", *rank),
        struct.pack(f"<{len(vals)}I", *vals),
        ranges,
    )


def sparse_rows(bundle: Bundle, hr_vocab: int, hr_res_dim: int) -> tuple[bytes, bytes, bytes, bytes, list[int]]:
    """`hr_entry_{q,scales,bias}` を非ゼロ行だけに間引く。"""
    q = bundle.raw("hr_entry_q")
    scales = bundle.raw("hr_entry_scales")
    bias = bundle.raw("hr_entry_bias")
    row_bytes = hr_res_dim
    if len(q) != hr_vocab * row_bytes:
        raise SystemExit("error: hr_entry_q の長さが params と一致しません")
    if len(scales) != hr_vocab * 2 or len(bias) != hr_vocab * 2:
        raise SystemExit("error: hr_entry_scales/bias の長さが params と一致しません")
    keep: list[int] = []
    out_q = bytearray()
    out_scales = bytearray()
    out_bias = bytearray()
    for i in range(hr_vocab):
        row = q[i * row_bytes : (i + 1) * row_bytes]
        scale = scales[i * 2 : i * 2 + 2]
        b = bias[i * 2 : i * 2 + 2]
        if not any(row) and scale == b"\0\0" and b == b"\0\0":
            continue
        keep.append(i)
        out_q += row
        out_scales += scale
        out_bias += b
    idx = struct.pack(f"<{len(keep)}I", *keep)
    return idx, bytes(out_q), bytes(out_scales), bytes(out_bias), keep


def build_v2(bundle: Bundle) -> tuple[bytes, dict[str, str]]:
    n_readings = bundle.params[P_N_READINGS]
    n_entries = bundle.params[P_N_ENTRIES]
    n_surfaces = bundle.params[P_N_SURFACES]
    hr_vocab = bundle.params[P_HR_VOCAB]
    hr_res_dim = bundle.params[P_HR_RES_DIM]

    starts = bundle.u32("bucket_starts")
    counts = bundle.u32("bucket_counts")
    if len(starts) != n_readings or len(counts) != n_readings:
        raise SystemExit("error: bucket_starts/counts の長さが params と一致しません")
    bucket_offs = list(starts) + [n_entries]
    for i in range(n_readings):
        if starts[i] + counts[i] != bucket_offs[i + 1]:
            raise SystemExit(f"error: バケット {i} が連続していません")
    if bucket_offs[n_readings] != n_entries:
        raise SystemExit("error: バケット末尾が n_entries と一致しません")

    ortho = bundle.i32("ortho_groups")
    if len(ortho) != n_entries:
        raise SystemExit("error: ortho_groups の長さが params と一致しません")
    ortho_raw = bytearray(n_entries * 2)
    for i, group in enumerate(ortho):
        if group > 0xFFFE:
            raise SystemExit(f"error: ortho_group が u16 に収まりません ({group})")
        value = 0xFFFF if group < 0 else group
        struct.pack_into("<H", ortho_raw, i * 2, value)

    entry_words, entries_decoded = pack_entries_v1(bundle.raw("entries"), n_entries)

    l_bits, l_rank, l_vals, lemma_ranges = lemma_tables(bundle.u32("l_offs"), len(bundle.raw("l_bytes")))
    s_bases, s_lens = block_offsets(bundle.u32("s_offs"))
    r_bases, r_lens = block_offsets(bundle.u32("r_offs"))
    hr_idx, hr_q, hr_scales, hr_bias, hr_keep = sparse_rows(bundle, hr_vocab, hr_res_dim)

    replaced = {
        "bucket_offs": (struct.pack(f"<{len(bucket_offs)}I", *bucket_offs), 4),
        "ortho16": (bytes(ortho_raw), 2),
        "entry_words": (entry_words, 4),
        "l_bits": (l_bits, 1),
        "l_rank": (l_rank, 4),
        "l_vals": (l_vals, 4),
        "s_bases": (s_bases, 4),
        "s_lens": (s_lens, 1),
        "r_bases": (r_bases, 4),
        "r_lens": (r_lens, 1),
        "hr_rows_idx": (hr_idx, 4),
        "hr_rows_q": (hr_q, 1),
        "hr_rows_scales": (hr_scales, 2),
        "hr_rows_bias": (hr_bias, 2),
    }

    # セクションの並び: v1 の並びを保ちつつ、置き換えた位置に v2 のセクションを入れる。
    order: list[str] = []
    emitted: set[str] = set()
    for name in bundle.names:
        if name in V1_ONLY:
            if name == "bucket_starts":
                order.append("bucket_offs")
            elif name == "ortho_groups":
                order.append("ortho16")
            elif name == "entries":
                order.append("entry_words")
            elif name == "l_offs":
                order.extend(["l_bits", "l_rank", "l_vals"])
            elif name == "s_offs":
                order.extend(["s_bases", "s_lens"])
            elif name == "r_offs":
                order.extend(["r_bases", "r_lens"])
            elif name == "hr_entry_q":
                order.extend(["hr_rows_idx", "hr_rows_q", "hr_rows_scales", "hr_rows_bias"])
            emitted.update(order)
            continue
        if name in ("hr_entry_scales", "hr_entry_bias"):
            continue
        order.append(name)
        emitted.add(name)
    missing = [name for name in V2_SECTIONS if name not in order]
    if missing:
        raise SystemExit(f"error: 生成できていないセクションがあります: {missing}")

    sections: list[tuple[str, bytes, int]] = []
    for name in order:
        if name in replaced:
            raw, elem = replaced[name]
            sections.append((name, raw, elem))
        else:
            offset, length, elem, _rsv = bundle.meta[name]
            sections.append((name, bundle.data[offset : offset + length], elem))

    new_data = assemble(sections, bundle.params, bundle.flags, bundle.reserved)

    # 変換の自己検算: v2 を読み直して v1 と同じ値になることを確かめる。
    check = Bundle(new_data, "(v2)")
    verify_round_trip(
        bundle,
        check,
        entries_decoded,
        lemma_ranges,
        hr_keep,
        n_readings,
        n_surfaces,
    )
    stats = {
        "v1": f"{len(bundle.data) / 1e6:.2f} MB",
        "v2": f"{len(new_data) / 1e6:.2f} MB",
    }
    return new_data, stats


def decode_lemma(check: Bundle, n_surfaces: int) -> list[tuple[int, int]]:
    """v2 の疎な辞書形テーブルから (start, end) を復元する。"""
    bits = check.raw("l_bits")
    rank = check.u32("l_rank")
    vals = check.u32("l_vals")
    out: list[tuple[int, int]] = []
    cursor = 0
    for i in range(n_surfaces):
        if not (bits[i >> 3] >> (i & 7)) & 1:
            continue
        block = i >> LEMMA_RANK_SHIFT
        base = block << LEMMA_RANK_SHIFT
        count = rank[block]
        for j in range(base, i):
            count += (bits[j >> 3] >> (j & 7)) & 1
        out.append((vals[count], vals[count + 1]))
        cursor += 1
    return out


def verify_round_trip(
    before: Bundle,
    after: Bundle,
    entries_decoded: list[tuple[int, int, int, int, int]],
    lemma_ranges: list[tuple[int, int]],
    hr_keep: list[int],
    n_readings: int,
    n_surfaces: int,
) -> None:
    if after.version != VERSION_V2:
        raise SystemExit("error: バージョンが 2 になっていません")
    for name in after.names:
        if name in V1_ONLY:
            raise SystemExit(f"error: v1 専用セクション {name} が残っています")
    # パラメータは不変。
    if before.params != after.params:
        raise SystemExit("error: params が変わりました")
    # エントリ
    words = after.u32("entry_words")
    if len(words) != len(entries_decoded) * 3:
        raise SystemExit("error: entry_words の長さが違います")
    for idx, want in enumerate(entries_decoded):
        w0, w1, w2 = words[idx * 3 : idx * 3 + 3]
        got = (
            w0 & 0xFFFFF,
            w0 >> 20,
            w1 & 0xFFF,
            (w1 >> 12) & 0x3FFF,
            ((w1 >> 26) | (w2 << 6)) - 1,
        )
        if got != want:
            raise SystemExit(f"error: エントリ {idx} が一致しません {got} != {want}")
    # バケット
    offs = after.u32("bucket_offs")
    starts = before.u32("bucket_starts")
    counts = before.u32("bucket_counts")
    if offs[:n_readings] != starts or offs[n_readings] != sum_buckets(counts, starts):
        raise SystemExit("error: bucket_offs が一致しません")
    # 表記グループ
    ortho16 = struct.unpack(f"<{after.meta['ortho16'][1] // 2}H", after.raw("ortho16"))
    for i, group in enumerate(before.i32("ortho_groups")):
        want = -1 if ortho16[i] == 0xFFFF else ortho16[i]
        if want != group:
            raise SystemExit(f"error: ortho_group {i} が一致しません")
    # 辞書形
    if decode_lemma(after, n_surfaces) != lemma_ranges:
        raise SystemExit("error: 辞書形テーブルが一致しません")
    # 文字列オフセット
    for bases_name, lens_name, offsets_name, count, data_name in (
        ("s_bases", "s_lens", "s_offs", n_surfaces, "s_bytes"),
        ("r_bases", "r_lens", "r_offs", n_readings, "r_bytes"),
    ):
        bases = after.u32(bases_name)
        lens = after.raw(lens_name)
        offset = 0
        got = [0] * (count + 1)
        for i in range(count):
            if (i & (OFFSET_BLOCK - 1)) == 0:
                offset = bases[i >> OFFSET_BLOCK_SHIFT]
            got[i] = offset
            offset += lens[i]
        got[count] = bases[-1]
        if got != before.u32(offsets_name):
            raise SystemExit(f"error: {offsets_name} が一致しません")
        if got[count] != len(after.raw(data_name)):
            raise SystemExit(f"error: {data_name} の長さが一致しません")
    # 同音 residual
    idx = after.u32("hr_rows_idx")
    if idx != hr_keep:
        raise SystemExit("error: hr_rows_idx が一致しません")
    q = after.raw("hr_rows_q")
    scales = after.raw("hr_rows_scales")
    bias = after.raw("hr_rows_bias")
    before_q = before.raw("hr_entry_q")
    before_s = before.raw("hr_entry_scales")
    before_b = before.raw("hr_entry_bias")
    row_bytes = struct.unpack("<Q", after.raw("params")[15 * 8 : 16 * 8])[0]
    for slot, row in enumerate(hr_keep):
        if q[slot * row_bytes : (slot + 1) * row_bytes] != before_q[row * row_bytes : (row + 1) * row_bytes]:
            raise SystemExit(f"error: hr_rows_q の行 {row} が一致しません")
        if scales[slot * 2 : slot * 2 + 2] != before_s[row * 2 : row * 2 + 2]:
            raise SystemExit(f"error: hr_rows_scales の行 {row} が一致しません")
        if bias[slot * 2 : slot * 2 + 2] != before_b[row * 2 : row * 2 + 2]:
            raise SystemExit(f"error: hr_rows_bias の行 {row} が一致しません")


def sum_buckets(counts: list[int], starts: list[int]) -> int:
    """バケット列の末尾（= エントリ数）。"""
    if not counts:
        raise SystemExit("error: バケットが空です")
    return starts[-1] + counts[-1]


def assemble(
    sections: list[tuple[str, bytes, int]], params: list[int], flags: int, reserved: int
) -> bytes:
    """セクション列から `NV2B` (version 2) を組み立てる。"""
    n_sec = len(sections)
    dir_offset = HEADER_LEN
    data_start = (dir_offset + n_sec * DIR_ENTRY_LEN + ALIGN - 1) // ALIGN * ALIGN

    offsets: list[int] = []
    bodies: list[bytes] = []
    cursor = data_start
    for _name, raw, _elem in sections:
        pad = (-len(raw)) % ALIGN
        offsets.append(cursor)
        bodies.append(raw + b"\0" * pad)
        cursor += len(raw) + pad

    out = bytearray()
    out += MAGIC
    out += struct.pack("<HHQQII", VERSION_V2, flags, cursor, dir_offset, n_sec, reserved)
    for (name, raw, elem), offset in zip(sections, offsets):
        encoded = name.encode("ascii")[:NAME_LEN].ljust(NAME_LEN, b"\0")
        out += encoded
        out += struct.pack("<QQII", offset, len(raw), elem, 0)
    out += b"\0" * (data_start - len(out))
    for body in bodies:
        out += body
    if len(out) != cursor:
        raise SystemExit("error: 組み立てた長さが合いません")
    # `params` は位置が動くので、組み立て後に中身を書き戻す。
    params_index = [name for name, _raw, _elem in sections].index("params")
    params_bytes = struct.pack(f"<{PARAM_COUNT}Q", *params)
    if len(params_bytes) != sections[params_index][1].__len__():
        raise SystemExit("error: params の長さが変わりました")
    start = offsets[params_index]
    out[start : start + len(params_bytes)] = params_bytes
    return bytes(out)


def use_utf8_stdio() -> None:
    """日本語のログを Windows（cp1252）でも落とさずに出す。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str]) -> int:
    use_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="nayuta_v2_*.nv2b")
    parser.add_argument("--dry-run", action="store_true", help="書き換えずに結果だけ表示")
    parser.add_argument("--check", action="store_true", help="整合性の検証だけ行う")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    with open(args.bundle, "rb") as handle:
        data = handle.read()
    bundle = Bundle(data, args.bundle)

    if bundle.version == VERSION_V2:
        if args.check:
            print(f"ok: {args.bundle} は version 2 です")
        elif not args.quiet:
            print(f"==> {args.bundle}: 既に version 2 です")
        return 0
    if bundle.version != VERSION_V1:
        raise SystemExit(f"error: {args.bundle}: 未対応のバージョン {bundle.version}")

    if args.check:
        # v1 のまま: 変換できるかだけ確かめる（書き換えない）。
        build_v2(bundle)
        print(f"ok: {args.bundle} は version 2 に変換できます")
        return 0

    new_data, stats = build_v2(bundle)
    if not args.quiet:
        print(f"==> {args.bundle}: NV2B v1 -> v2 ({stats['v1']} -> {stats['v2']})")

    if args.dry_run:
        if not args.quiet:
            print("    --dry-run のため書き換えていません")
        return 0

    tmp = args.bundle + ".v2.tmp"
    with open(tmp, "wb") as handle:
        handle.write(new_data)
    import os

    os.replace(tmp, args.bundle)
    if not args.quiet:
        print(f"    書き換え完了: {stats['v2']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
