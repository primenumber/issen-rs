"""学習したモデルを整数にして、issen-rs の PatternMlpEvaluator が読むディレクトリに書き出す。

使い方:
  .venv/bin/python export.py model.pt <出力ディレクトリ> [--check valid.bin [--dump values.i16]]

--check を付けると、整数化した評価値（Rust の実装と同じ計算）の誤差を測る。
--dump はその評価値（smooth_val を通す前の値を i16 に切ったもの）を書き出す。
`issen-rs eval-rmse --dump` の出力と一致する（石差 ±63 の外を除く）。

出力:
- pattern_mlp.json: 構成と、パターンの対称形ごとのマスの並び・表の先頭の行。対称形は
  アキュムレータごとに並べてあり、groups がそれぞれの個数（arch が acc なら1本、view なら8本）
- weights.bin: 重み（リトルエンディアン）。順に
  - 埋め込み表: 行ごとに i8 × row_width（アキュムレータ front 個、線形の項 buckets 個、残りは 0）
  - アキュムレータのバイアス: i16 × front
  - バケットごとに: W1 (i16, hidden1 × (front + extras)), b1 (i32 × hidden1),
    W2 (i16, hidden2 × hidden1), b2 (i32 × hidden2), W3 (i16 × hidden2), b3 (i32)

整数化（QA = 256、QW は層ごとに 2^shift）:
- アキュムレータ: 表の行は値 × 64（i8 に切る）。和を4倍してバイアス（値 × QA）を足す。切る範囲は [0, QA]。activation が screlu なら、切った値 c を (c × c) >> 8 にする
- 追加の入力: (石数 - 36) × 8, 手番側の着手可能数 × 16, 相手の着手可能数 × 16
- 全結合層: 重み × QW、バイアス × QA × QW。出力は (和 + QW/2) >> shift を [0, QA] に切る
- 出力層: 重み × OUT_SCALE × QW、バイアス × OUT_SCALE × QA × QW。(和 + QW/2) >> shift が 1/256 石単位
- 線形の項: 値 × OUT_SCALE × 16（1/16 石単位。i8 に切る）。和を 16 倍して出力に足す
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from model import PatternMLP, OUT_SCALE, PATTERN_SETS, load, pattern_cells, sym_ops, stone_bucket, table_offsets

QA = 256
ROW_Q = 64
PSQT_Q = 16


def fold(patterns, emb):
    """同じマスの集合を覆う対称形の表を1つにまとめる。

    戻り値: (表の列, [(マスの並び, 表の番号)])。表は内容が同じなら共有する
    """
    offsets, _ = table_offsets(patterns)
    ops = sym_ops()
    tables = []
    inst = []
    for j, mask in enumerate(patterns):
        base = pattern_cells(mask)
        n = len(base)
        size = 3 ** n
        e = emb[offsets[j]:offsets[j] + size]
        # digits[I, i]: インデックス I の 3^i の桁
        digits = (np.arange(size)[:, None] // 3 ** np.arange(n)[None, :]) % 3
        groups = {}
        for op in ops:
            cells = [op[sq] for sq in base]
            groups.setdefault(frozenset(cells), []).append(cells)
        first = len(tables)
        for members in groups.values():
            canon = members[0]
            table = np.zeros_like(e)
            for cells in members:
                # cells[i] が canon の何番目か
                perm = [canon.index(sq) for sq in cells]
                idx = (digits[:, perm] * 3 ** np.arange(n)[None, :]).sum(1)
                table += e[idx]
            for t in range(first, len(tables)):
                if np.array_equal(tables[t], table):
                    inst.append((canon, t))
                    break
            else:
                tables.append(table)
                inst.append((canon, len(tables) - 1))
    return tables, inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--check")
    ap.add_argument("--dump")
    ap.add_argument("--merge", type=int, default=9,
                    help="小さいパターン2つを、合わせてこのマス数以下なら1つの表にまとめる（0 でまとめない）")
    ap.add_argument("--shifts", type=int, nargs=3, default=[9, 9, 8],
                    help="全結合層3つの重みの倍率（2 の何乗か）")
    args = ap.parse_args()
    saved = torch.load(args.model, map_location="cpu")
    cfg = saved["cfg"]
    assert cfg["psqt"] and cfg.get("mob", True)
    screlu = cfg["act"] == "screlu"
    net = PatternMLP(cfg)
    net.load_state_dict(saved["state_dict"])
    sd = {k: v.double().numpy() for k, v in net.state_dict().items()}
    F, B = cfg["front"], cfg["buckets"]
    h1, h2 = cfg["hidden"]
    patterns = PATTERN_SETS[cfg["patterns"]]
    row_width = (F + B + 31) // 32 * 32

    # 表を石数で分けたモデルは、表ごとに同じ手順で行を作って並べる
    stages = cfg.get("stages", 1)
    emb_rows = len(sd["emb.weight"]) // stages
    blocks = []
    clipped = 0
    for stage in range(stages):
        emb = sd["emb.weight"][stage * emb_rows:(stage + 1) * emb_rows]
        if cfg["arch"] == "acc":
            tables, inst = fold(patterns, emb)
            groups = [len(inst)]
        else:
            # 対称変換ごとにアキュムレータを分けるので、対称形の表はまとめられない。
            # 代わりに、小さいパターン2つを1つの表にまとめる（同じアキュムレータに足す行どうしなので、
            # 2つのインデックスの組で引く表に和を入れておけば、引く行が1つ減る）
            offsets, total = table_offsets(patterns)
            bounds = offsets + [total]
            parts = [([mask_cells], emb[bounds[j]:bounds[j + 1]])
                     for j, mask_cells in enumerate(pattern_cells(mask) for mask in patterns)]
            while len(parts) >= 2:
                parts.sort(key=lambda part: len(part[1]))
                (cells_a, table_a), (cells_b, table_b) = parts[0], parts[1]
                if len(table_a) * len(table_b) > 3 ** args.merge:
                    break
                # インデックスは a の分が下の桁
                merged = (table_a[None, :, :] + table_b[:, None, :]).reshape(len(table_a) * len(table_b), -1)
                parts = [(cells_a + cells_b, merged)] + parts[2:]
            tables = [table for _, table in parts]
            views = cfg.get("views", 8)
            inst = [([op[sq] for cells in cell_groups for sq in cells], j)
                    for op in sym_ops()[:views] for j, (cell_groups, _) in enumerate(parts)]
            groups = [len(parts)] * views
        bias_q = np.round(sd["acc_bias"] * QA).astype(np.int64)
        rows = []
        starts = []
        for table in tables:
            q = np.zeros((len(table), row_width), dtype=np.int64)
            front = np.round(table[:, :F] * ROW_Q)
            psqt = np.round(table[:, F:] * OUT_SCALE * PSQT_Q)
            clipped += int((np.abs(front) > 127).sum()) + int((np.abs(psqt) > 127).sum())
            q[:, :F] = np.clip(front, -127, 127)
            q[:, F:F + B] = np.clip(psqt, -127, 127)
            starts.append(sum(len(r) for r in rows))
            rows.append(q)
        blocks.append(np.concatenate(rows))
    stage_rows = len(blocks[0])
    rows = np.concatenate(blocks)
    print(f"instances {len(inst)}, tables {len(tables)}, stages {stages}, rows {len(rows)}, row width {row_width}, "
          f"{rows.nbytes // 8 / 2 ** 20:.1f} MiB; entries clipped to i8: {clipped}")

    def qw(w, scale):
        q = np.round(w * scale)
        assert np.abs(q).max() <= 32767, "weight out of i16"
        return q.astype(np.int64)

    s1, s2, s3 = args.shifts
    q1, q2, q3 = 1 << s1, 1 << s2, 1 << s3
    w1 = qw(sd["l1.w"], q1)
    b1 = np.round(sd["l1.b"] * QA * q1).astype(np.int64)
    w2 = qw(sd["l2.w"], q2)
    b2 = np.round(sd["l2.b"] * QA * q2).astype(np.int64)
    w3 = qw(sd["l3.w"][:, 0, :], OUT_SCALE * q3)
    b3 = np.round(sd["l3.b"][:, 0] * OUT_SCALE * QA * q3).astype(np.int64)
    # 和が i32 に収まることを確かめる。入力の最大は、アキュムレータが QA × グループ数、
    # 石数が 28 × 8、着手可能数が 33 × 16（多めに見積もる）、全結合層の出力が QA
    parity = cfg.get("parity", False)
    pass_flip = cfg.get("pass_flip", False)
    x1 = np.array([QA * len(groups)] * F + [28 * 8, 33 * 16, 33 * 16] + [QA] * parity)
    bound = max(
        (np.abs(w1) * x1).sum(2).max() + np.abs(b1).max(),
        np.abs(w2).sum(2).max() * QA + np.abs(b2).max(),
        np.abs(w3).sum(1).max() * QA + np.abs(b3).max(),
    )
    assert bound < 2 ** 31 - 2 ** 16, "sum out of i32"
    print(f"max |w|: {np.abs(w1).max()} {np.abs(w2).max()} {np.abs(w3).max()}, max |sum| {bound / 2 ** 31:.3f} of i32")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pattern_mlp.json"), "w") as f:
        json.dump({
            "format": 2,
            "front": F,
            "hidden": [h1, h2],
            "buckets": B,
            "row_width": row_width,
            "weight_shifts": args.shifts,
            "activation": cfg["act"],
            "rows": stage_rows,
            "stages": stages,
            "extras": 3 + int(parity),
            "pass_flip": pass_flip,
            "groups": groups,
            "patterns": [f"{p:016x}" for p in patterns],
            "instances": [{"cells": cells, "offset": starts[t]} for cells, t in inst],
        }, f)
    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        f.write(rows.astype("i1").tobytes())
        f.write(bias_q.astype("<i2").tobytes())
        for k in range(B):
            f.write(w1[k].astype("<i2").tobytes())
            f.write(b1[k].astype("<i4").tobytes())
            f.write(w2[k].astype("<i2").tobytes())
            f.write(b2[k].astype("<i4").tobytes())
            f.write(w3[k].astype("<i2").tobytes())
            f.write(b3[k:k + 1].astype("<i4").tobytes())

    if not args.check:
        return
    dev = "cuda"
    data = load(args.check, dev, pass_flip=pass_flip)
    t = lambda a: torch.from_numpy(a).to(dev)
    rows_t, bias_t = t(rows), t(bias_q)
    w1_t, b1_t, w2_t, b2_t, w3_t, b3_t = t(w1), t(b1), t(w2), t(b2), t(w3), t(b3)
    mat = torch.zeros(64, len(inst), dtype=torch.float64)
    off = torch.zeros(len(inst), dtype=torch.int64)
    for i, (cells, tbl) in enumerate(inst):
        for d, sq in enumerate(cells):
            mat[sq, i] = 3 ** d
        off[i] = starts[tbl]
    mat, off = mat.to(dev), off.to(dev)
    bits = torch.arange(64, dtype=torch.int64, device=dev)
    out = []
    for i in range(0, len(data["s"]), 65536):
        sl = slice(i, i + 65536)
        p, o = data["p"][sl], data["o"][sl]
        cells = (((p.unsqueeze(1) >> bits) & 1) + 2 * ((o.unsqueeze(1) >> bits) & 1)).double()
        stones = data["st"][sl].long()
        idx = (cells @ mat).long() + off + (stone_bucket(stones, stages) * stage_rows).unsqueeze(1)
        e = rows_t[idx]
        bucket = stone_bucket(stones, B)
        x = torch.zeros(len(p), F, dtype=torch.int64, device=dev)
        start = 0
        for g in groups:
            c = torch.clamp(e[:, start:start + g, :F].sum(1) * (QA // ROW_Q) + bias_t, 0, QA)
            x += (c * c) >> 8 if screlu else c
            start += g
        acc = e.sum(1)
        extra = [(stones - 36) * 8, data["pm"][sl].long() * 16, data["om"][sl].long() * 16]
        if parity:
            extra.append((stones & 1) * QA)
        extra = torch.stack(extra, 1)
        h = torch.cat([x, extra], 1)
        h = torch.clamp(((w1_t[bucket] * h.unsqueeze(1)).sum(2) + b1_t[bucket] + q1 // 2) >> s1, 0, QA)
        h = torch.clamp(((w2_t[bucket] * h.unsqueeze(1)).sum(2) + b2_t[bucket] + q2 // 2) >> s2, 0, QA)
        y = ((w3_t[bucket] * h).sum(1) + b3_t[bucket] + q3 // 2) >> s3
        psqt = acc[:, F:F + B].gather(1, bucket.unsqueeze(1)).squeeze(1)
        out.append(y + (256 // PSQT_Q) * psqt)
    out = torch.cat(out)
    err = out.double() / 256 - data["s"].double()
    mid = (data["st"] >= 16) & (data["st"] <= 56)
    print(f"quantized rmse {math.sqrt(float((err ** 2).mean())):.4f} "
          f"(16-56: {math.sqrt(float((err[mid] ** 2).mean())):.4f})")
    if args.dump:
        out.clamp(-32768, 32767).cpu().numpy().astype("<i2").tofile(args.dump)


main()
