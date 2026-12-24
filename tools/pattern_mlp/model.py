"""オセロ用の PatternMLP 評価関数のモデル。

入力はパターン（マスの集合）の3進インデックスで、パターンごとの埋め込み表の行を
全部の対称形について足し合わせたもの（アキュムレータ）を clipped ReLU に通し、
小さな全結合層に入れる。Stockfish の NNUE にならって、

- 全結合層は石数で選ぶ（layer stack。`buckets` 個）
- 埋め込み表の行には、全結合層を通さずに出力へ足す線形の項も持たせる（PSQT に相当。
  石数のバケットごとに1つ。従来のパターン評価と同じ形）
- 活性化はすべて [0, 1] に切る（整数化したときに値の範囲が決まる）

としている。チェスと違って1手で多くのパターンが変わるので、アキュムレータは
差分更新せずに毎回足し直す（インデックスだけ差分で求める）。

arch:
- "acc":  全対称形の行を1本のアキュムレータに足してから切る
- "view": 対称変換ごと（8通り）に、パターンの行を足して切ってから、8通りを足す。
  views を 4 にすると回転の4通りだけを使う（鏡像について対称でなくなるので、
  学習のときに局面をランダムに鏡像にする）
"""
import math

import torch
from torch import nn

PATTERN_SETS = {
    # table-220710 のパターン（辺+X、横3本、隅 2x4、斜め 4〜8）
    "base": [0x02ff, 0xff00, 0xff0000, 0xff000000, 0x03030303, 0x01020408,
             0x0102040810, 0x010204081020, 0x01020408102040, 0x0102040810204080],
    # 辺に X を2つ付けたもの（回転だけの4通りで、辺ごとに両方の X を見る）
    "base2x": [0x42ff, 0xff00, 0xff0000, 0xff000000, 0x03030303, 0x01020408,
               0x0102040810, 0x010204081020, 0x01020408102040, 0x0102040810204080],
    # base に隅 3x3 を足したもの
    "base+c9": [0x02ff, 0xff00, 0xff0000, 0xff000000, 0x03030303, 0x01020408,
                0x0102040810, 0x010204081020, 0x01020408102040, 0x0102040810204080, 0x070707],
    # base に隅 3x3 と隅の三角（10マス）を足したもの
    "base+c9+t10": [0x02ff, 0xff00, 0xff0000, 0xff000000, 0x03030303, 0x01020408,
                    0x0102040810, 0x010204081020, 0x01020408102040, 0x0102040810204080, 0x070707,
                    0x0103070f],
    # さらに隅 2x5 を足したもの
    "base+c9+t10+c10": [0x02ff, 0xff00, 0xff0000, 0xff000000, 0x03030303, 0x01020408,
                        0x0102040810, 0x010204081020, 0x01020408102040, 0x0102040810204080, 0x070707,
                        0x0103070f, 0x1f1f],
    # issen-nn-evaluator の 15 パターン
    "large": [0x42ff, 0xff00, 0xff0000, 0xff000000, 0x0103070f, 0x0102040810,
              0x010204081020, 0x01020408102040, 0x0102040810204080, 0x3cbd, 0x0c0e0703,
              0x070707, 0x24ff, 0x0a060f03, 0x0202021f03],
}

# 出力（石差）をこの値で割ったものを、ネットワークの出力にする
OUT_SCALE = 16.0


def sym_ops():
    """8つの対称変換。ops[k][sq] は、マス sq を変換 k で写した先のマス"""
    ops = []
    for k in range(8):
        perm = []
        for sq in range(64):
            r, c = divmod(sq, 8)
            if k >= 4:
                c = 7 - c
            for _ in range(k % 4):
                r, c = c, 7 - r
            perm.append(r * 8 + c)
        ops.append(perm)
    return ops


def pattern_cells(mask):
    return [sq for sq in range(64) if mask >> sq & 1]


def instances(patterns, views=8):
    """(パターンの番号, 変換の番号, マスの並び) の列。マスの並びの k 番目が 3^k の桁"""
    result = []
    for j, mask in enumerate(patterns):
        for k, op in enumerate(sym_ops()[:views]):
            result.append((j, k, [op[sq] for sq in pattern_cells(mask)]))
    return result


def table_offsets(patterns):
    offsets = []
    total = 0
    for mask in patterns:
        offsets.append(total)
        total += 3 ** bin(mask).count("1")
    return offsets, total


def stone_bucket(stones, buckets):
    """石数 12〜60 を等分したバケット"""
    return torch.clamp(((stones - 12) * buckets / 49).long(), 0, buckets - 1)


class BucketLinear(nn.Module):
    """バケットごとの全結合層"""

    def __init__(self, buckets, inp, out):
        super().__init__()
        bound = 1 / math.sqrt(inp)
        self.w = nn.Parameter(torch.empty(buckets, out, inp).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(buckets, out).uniform_(-bound, bound))

    def forward(self, x, bucket):
        return torch.bmm(self.w[bucket], x.unsqueeze(2)).squeeze(2) + self.b[bucket]


class PatternMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        patterns = PATTERN_SETS[cfg["patterns"]]
        self.patterns = patterns
        self.F = cfg["front"]
        self.buckets = cfg["buckets"]
        self.psqt = cfg["psqt"]
        self.arch = cfg["arch"]
        self.act = cfg.get("act", "crelu")
        self.views = cfg.get("views", 8)
        self.mob = cfg.get("mob", True)
        # 石数の偶奇を全結合層の入力に足す
        self.parity = cfg.get("parity", False)
        # 埋め込み表を石数で分ける数（表を stages 枚持つ）
        self.stages = cfg.get("stages", 1)
        assert self.views == 8 or self.arch == "view"
        offsets, total = table_offsets(patterns)
        inst = instances(patterns, self.views)
        mat = torch.zeros(64, len(inst))
        off = torch.zeros(len(inst), dtype=torch.int64)
        for i, (j, _, cells) in enumerate(inst):
            for d, sq in enumerate(cells):
                mat[sq, i] = 3 ** d
            off[i] = offsets[j]
        self.register_buffer("mat", mat)
        self.register_buffer("off", off)
        self.total = total
        width = self.F + (self.buckets if self.psqt else 0)
        self.emb = nn.Embedding(total * self.stages, width)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        if self.psqt:
            with torch.no_grad():
                self.emb.weight[:, self.F:] = 0
        self.acc_bias = nn.Parameter(torch.full((self.F,), 0.5))
        h1, h2 = cfg["hidden"]
        self.l1 = BucketLinear(self.buckets, self.F + 3 + int(self.parity), h1)
        self.l2 = BucketLinear(self.buckets, h1, h2)
        self.l3 = BucketLinear(self.buckets, h2, 1)

    def activate(self, a):
        x = torch.clamp(a, 0.0, 1.0)
        if self.act == "screlu":
            x = x * x
        return x

    def forward(self, cells, stones, p_mob, o_mob):
        """cells: (B, 64)、値は 0（空き）・1（手番側）・2（相手）。戻り値は石差"""
        B = cells.shape[0]
        idx = (cells @ self.mat).long() + self.off
        if self.stages > 1:
            idx = idx + (stone_bucket(stones, self.stages) * self.total).unsqueeze(1)
        e = self.emb(idx)
        bucket = stone_bucket(stones, self.buckets)
        front = e[:, :, :self.F]
        if self.arch == "acc":
            x = self.activate(front.sum(1) + self.acc_bias)
        else:
            views = front.reshape(B, len(self.patterns), self.views, self.F).sum(1) + self.acc_bias
            x = self.activate(views).sum(1)
        if not self.mob:
            p_mob = o_mob = torch.zeros_like(stones)
        extra = [(stones - 36) / 32, p_mob / 16, o_mob / 16]
        if self.parity:
            extra.append(torch.remainder(stones, 2))
        extra = torch.stack(extra, 1)
        h = torch.cat([x, extra], 1)
        h = torch.clamp(self.l1(h, bucket), 0.0, 1.0)
        h = torch.clamp(self.l2(h, bucket), 0.0, 1.0)
        out = self.l3(h, bucket).squeeze(1)
        if self.psqt:
            out = out + e[:, :, self.F:].sum(1).gather(1, bucket.unsqueeze(1)).squeeze(1)
        return out * OUT_SCALE


REC = [("p", "<u8"), ("o", "<u8"), ("s", "i1"), ("pm", "u1"), ("om", "u1"), ("st", "u1")]


def load(path, dev, limit=None, pass_flip=False):
    """pattern-mlp-dataset サブコマンドの出力を読む。
    pass_flip: 手番側だけ打てない局面を、パスしたあとの局面（石差は符号を反転）に置き換える"""
    import numpy as np
    a = np.fromfile(path, dtype=np.dtype(REC), count=limit or -1)
    if pass_flip:
        m = (a["pm"] == 0) & (a["om"] > 0)
        a["p"][m], a["o"][m] = a["o"][m], a["p"][m]
        a["pm"][m], a["om"][m] = a["om"][m], a["pm"][m]
        a["s"][m] = -a["s"][m]
    return {
        "p": torch.from_numpy(a["p"].view(np.int64).copy()).to(dev),
        "o": torch.from_numpy(a["o"].view(np.int64).copy()).to(dev),
        "s": torch.from_numpy(a["s"].astype(np.float32)).to(dev),
        "pm": torch.from_numpy(a["pm"].astype(np.float32)).to(dev),
        "om": torch.from_numpy(a["om"].astype(np.float32)).to(dev),
        "st": torch.from_numpy(a["st"].astype(np.float32)).to(dev),
    }


def cells_of(p, o):
    bits = torch.arange(64, dtype=torch.int64, device=p.device)
    return (((p.unsqueeze(1) >> bits) & 1) + 2 * ((o.unsqueeze(1) >> bits) & 1)).float()


def mirror(x):
    """盤面のビット列を左右反転する"""
    x = ((x >> 1) & 0x5555555555555555) | ((x & 0x5555555555555555) << 1)
    x = ((x >> 2) & 0x3333333333333333) | ((x & 0x3333333333333333) << 2)
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0f) | ((x & 0x0f0f0f0f0f0f0f0f) << 4)
    return x


def predict(net, data, sl, augment=False):
    p, o = data["p"][sl], data["o"][sl]
    if augment:
        flip = torch.rand(len(p), device=p.device) < 0.5
        p = torch.where(flip, mirror(p), p)
        o = torch.where(flip, mirror(o), o)
    return net(cells_of(p, o), data["st"][sl], data["pm"][sl], data["om"][sl])
