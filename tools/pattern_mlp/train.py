"""PatternMLP 評価関数を学習する。

使い方:
  .venv/bin/python train.py --train ../../data/pattern_mlp/240505_train.bin \
      --valid ../../data/pattern_mlp/240505_validation.bin --out model.pt

データは `issen-rs pattern-mlp-dataset` で作ったバイナリ（局面と最終石差）。
"""
import argparse
import math
import time

import torch

from model import PatternMLP, load, predict


def rmse(net, data):
    """(全体, 石数 16〜56) の RMSE"""
    net.eval()
    se = se_mid = 0.0
    n_mid = 0
    n = len(data["s"])
    with torch.no_grad():
        for i in range(0, n, 65536):
            sl = slice(i, i + 65536)
            e2 = (predict(net, data, sl) - data["s"][sl]) ** 2
            mid = (data["st"][sl] >= 16) & (data["st"][sl] <= 56)
            se += float(e2.sum())
            se_mid += float(e2[mid].sum())
            n_mid += int(mid.sum())
    net.train()
    return math.sqrt(se / n), math.sqrt(se_mid / n_mid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patterns", default="base")
    ap.add_argument("--front", type=int, default=24)
    ap.add_argument("--hidden", type=int, nargs=2, default=[16, 16])
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--arch", default="acc", choices=["acc", "view"])
    ap.add_argument("--act", default="crelu", choices=["crelu", "screlu"])
    ap.add_argument("--no-psqt", action="store_true")
    ap.add_argument("--no-mob", action="store_true", help="着手可能数を入力に使わない")
    ap.add_argument("--views", type=int, default=8, choices=[4, 8])
    ap.add_argument("--stages", type=int, default=1, help="埋め込み表を石数で分ける数")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--init", help="このモデルから学習を続ける")
    ap.add_argument("--limit", type=int, help="学習データの先頭からこの数だけ使う")
    ap.add_argument("--min-stones", type=int, default=0, help="石数がこれ未満の局面を学習に使わない")
    ap.add_argument("--parity", action="store_true", help="石数の偶奇を全結合層の入力に足す")
    ap.add_argument("--pass-flip", action="store_true", help="手番側だけ打てない局面は、パスしたあとの局面で学習・評価する")
    ap.add_argument("--l1", type=float, default=0.0, help="埋め込み表の重みの絶対値の和に掛ける係数（L1 正則化）")
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW の weight decay（全部の重みに掛かる）")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda"
    cfg = {
        "patterns": args.patterns,
        "front": args.front,
        "hidden": args.hidden,
        "buckets": args.buckets,
        "arch": args.arch,
        "act": args.act,
        "psqt": not args.no_psqt,
        "views": args.views,
        "mob": not args.no_mob,
        "stages": args.stages,
        "parity": args.parity,
        "pass_flip": args.pass_flip,
    }
    train = load(args.train, dev, args.limit, pass_flip=args.pass_flip)
    valid = load(args.valid, dev, pass_flip=args.pass_flip)
    if args.min_stones:
        keep = train["st"] >= args.min_stones
        train = {k: v[keep] for k, v in train.items()}
    net = PatternMLP(cfg).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init)["state_dict"])
    print(cfg, f"rows {net.total}, parameters {sum(p.numel() for p in net.parameters())}", flush=True)
    n = len(train["s"])
    steps = args.epochs * (n // args.batch)
    if args.wd:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, fused=True)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    # 学習のステップだけコンパイルする（評価と保存には元の net を使う。重みは共有している）
    fast = torch.compile(net)
    start = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        # 毎ステップ CPU に読み出すと、GPU がそのつど待たされるので、GPU の上で足しておく
        total = torch.zeros((), device=dev)
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            loss = ((predict(fast, train, idx, augment=args.views == 4) - train["s"][idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            if args.l1:
                # 誤差の表示には含めない
                (loss + args.l1 * net.emb.weight.abs().sum()).backward()
            else:
                loss.backward()
            opt.step()
            sched.step()
            # 表の行は i8 で書き出すので、その範囲に収めておく（export.py の ROW_Q・PSQT_Q）
            with torch.no_grad():
                w = net.emb.weight
                w[:, :net.F].clamp_(-127 / 64, 127 / 64)
                if net.psqt:
                    w[:, net.F:].clamp_(-127 / 256, 127 / 256)
            total += loss.detach()
        all_, mid = rmse(net, valid)
        print(f"epoch {ep + 1} train {math.sqrt(float(total) / (n // args.batch)):.4f} "
              f"valid {all_:.4f} (16-56: {mid:.4f}) {time.time() - start:.0f}s", flush=True)
        torch.save({"cfg": cfg, "state_dict": net.state_dict()}, args.out)


main()
