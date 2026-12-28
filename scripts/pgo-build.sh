#!/bin/bash
# プロファイルに基づく最適化（PGO）でビルドする。
#
#   scripts/pgo-build.sh
#
# 計装つきのバイナリで problem/empties25.obf（25石空きの32問）を解いてプロファイルを取り、それを使ってビルドし直す。
# できたバイナリは target/pgo/release/issen-rs（通常の target/release/issen-rs は変えない）。
# 完全読みは 32 スレッドで約 4% 速くなる（docs/search-experiments.md）。
#
# 必要なもの: llvm-profdata（`rustup component add llvm-tools`）、./pattern-mlp-dev-261224/。
# ./table-220710/ があれば、configs/pattern-linear.toml（以前のパターン評価）でもプロファイルを取る。
# 環境変数 PGO_THREADS でプロファイルを取るときのスレッド数を変えられる（既定 8。
# 計装つきのバイナリはスレッドが多いとカウンタの取り合いで極端に遅くなる）。
set -euo pipefail
cd "$(dirname "$0")/.."

PROFDATA=$(find "$(rustc --print sysroot)" -name llvm-profdata | head -1)
if [ -z "$PROFDATA" ]; then
    echo "llvm-profdata が見つかりません。rustup component add llvm-tools を実行してください" >&2
    exit 1
fi

DIR=$PWD/target/pgo
RAW=$DIR/raw
THREADS=${PGO_THREADS:-8}
rm -rf "$RAW"
mkdir -p "$RAW"

RUSTFLAGS="-C target-cpu=native -Cprofile-generate=$RAW" \
    cargo build --release --target-dir "$DIR/gen"
"$DIR/gen/release/issen-rs" ffobench -f problem/empties25.obf -t "$THREADS" > /dev/null
if [ -d table-220710 ]; then
    "$DIR/gen/release/issen-rs" ffobench -f problem/empties25.obf -t "$THREADS" -c configs/pattern-linear.toml > /dev/null
fi
"$PROFDATA" merge -o "$DIR/merged.profdata" "$RAW"

RUSTFLAGS="-C target-cpu=native -Cprofile-use=$DIR/merged.profdata" \
    cargo build --release --target-dir "$DIR"
echo "built: $DIR/release/issen-rs"
