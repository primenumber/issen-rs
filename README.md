# issen-rs

Reversi solver on Rust

## License

GPLv3

## prerequirements

issen-rs is now portable! We have confirmed that it works on x86\_64 (AMD64) and AArch64.
In environments where BMI2 is available but performs very poorly, you can specify `slow_pext` feature to use a fallback implementation that avoids `pext`, thereby mitigating performance degradation.

## Setup

prepare evaluation table

```Shell
$ wget https://poyo.me/reversi/table220710.tar.gz
$ tar xf table220710.tar.gz
```

The endgame solver (`ffobench`) and the tests need only this table.
The subcommands that play games or use the midgame search (`play`, `self-play`, `gen-record`, `midgame-match`, ...) use the PatternMLP evaluator in `pattern-mlp-dev-261224/` by default.
Its weights are not in this repository. They can be trained and exported with `tools/pattern_mlp`. The subcommands that have the `--table` option also accept `--table table-220710`.

## Build and run

```sh
cargo build --release
cargo test --release                              # Some tests are very slow, so a release build is recommended
cargo test --release test_lookup_result           # Run a single test by specifying its name
cargo test --release -p issen_core board::        # Tests for a specific module
cargo bench                                       # #[bench] functions. They are in the same test.rs as the tests.
cargo bench bench_move_ordering                   # Run a single benchmark
cargo fmt                                         # rustfmt.toml: max_width = 120
cargo run --release -- ffobench                   # FFO endgame benchmark #1-79（problem/fforum-*.obf）
cargo run --release -- ffobench -p 40-59          # Specify problem set(s)（1-19 / 20-39 / 40-59 / 60-79。Multiple sets can be specified）
cargo run --release -- ffobench -c my.toml -t 32  # Specify configuration file (TOML) and number of threads
cargo run --release -- ffobench -f problems.obf -b # Solve the problems of a file concurrently (faster in total; -c configs/pattern-mlp.toml orders moves with PatternMLP)
scripts/pgo-build.sh                               # Profile-guided build of the solver (target/pgo/release/issen-rs, about 4% faster; needs `rustup component add llvm-tools`)
cargo run --release -- <subcommand> --help
cargo run --release -- midgame-match -a default -b legacy -n 200 -t 100   # Midgame search A/B match (200 openings x 2 colors, 100ms/move)
cargo run --release -- midgame-match -a 'probcut_t = 1.5' -b default      # Override MidgameParams fields (issen_core/src/think.rs)
cargo run --release -- midgame-stats -n 3000 -d 14                         # Measure ProbCut sigma (shallow vs deep search values)
cargo run --release -- midgame-spsa -n 8000 -t 40                         # Tune MidgameParams by SPSA (log: spsa.log)
```

## Benchmark result

- Date: 2026/12/21
- Hardware: AMD Ryzen 9 7950X3D, DDR5-3600 128GB
- Environment: Windows11 WSL2(Linux 6.18.58.1-microsoft-standard-WSL2, Ubuntu 24.04.5 LTS)
- Rust: 1.102.0-nightly

FFO 40-59

|No.|empties|result|answer|move|nodes|time|NPS|
|---:|---:|---:|---:|---:|---:|:--:|---:|
|40|20|+38|+38|A2|30.2M|   0.019s|1513M/s|
|41|22| +0| +0|H4|47.0M|   0.051s|904M/s|
|42|22| +6| +6|G2|41.1M|   0.039s|1029M/s|
|43|23|-12|-12|C7|81.7M|   0.066s|1219M/s|
|44|23|-14|-14|B8|15.9M|   0.019s|796M/s|
|45|24| +6| +6|B2| 367M|   0.201s|1818M/s|
|46|24| -8| -8|B3|45.5M|   0.039s|1139M/s|
|47|25| +4| +4|G2|11.6M|   0.015s|729M/s|
|48|25|+28|+28|F6| 104M|   0.118s|875M/s|
|49|26|+16|+16|E1| 250M|   0.163s|1525M/s|
|50|26|+10|+10|D8| 911M|   0.598s|1520M/s|
|51|27| +6| +6|E2| 168M|   0.160s|1047M/s|
|52|27| +0| +0|A3| 256M|   0.238s|1071M/s|
|53|28| -2| -2|D8|1.39G|   1.079s|1290M/s|
|54|28| -2| -2|C7|2.59G|   1.697s|1527M/s|
|55|29| +0| +0|B7|5.79G|   5.597s|1035M/s|
|56|29| +2| +2|H5| 632M|   0.661s|955M/s|
|57|30|-10|-10|A6| 673M|   0.653s|1030M/s|
|58|30| +4| +4|G1| 899M|   0.821s|1093M/s|
|59|34|+64|+64|E8| 144k|   0.013s|10M/s|

[Total] elapsed: 12256487us, node count: 14318976174, NPS: 1168277351nodes/sec

FFO 60-79

|No.|empties|result|answer|move|nodes|time|NPS|
|---:|---:|---:|---:|---:|---:|:--:|---:|
|60|24|+20|+20|C2|45.8M|   0.054s|833M/s|
|61|25|-14|-14|G1| 124M|   0.129s|959M/s|
|62|27|+28|+28|E8|1.18G|   1.204s|981M/s|
|63|27| -2| -2|F2| 611M|   0.491s|1243M/s|
|64|27|+20|+20|B4|1.76G|   1.483s|1190M/s|
|65|28|+10|+10|G1|3.79G|   2.344s|1619M/s|
|66|28|+30|+30|H3|4.19G|   3.019s|1388M/s|
|67|28|+22|+22|H3|4.81G|   3.177s|1514M/s|
|68|30|+28|+28|E8|26.5G|  20.997s|1263M/s|
|69|30| +0| +0|H3|3.44G|   2.907s|1184M/s|
|70|30|-24|-24|E3| 779M|   0.841s|925M/s|
|71|31|+20|+20|D2|4.00G|   4.221s|947M/s|
|72|31|+24|+24|E1|28.9G|  42.763s|677M/s|
|73|31| -4| -4|G4|4.52G|   4.569s|989M/s|
|74|31|-30|-30|F1|94.1G|  82.869s|1136M/s|
|75|32|+14|+14|D2| 118G|  76.431s|1545M/s|
|76|32|+32|+32|A3| 223G| 210.406s|1060M/s|
|77|34|+34|+34|B7| 206G| 162.842s|1269M/s|
|78|34| +8| +8|F1|33.7G|  45.654s|739M/s|
|79|36|+64|+64|D7|17.8M|   0.170s|104M/s|

[Total] elapsed: 666580101us, node count: 760593588387, NPS: 1141038544nodes/sec
