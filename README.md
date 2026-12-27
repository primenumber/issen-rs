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
scripts/pgo-build.sh                               # Profile-guided build of the solver (target/pgo/release/issen-rs, about 2.5% faster; needs `rustup component add llvm-tools`)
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
|40|20|+38|+38|A2|29.7M|   0.029s|993M/s|
|41|22| +0| +0|H4|28.9M|   0.046s|615M/s|
|42|22| +6| +6|G2|80.4M|   0.090s|884M/s|
|43|23|-12|-12|C7| 108M|   0.111s|964M/s|
|44|23|-14|-14|D2|28.9M|   0.043s|658M/s|
|45|24| +6| +6|B2| 445M|   0.367s|1210M/s|
|46|24| -8| -8|B3| 138M|   0.140s|984M/s|
|47|25| +4| +4|G2|27.9M|   0.038s|716M/s|
|48|25|+28|+28|F6| 273M|   0.256s|1063M/s|
|49|26|+16|+16|E1| 561M|   0.447s|1253M/s|
|50|26|+10|+10|D8|1.51G|   1.324s|1143M/s|
|51|27| +6| +6|E2| 327M|   0.371s|881M/s|
|52|27| +0| +0|A3| 460M|   0.487s|943M/s|
|53|28| -2| -2|D8|1.97G|   1.905s|1035M/s|
|54|28| -2| -2|C7|5.29G|   4.277s|1237M/s|
|55|29| +0| +0|G6|9.10G|  10.118s|900M/s|
|56|29| +2| +2|H5| 836M|   1.220s|685M/s|
|57|30|-10|-10|A6|3.17G|   3.016s|1053M/s|
|58|30| +4| +4|G1|1.26G|   1.602s|790M/s|
|59|34|+64|+64|G8|2.15M|   0.018s|113M/s|

[Total] elapsed: 25916167us, node count: 25688379085, NPS: 991210586nodes/sec

FFO 60-79

|No.|empties|result|answer|move|nodes|time|NPS|
|---:|---:|---:|---:|---:|---:|:--:|---:|
|60|24|+20|+20|C2|80.8M|   0.126s|636M/s|
|61|25|-14|-14|G1| 198M|   0.230s|859M/s|
|62|27|+28|+28|E8|2.66G|   2.596s|1026M/s|
|63|27| -2| -2|F2| 935M|   0.967s|966M/s|
|64|27|+20|+20|B4|2.78G|   2.393s|1164M/s|
|65|28|+10|+10|G1|10.6G|   7.747s|1374M/s|
|66|28|+30|+30|H3|7.16G|   5.897s|1215M/s|
|67|28|+22|+22|H3|8.33G|   6.425s|1297M/s|
|68|30|+28|+28|E8|88.1G|  71.106s|1239M/s|
|69|30| +0| +0|H3|6.01G|   5.605s|1072M/s|
|70|30|-24|-24|E3|2.66G|   2.401s|1109M/s|
|71|31|+20|+20|D2|9.04G|   9.415s|960M/s|
|72|31|+24|+24|E1|81.5G|  98.429s|828M/s|
|73|31| -4| -4|G4|9.39G|  10.797s|869M/s|
|74|31|-30|-30|F1| 283G| 276.747s|1023M/s|
|75|32|+14|+14|D2| 118G|  91.965s|1285M/s|
|76|32|+32|+32|A3| 501G| 514.470s|973M/s|
|77|34|+34|+34|B7| 269G| 302.052s|892M/s|
|78|34| +8| +8|F1|77.1G| 130.383s|592M/s|
|79|36|+64|+64|D7| 105M|   0.159s|656M/s|

[Total] elapsed: 1539922235us, node count: 1479131257227, NPS: 960523345nodes/sec
