// PatternMLP 評価関数の学習と検証のためのツール
// - pattern-mlp-dataset: テキストのデータセット（gen-dataset の出力）を、学習スクリプト tools/pattern_mlp/train.py が読むバイナリにする
// - pattern-mlp-deviate: 棋譜の途中の局面からランダムな手を打って外れた局面と、その探索値のデータを作る
// - pattern-mlp-relabel: 対局の結果が値のデータセットから、値を探索の値に替えたデータを作る
// - eval-rmse: データセットの石差に対する評価関数の誤差を、石数の範囲ごとに測る
// - eval-bench: 評価関数の速度を1スレッドで測る
use crate::midgame_match::{new_searcher, num_cpus};
use crate::record::*;
use clap::ArgMatches;
use issen_core::any_eval::*;
use issen_core::bits::*;
use issen_core::board::*;
use issen_core::eval::*;
use issen_core::search::*;
use issen_core::table::*;
use issen_core::think::*;
use rand::prelude::*;
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// バイナリのデータセットの1レコードの大きさ。
/// player (u64 LE), opponent (u64 LE), 石差 (i8), 手番側の着手可能数 (u8), 相手の着手可能数 (u8), 石数 (u8)
pub const RECORD_SIZE: usize = 20;

fn load_text_dataset(path: &Path) -> Vec<(Board, i8)> {
    let mut reader = BufReader::new(File::open(path).unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let count: usize = line.trim().parse().unwrap();
    let mut dataset = Vec::with_capacity(count);
    for _ in 0..count {
        line.clear();
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }
        let mut fields = line.split_whitespace();
        let player = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let opponent = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let score: i8 = fields.next().unwrap().parse().unwrap();
        dataset.push((Board { player, opponent }, score));
    }
    dataset
}

fn load_binary_dataset(path: &Path) -> Vec<(Board, i8)> {
    let mut buf = Vec::new();
    File::open(path).unwrap().read_to_end(&mut buf).unwrap();
    buf.chunks_exact(RECORD_SIZE)
        .map(|r| {
            let player = u64::from_le_bytes(r[0..8].try_into().unwrap());
            let opponent = u64::from_le_bytes(r[8..16].try_into().unwrap());
            (Board { player, opponent }, r[16] as i8)
        })
        .collect()
}

/// 拡張子が `.txt` ならテキスト、それ以外はバイナリとして読む
pub fn load_dataset(path: &Path) -> Vec<(Board, i8)> {
    if path.extension().is_some_and(|e| e == "txt") {
        load_text_dataset(path)
    } else {
        load_binary_dataset(path)
    }
}

fn pack_record(board: Board, score: i8) -> [u8; RECORD_SIZE] {
    let mut r = [0u8; RECORD_SIZE];
    r[0..8].copy_from_slice(&board.player.to_le_bytes());
    r[8..16].copy_from_slice(&board.opponent.to_le_bytes());
    r[16] = score as u8;
    r[17] = popcnt(board.mobility_bits()) as u8;
    r[18] = popcnt(board.pass_unchecked().mobility_bits()) as u8;
    r[19] = popcnt(board.player | board.opponent) as u8;
    r
}

pub fn pattern_mlp_dataset(matches: &ArgMatches) {
    let input_path = matches.get_one::<String>("INPUT").unwrap();
    let output_path = matches.get_one::<String>("OUTPUT").unwrap();
    let dataset = load_text_dataset(Path::new(input_path));
    eprintln!("{} positions", dataset.len());
    let records: Vec<[u8; RECORD_SIZE]> = dataset
        .par_iter()
        .map(|&(board, score)| pack_record(board, score))
        .collect();
    let mut writer = BufWriter::new(File::create(output_path).unwrap());
    for r in records.iter() {
        writer.write_all(r).unwrap();
    }
}

// 局面の値（石差）を求める道具。スレッドごとに1つ持つ
struct Labeler {
    searcher: Searcher<AnyEvaluator>,
    solve_obj: SolveObj<AnyEvaluator>,
    depth: i32,
    solve_empties: i8,
}

impl Labeler {
    fn label(&mut self, board: Board) -> i8 {
        if board.is_gameover() {
            return board.score();
        }
        if popcnt(board.empty()) <= self.solve_empties {
            return solve(
                &mut self.solve_obj,
                &[],
                board,
                (-64, 64),
                false,
                0,
                Some(1),
            )
            .0;
        }
        let se = &mut self.searcher;
        let (lo, hi) = (se.evaluator.score_min(), se.evaluator.score_max());
        let mut values = [0i32; 2];
        // 浅い順に読んで、置換表に手を残す。値は深さの偶奇で偏るので、最後の2つの深さの平均を使う
        for d in (3..=self.depth + 1).filter(|d| (self.depth - d) % 2 == 0 || *d > self.depth) {
            let (v, _) = se.think(board, lo, hi, false, d * DEPTH_SCALE).unwrap();
            values[(d > self.depth) as usize] = v as i32;
        }
        let scale = 2.0 * se.evaluator.score_scale() as f64;
        ((values[0] + values[1]) as f64 / scale)
            .round()
            .clamp(-64.0, 64.0) as i8
    }
}

fn make_labelers(
    evaluator: &Arc<AnyEvaluator>,
    solve_evaluator: &Arc<AnyEvaluator>,
    depth: i32,
    solve_empties: i8,
    threads: usize,
) -> Vec<Labeler> {
    (0..threads)
        .map(|_| Labeler {
            searcher: new_searcher(evaluator, MidgameParams::default(), 64),
            solve_obj: SolveObj::new(
                Arc::new(ResCacheTable::new(64, 4096)),
                Arc::new(EvalCacheTable::new(16, 4096)),
                solve_evaluator.clone(),
                SearchParams::default(),
                0,
            ),
            depth,
            solve_empties,
        })
        .collect()
}

/// 学習データの棋譜は最善手で進めたものばかりで、悪手のあとの局面が足りない。それを補うデータを作る。
/// 棋譜の途中の局面からランダムに 1〜3 手打った局面を、完全読みか探索の値で採点する
pub fn pattern_mlp_deviate(matches: &ArgMatches) {
    let input = matches.get_one::<String>("INPUT").unwrap();
    let output = matches.get_one::<String>("OUTPUT").unwrap();
    let start_game = *matches.get_one::<usize>("start").unwrap();
    let games = *matches.get_one::<usize>("games").unwrap();
    let per_game = *matches.get_one::<usize>("per-game").unwrap();
    let depth = *matches.get_one::<i32>("depth").unwrap();
    let solve_empties = *matches.get_one::<i8>("endgame").unwrap();
    let seed = *matches.get_one::<u64>("seed").unwrap();
    let load = |name: &str| Arc::new(AnyEvaluator::load(Path::new(matches.get_one::<String>(name).unwrap())).unwrap());
    let evaluator = load("table");
    let solve_evaluator = load("solve-table");
    let lines: Vec<String> = BufReader::new(File::open(input).unwrap())
        .lines()
        .skip(start_game)
        .take(games)
        .map(|l| l.unwrap())
        .collect();
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(output)
            .unwrap(),
    );
    let threads = matches
        .get_one::<usize>("threads")
        .copied()
        .unwrap_or_else(num_cpus);
    let mut labelers = make_labelers(&evaluator, &solve_evaluator, depth, solve_empties, threads);
    let start = Instant::now();
    let mut count = 0;
    // まとまりごとに書き出す（途中で止めても、そこまでのデータが残る。続きは --start で作る）
    const CHUNK: usize = 4096;
    for (c, chunk) in lines.chunks(CHUNK).enumerate() {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let records = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for labeler in labelers.iter_mut() {
                s.spawn(|| {
                    let labeler = labeler;
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(line) = chunk.get(i) else { break };
                        let index = (start_game + c * CHUNK + i) as u64;
                        let mut rng = SmallRng::seed_from_u64(seed ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        labeler.searcher.cache_generation += 1;
                        labeler.solve_obj.cache_generation += 1;
                        let record: Record = line.parse().unwrap();
                        let boards: Vec<Board> = record
                            .timeline()
                            .unwrap()
                            .iter()
                            .map(|t| t.0)
                            .filter(|b| b.mobility_bits() != 0 && popcnt(b.player | b.opponent) >= 12)
                            .collect();
                        for &from in boards.sample(&mut rng, per_game) {
                            let deviations = match rng.random_range(0..20) {
                                0..12 => 1,
                                12..17 => 2,
                                _ => 3,
                            };
                            let mut board = from;
                            for _ in 0..deviations {
                                if let Some((next, _)) = board.next_iter().choose(&mut rng) {
                                    board = next;
                                } else if board.pass_unchecked().mobility_bits() != 0 {
                                    board = board.pass_unchecked();
                                }
                            }
                            out.push(pack_record(board, labeler.label(board)));
                        }
                    }
                    records.lock().unwrap().append(&mut out);
                });
            }
        });
        let records = records.into_inner().unwrap();
        count += records.len();
        for r in &records {
            writer.write_all(r).unwrap();
        }
        writer.flush().unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "{} games, {count} positions, {elapsed:.0}s ({:.0} positions/s)",
            (c * CHUNK + chunk.len()),
            count as f64 / elapsed
        );
    }
}

/// 対局の結果が値になっているデータセットから局面を抜き出し、値を探索の値に替えたデータを作る。
/// 同じ局面・同じ順の、値が元のままのデータも書き出すので、2つを混ぜた値で学習できる
pub fn pattern_mlp_relabel(matches: &ArgMatches) {
    let input = matches.get_one::<String>("INPUT").unwrap();
    let create = |name: &str| BufWriter::new(File::create_new(matches.get_one::<String>(name).unwrap()).unwrap());
    let mut writer = create("OUTPUT");
    let mut original_writer = create("original");
    let fraction = *matches.get_one::<f64>("fraction").unwrap();
    let depth = *matches.get_one::<i32>("depth").unwrap();
    let min_empties = *matches.get_one::<i8>("min-empties").unwrap();
    let limit = *matches.get_one::<usize>("limit").unwrap();
    let load = |name: &str| Arc::new(AnyEvaluator::load(Path::new(matches.get_one::<String>(name).unwrap())).unwrap());
    let threads = matches
        .get_one::<usize>("threads")
        .copied()
        .unwrap_or_else(num_cpus);
    let mut labelers = make_labelers(&load("table"), &load("solve-table"), depth, 0, threads);
    let mut rng = SmallRng::seed_from_u64(*matches.get_one::<u64>("seed").unwrap());
    let mut dataset = load_dataset(Path::new(input));
    dataset.retain(|_| rng.random_bool(fraction));
    dataset.truncate(limit);
    let start = Instant::now();
    let mut done = 0;
    const CHUNK: usize = 1 << 17;
    const BLOCK: usize = 64;
    for chunk in dataset.chunks(CHUNK) {
        let mut scores: Vec<i8> = chunk.iter().map(|x| x.1).collect();
        // 空きが少ない局面は、対局で完全読みをしているので、結果がそのまま正しい値になっている
        let jobs = std::sync::Mutex::new(chunk.chunks(BLOCK).zip(scores.chunks_mut(BLOCK)));
        std::thread::scope(|s| {
            for labeler in labelers.iter_mut() {
                let jobs = &jobs;
                s.spawn(move || loop {
                    let Some((positions, scores)) = jobs.lock().unwrap().next() else {
                        break;
                    };
                    labeler.searcher.cache_generation += 1;
                    for (&(board, _), score) in positions.iter().zip(scores) {
                        if popcnt(board.empty()) >= min_empties && board.mobility_bits() != 0 {
                            *score = labeler.label(board);
                        }
                    }
                });
            }
        });
        for (&(board, original), &score) in chunk.iter().zip(&scores) {
            writer.write_all(&pack_record(board, score)).unwrap();
            original_writer
                .write_all(&pack_record(board, original))
                .unwrap();
        }
        writer.flush().unwrap();
        original_writer.flush().unwrap();
        done += chunk.len();
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!("{done}/{} positions, {elapsed:.0}s", dataset.len());
    }
}

pub fn eval_rmse(matches: &ArgMatches) {
    let input_path = matches.get_one::<String>("INPUT").unwrap();
    let table = matches.get_one::<String>("table").unwrap();
    let dump = matches.get_one::<String>("dump");
    let evaluator = AnyEvaluator::load(Path::new(table)).unwrap();
    let dataset = load_dataset(Path::new(input_path));
    let scale = evaluator.score_scale() as f64;
    let start = Instant::now();
    let values: Vec<i16> = dataset
        .par_iter()
        .map(|&(board, _)| evaluator.eval(board))
        .collect();
    let elapsed = start.elapsed();
    if let Some(dump) = dump {
        // 学習スクリプトの値と突き合わせるための、評価値（i16 LE）の列
        let mut writer = BufWriter::new(File::create(dump).unwrap());
        for v in values.iter() {
            writer.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    // 石数の範囲ごとの（二乗誤差の和、絶対誤差の和、個数）
    let ranges: [(i8, i8); 7] = [
        (4, 64),
        (16, 56),
        (4, 15),
        (16, 29),
        (30, 43),
        (44, 56),
        (57, 64),
    ];
    println!("stones      count   RMSE    MAE   mean");
    for &(lo, hi) in ranges.iter() {
        let (mut se, mut ae, mut sum, mut n) = (0.0, 0.0, 0.0, 0usize);
        for (&(board, score), &v) in dataset.iter().zip(values.iter()) {
            let stones = popcnt(board.player | board.opponent);
            if stones < lo || stones > hi {
                continue;
            }
            let diff = v as f64 / scale - score as f64;
            se += diff * diff;
            ae += diff.abs();
            sum += diff;
            n += 1;
        }
        if n > 0 {
            println!(
                "{lo:2}-{hi:2} {n:10} {:6.3} {:6.3} {:+6.3}",
                (se / n as f64).sqrt(),
                ae / n as f64,
                sum / n as f64
            );
        }
    }
    eprintln!(
        "{:.1} ns/eval (all threads, wall {:.2}s)",
        elapsed.as_nanos() as f64 / dataset.len() as f64 * rayon::current_num_threads() as f64,
        elapsed.as_secs_f64()
    );
}

pub fn eval_bench(matches: &ArgMatches) {
    let input_path = matches.get_one::<String>("INPUT").unwrap();
    let count = *matches.get_one::<usize>("count").unwrap();
    let mut dataset = load_dataset(Path::new(input_path));
    dataset.retain(|(board, _)| {
        let stones = popcnt(board.player | board.opponent);
        (16..=56).contains(&stones)
    });
    dataset.truncate(count);
    // 探索の葉と同じ形: 局面ごとに、子局面をまとめて評価する
    let families: Vec<(Board, Vec<(Board, u64)>)> = dataset
        .iter()
        .map(|&(board, _)| {
            let children = board
                .next_iter()
                .map(|(next, _)| (next, next.mobility_bits()))
                .collect();
            (board, children)
        })
        .collect();
    let children_count: usize = families.iter().map(|(_, c)| c.len()).sum();
    for table in matches.get_many::<String>("table").unwrap() {
        let evaluator = AnyEvaluator::load(Path::new(table)).unwrap();
        let mut best = [f64::MAX; 2];
        let mut sum = 0i64;
        for _ in 0..5 {
            let start = Instant::now();
            for &(board, _) in dataset.iter() {
                sum += evaluator.eval(board) as i64;
            }
            best[0] = best[0].min(start.elapsed().as_nanos() as f64 / dataset.len() as f64);
            let start = Instant::now();
            let mut scores = [0i16; 64];
            for (board, children) in families.iter() {
                evaluator.eval_children(*board, children, &mut scores[..children.len()]);
                sum += scores[0] as i64;
            }
            best[1] = best[1].min(start.elapsed().as_nanos() as f64 / children_count as f64);
        }
        println!(
            "{table}: eval {:.1} ns, eval_children {:.1} ns/child (checksum {sum})",
            best[0], best[1]
        );
    }
}
