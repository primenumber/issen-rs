#![cfg_attr(test, feature(test))]
mod book;
mod compression;
mod midgame_match;
mod pattern_mlp_tools;
mod play;
mod record;
mod remote;
mod selfplay;
mod serializer;
mod sparse_mat;
mod spsa;
mod train;

use crate::book::*;
use crate::compression::*;
use crate::midgame_match::*;
use crate::pattern_mlp_tools::*;
use crate::play::*;
use crate::remote::*;
use crate::selfplay::*;
use crate::serializer::*;
use crate::spsa::*;
use crate::train::*;
use clap::{value_parser, Arg, ArgAction, ArgMatches, Command};
use issen_core::board::*;
use issen_core::eval::*;
use issen_core::hand::Hand;
use issen_core::search::*;
use issen_core::setup::*;
use reqwest::Client;
use std::fs::File;
use std::io::prelude::*;
use std::io::BufReader;
use std::path::Path;
use std::str;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn to_si(x: usize) -> String {
    if x == 0 {
        return "0".to_string();
    }
    let mut digits = 0;
    let mut y = x;
    while y > 0 {
        digits += 1;
        y /= 10;
    }
    if digits <= 3 {
        return format!("{}", x);
    }
    let mut x3 = x;
    for _ in 3..digits {
        x3 /= 10;
    }
    const SI: &str = " kMGTP";
    let base1000_digits = (digits - 1) / 3;
    let prefix = SI.chars().nth(base1000_digits).unwrap();
    match digits % 3 {
        0 => format!("{}{}", x3, prefix),
        1 => format!("{}.{:02}{}", x3 / 100, x3 % 100, prefix),
        2 => format!("{}.{}{}", x3 / 10, x3 % 10, prefix),
        _ => panic!(),
    }
}

struct Stat {
    nodes: usize,
    correct: bool,
}

fn print_ffo_row(index: usize, rem: u32, res: i8, desired: i8, best: Option<Hand>, nodes: usize, elapsed: Duration) {
    let milli_seconds = elapsed.as_millis() + 1; // ceil up, avoid zero-division
    let nodes_per_sec = (nodes * 1000) as u128 / milli_seconds;
    println!(
        "|{:2}|{:2}|{:+3}|{:+3}|{}|{:>5}|{:4}.{:03}s|{}M/s|",
        index,
        rem,
        res,
        desired,
        best.map_or("XX".to_string(), |hand| format!("{}", hand)),
        to_si(nodes),
        elapsed.as_secs(),
        elapsed.subsec_millis(),
        nodes_per_sec / 1_000_000
    );
}

// 戻り値は問題ごとの結果と、かかった時間（秒）。
// batch なら、ファイルの問題をまとめて解く（solve_batch）。このとき表の時間は、ほかの問題と並行に解いた時間になる
fn solve_ffo<Eval: Evaluator>(
    name: &str,
    index: &mut usize,
    solve_obj: &mut SolveObj<Eval>,
    workers: &[String],
    num_threads: Option<usize>,
    batch: bool,
) -> (Vec<Stat>, f64) {
    let file = File::open(name).unwrap();
    let reader = BufReader::new(file);
    let mut total_nodes = 0;
    println!("|No.|empties|result|answer|move|nodes|time|NPS|");
    println!("|---:|---:|---:|---:|---:|---:|:--:|---:|");
    let mut stats = Vec::new();
    let mut problems = Vec::new();
    for line in reader.lines() {
        let line_str = line.unwrap();
        let desired: i8 = line_str[71..].split(';').next().unwrap().parse().unwrap();
        match BoardWithColor::from_str(&line_str) {
            Ok(board) => problems.push((board.board, desired)),
            Err(_) => println!("Parse error"),
        }
    }
    let global_start = Instant::now();
    let mut elapsed_sum = 0.0;
    if batch {
        let boards: Vec<Board> = problems.iter().map(|&(board, _)| board).collect();
        let results = solve_batch(solve_obj, &boards, num_threads);
        for (&(board, desired), result) in problems.iter().zip(results) {
            print_ffo_row(
                *index,
                board.empty().count_ones(),
                result.score,
                desired,
                result.best,
                result.stat.node_count,
                result.elapsed,
            );
            stats.push(Stat {
                nodes: result.stat.node_count,
                correct: result.score == desired,
            });
            *index += 1;
            total_nodes += result.stat.node_count;
        }
        elapsed_sum = global_start.elapsed().as_secs_f64();
    } else {
        for &(board, desired) in &problems {
            let start = Instant::now();
            let (res, best, stat) = solve(
                solve_obj,
                workers,
                board,
                (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
                false,
                0,
                num_threads,
            );
            let end = start.elapsed();
            print_ffo_row(
                *index,
                board.empty().count_ones(),
                res,
                desired,
                best,
                stat.node_count,
                end,
            );
            solve_obj.cache_generation += 1;
            stats.push(Stat {
                nodes: stat.node_count,
                correct: res == desired,
            });
            elapsed_sum += end.as_secs_f64();
            *index += 1;
            total_nodes += stat.node_count;
        }
    }
    let micro_seconds = global_start.elapsed().as_micros();
    let nps = (total_nodes * 1000000) as u128 / micro_seconds;
    println!(
        "[Total] elapsed: {}us, node count: {}, NPS: {}nodes/sec",
        micro_seconds, total_nodes, nps,
    );

    (stats, elapsed_sum)
}

// elapsed_sum: かかった時間の合計（秒）
fn report_stats(stats: &[Stat], elapsed_sum: f64) {
    let mut wrongs = 0;
    let mut nodes_sum = 0;
    for stat in stats {
        if !stat.correct {
            wrongs += 1;
        }
        nodes_sum += stat.nodes;
    }
    let nodes_per_sec = (nodes_sum as f64 / elapsed_sum) as usize;
    println!(
        "Wrongs: {}, Nodes: {}, Elapsed: {:.3}, NPS: {}",
        wrongs,
        to_si(nodes_sum),
        elapsed_sum,
        to_si(nodes_per_sec)
    );
    // YBWC で、スレッドに仕事が無かった時間（全スレッドの和）
    let wait_nanos = issen_core::ybwc::WAIT_NANOS.load(std::sync::atomic::Ordering::Relaxed);
    if wait_nanos > 0 {
        println!(
            "[YBWC] idle: {:.3}s, waits: {}",
            wait_nanos as f64 / 1e9,
            issen_core::ybwc::WAIT_COUNT.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
}

const FFO_PROBLEM_SETS: [&str; 4] = ["1-19", "20-39", "40-59", "60-79"];

fn ffo_benchmark(matches: &ArgMatches) {
    let config = match matches.get_one::<String>("config") {
        Some(path) => SolverConfig::load(Path::new(path)).unwrap_or_else(|e| {
            eprintln!("{:#}", e);
            std::process::exit(2);
        }),
        None => SolverConfig::default(),
    };
    // 再現できるよう、使った設定を出力する
    println!("```toml\n{}```", config.to_toml());
    let mut solve_obj = setup_with_config(&config);
    let mut stats = Vec::new();
    let worker_urls = match matches.get_many("workers") {
        Some(w) => w.cloned().collect::<Vec<String>>(),
        None => Vec::new(),
    };
    let problem_sets = match matches.get_many::<String>("problems") {
        Some(p) => p.cloned().collect::<Vec<String>>(),
        None => FFO_PROBLEM_SETS.iter().map(|s| s.to_string()).collect(),
    };
    let num_threads = matches
        .get_one::<usize>("threads")
        .copied()
        .or(config.threads);
    // --file で指定した .obf ファイルを解く（指定したときは FFO の問題セットは -p で指定したものだけ解く）
    let files = match matches.get_many::<String>("file") {
        Some(f) => f.cloned().collect::<Vec<String>>(),
        None => Vec::new(),
    };
    let problem_sets = if !files.is_empty() && matches.get_many::<String>("problems").is_none() {
        Vec::new()
    } else {
        problem_sets
    };
    let batch = matches.get_flag("batch");
    let mut elapsed_sum = 0.0;
    for file in &files {
        let mut index = 1;
        let (file_stats, elapsed) = solve_ffo(
            file,
            &mut index,
            &mut solve_obj,
            &worker_urls,
            num_threads,
            batch,
        );
        stats.extend(file_stats);
        elapsed_sum += elapsed;
    }
    for set in &problem_sets {
        // 番号は問題セット名の先頭の数字から始める（例: "40-59" なら 40）
        let mut index: usize = set.split('-').next().unwrap().parse().unwrap();
        let (set_stats, elapsed) = solve_ffo(
            &format!("problem/fforum-{}.obf", set),
            &mut index,
            &mut solve_obj,
            &worker_urls,
            num_threads,
            batch,
        );
        stats.extend(set_stats);
        elapsed_sum += elapsed;
    }
    report_stats(&stats, elapsed_sum);
}

pub fn parse_board(matches: &ArgMatches) {
    let s = matches.get_one::<String>("str").unwrap();

    let data: Vec<&str> = s.split(' ').collect();
    let player = u64::from_str_radix(data[0], 16).unwrap();
    let opponent = u64::from_str_radix(data[1], 16).unwrap();
    let board = Board { player, opponent };
    println!("{}", board);
}

async fn send_query_impl(board: Board, client: &Client) -> i8 {
    let data = issen_core::search::SolveRequest {
        board: board.to_base81(),
        alpha: -64,
        beta: 64,
    };
    let mut crc64 = crc64::Crc64::new();
    crc64.write(&board.player.to_le_bytes()).unwrap();
    crc64.write(&board.opponent.to_le_bytes()).unwrap();
    let data_json = serde_json::json!(data);
    let suffix = 192 + crc64.get() % 4;
    let uri = format!("http://192.168.10.{}:7733", suffix);
    let resp = match client.post(uri).json(&data_json).send().await {
        Ok(resp) => resp,
        Err(e) => {
            eprintln!("{:?}", e);
            panic!();
        }
    };
    let res = resp.json::<SolveResponse>().await.unwrap();
    res.result
}

fn load_stress_test_set() -> Vec<(Board, i8)> {
    let name = "problem/stress_test_54_1k.b81r";
    let file = File::open(name).unwrap();
    let reader = BufReader::new(file);
    let mut dataset = Vec::new();
    for (_idx, line) in reader.lines().enumerate() {
        let line_str = line.unwrap();
        let desired: i8 = line_str[17..].parse().unwrap();
        match Board::from_base81(&line_str[..16]) {
            Ok(board) => {
                dataset.push((board, desired));
            }
            Err(_) => {
                panic!();
            }
        }
    }
    dataset
}

#[tokio::main]
async fn send_query(_matches: &ArgMatches) {
    let dataset = load_stress_test_set();
    let client = Arc::new(Client::new());
    let fut = futures::future::join_all(
        dataset
            .into_iter()
            .map(|(board, _)| {
                let client = client.clone();
                (board, client)
            })
            .map(|(board, client)| async move {
                let result = send_query_impl(board, &client).await;
                println!("{}", result);
            }),
    );
    let _ = tokio::spawn(fut).await;
}

fn main() {
    let arg_input_file = Arg::new("INPUT").short('i').required(true);
    let arg_output_file = Arg::new("OUTPUT").short('o').required(true);
    let arg_worker_urls = Arg::new("workers")
        .short('w')
        .action(ArgAction::Append)
        .value_parser(value_parser!(String));
    let matches = Command::new("Issen-rs")
        .subcommand(
            Command::new("ffobench")
                .about("Run FFO benchmark 1-79")
                .arg(arg_worker_urls.clone())
                .arg(
                    Arg::new("problems")
                        .short('p')
                        .long("problems")
                        .help("Problem sets to solve (default: all)")
                        .action(ArgAction::Append)
                        .value_parser(FFO_PROBLEM_SETS),
                )
                .arg(
                    Arg::new("threads")
                        .short('t')
                        .long("threads")
                        .help("Number of search threads (default: threads in the config, or number of logical CPUs)")
                        .value_parser(clap::builder::RangedU64ValueParser::<usize>::new().range(1..)),
                )
                .arg(
                    Arg::new("config")
                        .short('c')
                        .long("config")
                        .help("Solver config file in TOML (see configs/default.toml)"),
                )
                .arg(
                    Arg::new("file")
                        .short('f')
                        .long("file")
                        .help("Problem file in .obf format to solve (FFO sets are solved only when -p is given)")
                        .action(ArgAction::Append),
                )
                .arg(
                    Arg::new("batch")
                        .short('b')
                        .long("batch")
                        .help("Solve the problems of each file concurrently (faster in total; the time of each problem overlaps with the others)")
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(
            Command::new("play")
                .about("Interactive play")
                .arg(Arg::new("player").short('i').required(true)),
        )
        .subcommand(
            Command::new("self-play")
                .about("Automatic self play")
                .arg(arg_worker_urls.clone()),
        )
        .subcommand(
            Command::new("gen-record")
                .about("Generate record")
                .arg(Arg::new("DEPTH").short('d').required(true))
                .arg(Arg::new("COUNT").short('n').required(true))
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("clean-record")
                .about("Cleaning record")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("gen-dataset")
                .about("Generate training dataset")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("MAX_OUT").short('n').required(true)),
        )
        .subcommand(
            Command::new("train")
                .about("Train weights")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("from").required(true))
                .arg(Arg::new("to").required(true))
                .arg(Arg::new("width").required(true))
                .arg(
                    Arg::new("PATTERNS")
                        .short('c')
                        .help("パターンを読む評価関数の config.yaml（省略時は組み込みのパターン）"),
                ),
        )
        .subcommand(
            Command::new("grow-book")
                .about("Grow book")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("REPEAT").short('r').required(true)),
        )
        .subcommand(
            Command::new("gen-book")
                .about("Generate book")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("gen-book-v2")
                .about("Generate book v2")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("MIN_COUNT").short('c').required(true)),
        )
        .subcommand(
            Command::new("binarize")
                .about("Binarize weights file")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("pack")
                .about("Pack weights file")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("pack-book")
                .about("Pack book file")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("last-table")
                .about("Generate last move flip count table")
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("last-mask")
                .about("Generate last move flip count mask")
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("parse-board")
                .about("Parse board")
                .arg(Arg::new("str").short('b').required(true)),
        )
        .subcommand(
            Command::new("eval-stats")
                .about("Compute stats from dataset")
                .arg(arg_input_file.clone()),
        )
        .subcommand(
            Command::new("midgame-stats")
                .about("Measure the deviation between shallow and deep midgame search values (for ProbCut)")
                .arg(
                    Arg::new("count")
                        .short('n')
                        .default_value("2000")
                        .value_parser(value_parser!(usize)),
                )
                .arg(
                    Arg::new("depth")
                        .short('d')
                        .default_value("12")
                        .value_parser(value_parser!(i32)),
                )
                .arg(
                    Arg::new("table")
                        .long("table")
                        .default_value(DEFAULT_MIDGAME_EVAL),
                ),
        )
        .subcommand(
            Command::new("midgame-speed")
                .about("Measure the time to reach a fixed depth in the parallel midgame search")
                .arg(Arg::new("params").short('a').action(ArgAction::Append).default_value("default")
                    .help("MidgameParams to measure (repeatable; ratios are relative to the first one)"))
                .arg(Arg::new("count").short('n').default_value("50").value_parser(value_parser!(usize))
                    .help("Number of positions"))
                .arg(Arg::new("depth").short('d').default_value("18").value_parser(value_parser!(i32)))
                .arg(Arg::new("threads").short('t').default_value("1").value_parser(value_parser!(usize))
                    .help("Search threads"))
                .arg(Arg::new("repeat").short('r').default_value("1").value_parser(value_parser!(usize))
                    .help("Number of runs"))
                .arg(Arg::new("table").long("table").default_value(DEFAULT_MIDGAME_EVAL)),
        )
        .subcommand(
            Command::new("midgame-match")
                .about("Play games between two midgame search settings (MidgameParams)")
                .arg(Arg::new("a").short('a').default_value("default").help(
                    "MidgameParams of A: 'default', 'legacy' or TOML like 'probcut = false, aspiration_delta = 4'",
                ))
                .arg(
                    Arg::new("b")
                        .short('b')
                        .default_value("legacy")
                        .help("MidgameParams of B"),
                )
                .arg(
                    Arg::new("games")
                        .short('n')
                        .default_value("200")
                        .value_parser(value_parser!(usize))
                        .help("Number of openings (each is played twice with colors swapped)"),
                )
                .arg(
                    Arg::new("time")
                        .short('t')
                        .default_value("100")
                        .value_parser(value_parser!(u128))
                        .help("Time per move in milliseconds"),
                )
                .arg(
                    Arg::new("endgame")
                        .short('e')
                        .default_value("16")
                        .value_parser(value_parser!(i8))
                        .help("Empties at which the game is decided by perfect play"),
                )
                .arg(
                    Arg::new("plies")
                        .short('p')
                        .default_value("8")
                        .value_parser(value_parser!(usize))
                        .help("Random plies of openings"),
                )
                .arg(
                    Arg::new("seed")
                        .short('s')
                        .default_value("1")
                        .value_parser(value_parser!(u64)),
                )
                .arg(
                    Arg::new("threads")
                        .short('j')
                        .value_parser(value_parser!(usize))
                        .help("Number of games played in parallel (default: logical CPUs / search threads)"),
                )
                .arg(
                    Arg::new("threads-a")
                        .long("ta")
                        .default_value("1")
                        .value_parser(value_parser!(usize))
                        .help("Search threads of A"),
                )
                .arg(
                    Arg::new("threads-b")
                        .long("tb")
                        .default_value("1")
                        .value_parser(value_parser!(usize))
                        .help("Search threads of B"),
                )
                .arg(
                    Arg::new("time-a")
                        .long("time-a")
                        .value_parser(value_parser!(u128))
                        .help("Time per move of A in milliseconds (default: -t)"),
                )
                .arg(
                    Arg::new("time-b")
                        .long("time-b")
                        .value_parser(value_parser!(u128))
                        .help("Time per move of B in milliseconds (default: -t)"),
                )
                .arg(
                    Arg::new("wld-a")
                        .long("wld-a")
                        .default_value("0")
                        .value_parser(value_parser!(i8))
                        .help("A verifies the midgame move by a time-limited win/loss/draw solve at this many empties or less"),
                )
                .arg(
                    Arg::new("wld-b")
                        .long("wld-b")
                        .default_value("0")
                        .value_parser(value_parser!(i8))
                        .help("Same as --wld-a for B"),
                )
                .arg(
                    Arg::new("wld-ratio")
                        .long("wld-ratio")
                        .default_value("0.3")
                        .value_parser(value_parser!(f64))
                        .help("Ratio of time for the midgame search when the win/loss/draw solve is used"),
                )
                .arg(
                    Arg::new("table")
                        .long("table")
                        .default_value(DEFAULT_MIDGAME_EVAL),
                )
                .arg(
                    Arg::new("table-a")
                        .long("table-a")
                        .help("Evaluator of A (a pattern table or a PatternMLP directory; default: --table)"),
                )
                .arg(
                    Arg::new("table-b")
                        .long("table-b")
                        .help("Evaluator of B (default: --table)"),
                ),
        )
        .subcommand(
            Command::new("midgame-spsa")
                .about("Tune MidgameParams by SPSA")
                .arg(
                    Arg::new("iterations")
                        .short('n')
                        .default_value("8000")
                        .value_parser(value_parser!(usize))
                        .help("Number of iterations (each plays a game pair)"),
                )
                .arg(
                    Arg::new("time")
                        .short('t')
                        .default_value("40")
                        .value_parser(value_parser!(u128))
                        .help("Time per move in milliseconds"),
                )
                .arg(
                    Arg::new("r-end")
                        .long("r-end")
                        .default_value("0.004")
                        .value_parser(value_parser!(f64))
                        .help("Learning rate at the end (a_end = r_end * c_end^2)"),
                )
                .arg(
                    Arg::new("start")
                        .long("start")
                        .default_value("default")
                        .help("Initial MidgameParams ('default' or TOML like midgame-match -a)"),
                )
                .arg(
                    Arg::new("seed")
                        .short('s')
                        .default_value("1")
                        .value_parser(value_parser!(u64)),
                )
                .arg(
                    Arg::new("threads")
                        .short('j')
                        .value_parser(value_parser!(usize))
                        .help("Number of games played in parallel (default: logical CPUs)"),
                )
                .arg(Arg::new("log").long("log").default_value("spsa.log").help("Log of theta (TSV)"))
                .arg(Arg::new("table").long("table").default_value(DEFAULT_MIDGAME_EVAL)),
        )
        .subcommand(
            Command::new("pattern-mlp-dataset")
                .about("Convert a text dataset to the binary format for tools/pattern_mlp/train.py")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone()),
        )
        .subcommand(
            Command::new("pattern-mlp-deviate")
                .about("Make training positions that deviate from game records by random moves")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("start").long("start").default_value("0").value_parser(value_parser!(usize))
                    .help("Index of the first game of the record file"))
                .arg(Arg::new("games").short('n').default_value("1000").value_parser(value_parser!(usize)))
                .arg(Arg::new("per-game").short('k').default_value("12").value_parser(value_parser!(usize))
                    .help("Positions per game"))
                .arg(Arg::new("depth").short('d').default_value("10").value_parser(value_parser!(i32))
                    .help("Search depth of the scores (the average of this depth and the next)"))
                .arg(Arg::new("endgame").short('e').default_value("16").value_parser(value_parser!(i8))
                    .help("Empties at which the score is solved exactly"))
                .arg(Arg::new("seed").short('s').default_value("1").value_parser(value_parser!(u64)))
                .arg(Arg::new("threads").short('j').value_parser(value_parser!(usize)))
                .arg(Arg::new("table").long("table").default_value(DEFAULT_MIDGAME_EVAL))
                .arg(Arg::new("solve-table").long("solve-table").default_value("table-220710")),
        )
        .subcommand(
            Command::new("pattern-mlp-relabel")
                .about("Replace the game results of a dataset with search scores")
                .arg(arg_input_file.clone())
                .arg(arg_output_file.clone())
                .arg(Arg::new("original").long("original").required(true)
                    .help("Output of the same positions in the same order with the original scores"))
                .arg(Arg::new("fraction").long("fraction").default_value("1.0").value_parser(value_parser!(f64))
                    .help("Fraction of the positions to pick at random"))
                .arg(Arg::new("limit").short('n').default_value("1000000000").value_parser(value_parser!(usize))
                    .help("Maximum number of positions"))
                .arg(Arg::new("min-empties").long("min-empties").default_value("17").value_parser(value_parser!(i8))
                    .help("Positions with fewer empties keep the original scores"))
                .arg(Arg::new("depth").short('d').default_value("10").value_parser(value_parser!(i32))
                    .help("Search depth of the scores (the average of this depth and the next)"))
                .arg(Arg::new("seed").short('s').default_value("1").value_parser(value_parser!(u64)))
                .arg(Arg::new("threads").short('j').value_parser(value_parser!(usize)))
                .arg(Arg::new("table").long("table").default_value(DEFAULT_MIDGAME_EVAL))
                .arg(Arg::new("solve-table").long("solve-table").default_value("table-220710")),
        )
        .subcommand(
            Command::new("eval-rmse")
                .about("Measure the error of an evaluator against the scores of a dataset")
                .arg(arg_input_file.clone())
                .arg(
                    Arg::new("table")
                        .long("table")
                        .default_value(DEFAULT_MIDGAME_EVAL),
                )
                .arg(
                    Arg::new("dump")
                        .long("dump")
                        .help("Write the evaluation values (i16 LE) to this file"),
                ),
        )
        .subcommand(
            Command::new("eval-bench")
                .about("Measure the speed of evaluators on the positions of a dataset (single thread)")
                .arg(arg_input_file.clone())
                .arg(
                    Arg::new("count")
                        .short('n')
                        .default_value("200000")
                        .value_parser(value_parser!(usize)),
                )
                .arg(
                    Arg::new("table")
                        .long("table")
                        .action(ArgAction::Append)
                        .default_value(DEFAULT_MIDGAME_EVAL),
                ),
        )
        .subcommand(
            Command::new("gen-selfplay")
                .about("Generate game records for training by self-play with the current engine")
                .arg(Arg::new("output").short('o').required(true).help("Record file (games are appended)"))
                .arg(Arg::new("games").short('n').default_value("1000").value_parser(value_parser!(usize)))
                .arg(Arg::new("start").long("start").default_value("0").value_parser(value_parser!(usize))
                    .help("Index of the first game (the random opening of a game is decided by the seed and its index)"))
                .arg(Arg::new("seed").short('s').default_value("1").value_parser(value_parser!(u64)))
                .arg(Arg::new("time").short('t').default_value("100").value_parser(value_parser!(u128))
                    .help("Time per move of the midgame search in milliseconds"))
                .arg(Arg::new("random").short('r').default_value("10").value_parser(value_parser!(usize))
                    .help("Random plies from the initial position"))
                .arg(Arg::new("endgame").short('e').default_value("20").value_parser(value_parser!(i8))
                    .help("Empties at which the moves are chosen by the exact solve"))
                .arg(Arg::new("threads").short('j').value_parser(value_parser!(usize))
                    .help("Number of games played in parallel (default: logical CPUs)"))
                .arg(Arg::new("params").long("params").default_value("default").help("MidgameParams"))
                .arg(Arg::new("table").long("table").default_value(DEFAULT_MIDGAME_EVAL).help("Evaluator of the midgame search"))
                .arg(Arg::new("solve-table").long("solve-table").default_value("table-220710")
                    .help("Evaluator for move ordering of the exact solve")),
        )
        .subcommand(Command::new("codingame").about("Codingame player"))
        .subcommand(Command::new("worker").about("worker mode"))
        .subcommand(Command::new("query").about("query mode"))
        .get_matches();
    match matches.subcommand() {
        Some(("ffobench", matches)) => {
            ffo_benchmark(matches);
        }
        Some(("play", matches)) => {
            play(matches);
        }
        Some(("self-play", matches)) => {
            self_play(matches);
        }
        Some(("gen-record", matches)) => {
            parallel_self_play(matches);
        }
        Some(("clean-record", matches)) => {
            clean_record(matches);
        }
        Some(("gen-dataset", matches)) => {
            gen_dataset(matches);
        }
        Some(("train", matches)) => {
            train(matches);
        }
        Some(("gen-book", matches)) => {
            gen_book(matches);
        }
        Some(("gen-book-v2", matches)) => {
            gen_book_v2(matches);
        }
        Some(("grow-book", matches)) => {
            command_grow_book(matches);
        }
        Some(("binarize", matches)) => {
            binarize_weights(matches);
        }
        Some(("pack", matches)) => {
            pack_weights(matches);
        }
        Some(("pack-book", matches)) => {
            pack_book(matches);
        }
        Some(("last-table", matches)) => {
            gen_last_table(matches);
        }
        Some(("last-mask", matches)) => {
            gen_last_mask(matches);
        }
        Some(("parse-board", matches)) => {
            parse_board(matches);
        }
        Some(("eval-stats", matches)) => {
            eval_stats(matches);
        }
        Some(("midgame-stats", matches)) => {
            midgame_stats(matches);
        }
        Some(("midgame-speed", matches)) => {
            midgame_speed(matches);
        }
        Some(("midgame-match", matches)) => {
            midgame_match(matches);
        }
        Some(("gen-selfplay", matches)) => {
            gen_selfplay(matches);
        }
        Some(("midgame-spsa", matches)) => {
            midgame_spsa(matches);
        }
        Some(("pattern-mlp-dataset", matches)) => {
            pattern_mlp_dataset(matches);
        }
        Some(("pattern-mlp-deviate", matches)) => {
            pattern_mlp_deviate(matches);
        }
        Some(("pattern-mlp-relabel", matches)) => {
            pattern_mlp_relabel(matches);
        }
        Some(("eval-rmse", matches)) => {
            eval_rmse(matches);
        }
        Some(("eval-bench", matches)) => {
            eval_bench(matches);
        }
        Some(("codingame", matches)) => {
            codingame(matches).unwrap();
        }
        Some(("worker", matches)) => {
            worker(matches);
        }
        Some(("query", matches)) => {
            send_query(matches);
        }
        Some(_) => {
            eprintln!("Unknown subcommand");
        }
        None => {
            eprintln!("Need subcommand");
        }
    }
}
