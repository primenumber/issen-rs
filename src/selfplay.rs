// 学習データ用の自己対戦（gen-selfplay）
// 初期局面からランダムに数手打ち、そこから中盤探索（1 手の持ち時間つき）と終盤の完全読みで最後まで打つ。
// 棋譜は record.rs の形式（手順と黒から見た最終石差）で、1 局終わるごとにファイルへ追記する。
// gen-dataset で局面ごとの学習データにする。
use crate::midgame_match::{new_searcher, num_cpus};
use clap::ArgMatches;
use issen_core::bits::*;
use issen_core::board::*;
use issen_core::eval::*;
use issen_core::pattern_eval::*;
use issen_core::search::*;
use issen_core::table::*;
use issen_core::think::*;
use rand::prelude::*;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct Settings {
    time_ms: u128,
    random_plies: usize,
    endgame_empties: i8,
    seed: u64,
    params: MidgameParams,
}

// 1 局ごとの乱数。seed と局の番号から決めるので、同じ番号の局は同じ開始手順になる
fn game_rng(seed: u64, index: usize) -> SmallRng {
    SmallRng::seed_from_u64(
        seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (index as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

struct GameStat {
    midgame_moves: usize,
    midgame_time: f64,
    endgame_moves: usize,
    endgame_time: f64,
}

// 1 局打って、棋譜の文字列（パスは書かない）と黒から見た最終石差を返す
fn play_game(
    evaluator: &Arc<PatternLinearEvaluator>,
    searcher: &mut Searcher<PatternLinearEvaluator>,
    solve_obj: &mut SolveObj<PatternLinearEvaluator>,
    sub_solver: &Arc<SubSolver>,
    s: &Settings,
    index: usize,
) -> Option<(String, i8, GameStat)> {
    let mut rng = game_rng(s.seed, index);
    let mut board = Board::initial_state();
    let mut is_black = true;
    let mut record = String::new();
    let mut stat = GameStat {
        midgame_moves: 0,
        midgame_time: 0.0,
        endgame_moves: 0,
        endgame_time: 0.0,
    };
    // 置換表の中身は別の局の局面の値なので、局ごとに無効にする
    solve_obj.cache_generation += 1;
    let mut ply = 0;
    loop {
        if board.is_gameover() {
            // ランダムな手のうちに終わった局は使わない
            if ply < s.random_plies {
                return None;
            }
            let score = if is_black {
                board.score()
            } else {
                -board.score()
            };
            return Some((record, score, stat));
        }
        if board.mobility_bits() == 0 {
            board = board.pass_unchecked();
            is_black = !is_black;
            continue;
        }
        let start = Instant::now();
        let hand = if ply < s.random_plies {
            let moves: Vec<_> = board.next_iter().map(|(_, hand)| hand).collect();
            moves[rng.random_range(0..moves.len())]
        } else if popcnt(board.empty()) <= s.endgame_empties {
            let hand = solve_with_move(board, solve_obj, sub_solver, Some(1));
            stat.endgame_moves += 1;
            stat.endgame_time += start.elapsed().as_secs_f64();
            hand
        } else {
            searcher.timer = Some(Timer {
                period: start,
                time_limit: s.time_ms,
            });
            searcher.cache_generation += 1;
            let (_, hand, _, _) = think_parallel_with_threads(
                searcher,
                board,
                evaluator.score_min(),
                evaluator.score_max(),
                false,
                1,
            );
            stat.midgame_moves += 1;
            stat.midgame_time += start.elapsed().as_secs_f64();
            hand
        };
        board = board
            .play_hand(hand)
            .unwrap_or_else(|| panic!("illegal move {hand} in {record}"));
        record += &hand.to_string();
        is_black = !is_black;
        ply += 1;
    }
}

pub fn gen_selfplay(matches: &ArgMatches) {
    let games = *matches.get_one::<usize>("games").unwrap();
    let start_index = *matches.get_one::<usize>("start").unwrap();
    let output = PathBuf::from(matches.get_one::<String>("output").unwrap());
    let table = matches.get_one::<String>("table").unwrap();
    let solve_table = matches.get_one::<String>("solve-table").unwrap();
    let settings = Settings {
        time_ms: *matches.get_one::<u128>("time").unwrap(),
        random_plies: *matches.get_one::<usize>("random").unwrap(),
        endgame_empties: *matches.get_one::<i8>("endgame").unwrap(),
        seed: *matches.get_one::<u64>("seed").unwrap(),
        params: MidgameParams::parse(matches.get_one::<String>("params").unwrap()).unwrap(),
    };
    let threads = matches
        .get_one::<usize>("threads")
        .copied()
        .unwrap_or_else(num_cpus);
    eprintln!(
        "games {start_index}..{}, {} ms/move, {} random plies, solve at {} empties or less, eval {table}, solver eval {solve_table}, {threads} threads",
        start_index + games,
        settings.time_ms,
        settings.random_plies,
        settings.endgame_empties
    );
    let evaluator = Arc::new(PatternLinearEvaluator::load(Path::new(table)).unwrap());
    // 完全読みの手の並べ替えに使う評価関数
    let solve_evaluator = Arc::new(PatternLinearEvaluator::load(Path::new(solve_table)).unwrap());
    let sub_solver = Arc::new(SubSolver::new(&[]));
    // 追記する（同じファイルに続きを書けるように）
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&output)
        .unwrap();
    let writer = Mutex::new(BufWriter::new(file));
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let totals = Mutex::new((0usize, 0.0f64, 0usize, 0.0f64));
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut searcher = new_searcher(&evaluator, settings.params.clone(), 256);
                // 完全読みは 1 スレッドで、置換表はスレッドの数だけ持つので、既定（setup.rs）より小さくする
                let mut solve_obj = SolveObj::new(
                    Arc::new(ResCacheTable::new(256, 4096)),
                    Arc::new(EvalCacheTable::new(64, 4096)),
                    solve_evaluator.clone(),
                    SearchParams::default(),
                    0,
                );
                solve_obj.hint_cache = Arc::new(ResCacheTable::new(64, 4096));
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= games {
                        break;
                    }
                    let index = start_index + i;
                    let Some((record, score, stat)) = play_game(
                        &evaluator,
                        &mut searcher,
                        &mut solve_obj,
                        &sub_solver,
                        &settings,
                        index,
                    ) else {
                        continue;
                    };
                    {
                        let mut w = writer.lock().unwrap();
                        writeln!(w, "{record} {score}").unwrap();
                        w.flush().unwrap();
                    }
                    let mut t = totals.lock().unwrap();
                    t.0 += stat.midgame_moves;
                    t.1 += stat.midgame_time;
                    t.2 += stat.endgame_moves;
                    t.3 += stat.endgame_time;
                    let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if c % 100 == 0 {
                        let elapsed = start.elapsed().as_secs_f64();
                        eprintln!(
                            "{c} games ({elapsed:.0}s, {:.2} games/s); midgame {:.3}s/move, endgame {:.3}s/move",
                            c as f64 / elapsed,
                            t.1 / t.0.max(1) as f64,
                            t.3 / t.2.max(1) as f64
                        );
                    }
                }
            });
        }
    });
    let elapsed = start.elapsed().as_secs_f64();
    let c = done.load(Ordering::Relaxed);
    eprintln!(
        "finished {c} games in {elapsed:.0}s ({:.2} games/s)",
        c as f64 / elapsed
    );
}
