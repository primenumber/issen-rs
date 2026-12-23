// 中盤探索の調整用のツール
// - midgame-stats: ProbCut の標準偏差を測る（浅い探索と深い探索の値の差の統計）
// - midgame-match: 2 つの MidgameParams を対局させて強さを比べる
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
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

// `buckets` × 1024 エントリの置換表を持つ探索器
pub(crate) fn new_searcher(
    evaluator: &Arc<AnyEvaluator>,
    params: MidgameParams,
    buckets: usize,
) -> Searcher<AnyEvaluator> {
    Searcher {
        evaluator: evaluator.clone(),
        cache: Arc::new(EvalCacheTable::new(buckets, 1024)),
        timer: None,
        node_count: 0,
        cache_generation: 0,
        params,
        history: Default::default(),
        reduce_shallow: false,
        parallel: None,
    }
}

fn random_move<R: Rng>(board: Board, rng: &mut R) -> Option<Board> {
    let moves: Vec<_> = board.next_iter().map(|(next, _)| next).collect();
    if moves.is_empty() {
        board.pass()
    } else {
        Some(moves[rng.random_range(0..moves.len())])
    }
}

// 浅い探索と乱択で進めた中盤の局面を作る
fn gen_midgame_position<R: Rng>(
    evaluator: &Arc<AnyEvaluator>,
    rng: &mut R,
    min_empties: i8,
    max_empties: i8,
) -> Option<Board> {
    let mut searcher = new_searcher(evaluator, MidgameParams::legacy(), 64);
    let target = rng.random_range(min_empties..=max_empties);
    let random_plies = rng.random_range(4..=10);
    let mut board = Board::initial_state();
    let mut ply = 0;
    while popcnt(board.empty()) > target {
        if board.is_gameover() {
            return None;
        }
        board = if ply < random_plies || rng.random_bool(0.15) {
            random_move(board, rng)?
        } else {
            let (_, hand) = searcher.think_with_move(
                board,
                evaluator.score_min(),
                evaluator.score_max(),
                false,
                2 * DEPTH_SCALE,
            )?;
            board.play_hand(hand)?
        };
        ply += 1;
    }
    if board.mobility_bits() == 0 {
        return None;
    }
    Some(board)
}

pub fn midgame_stats(matches: &ArgMatches) {
    let count = *matches.get_one::<usize>("count").unwrap();
    let max_depth = *matches.get_one::<i32>("depth").unwrap();
    let table = matches.get_one::<String>("table").unwrap();
    let evaluator = Arc::new(AnyEvaluator::load(Path::new(table)).unwrap());
    let scale = evaluator.score_scale() as f64;
    let done = AtomicUsize::new(0);
    let results: Vec<(i8, Vec<i16>)> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let mut rng = SmallRng::seed_from_u64(i as u64 + 12345);
            let board = gen_midgame_position(&evaluator, &mut rng, 24, 50)?;
            let mut searcher = new_searcher(&evaluator, MidgameParams::legacy(), 64);
            let mut values = vec![evaluator.eval(board)];
            for d in 1..=max_depth {
                let (v, _) = searcher.think(
                    board,
                    evaluator.score_min(),
                    evaluator.score_max(),
                    false,
                    d * DEPTH_SCALE,
                )?;
                values.push(v);
            }
            let c = done.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 100 == 0 {
                eprintln!("{c}/{count}");
            }
            Some((popcnt(board.empty()), values))
        })
        .collect();
    println!("positions: {}", results.len());
    let buckets: [(i8, i8); 4] = [(24, 50), (24, 32), (33, 41), (42, 50)];
    println!("depth shallow | sigma(all) mean(all) slope | sigma by empties 24-32 33-41 42-50");
    for d in 2..=max_depth {
        let s = probcut_shallow_depth(d);
        let mut line = format!("{d:5} {s:7} |");
        for (bi, &(lo, hi)) in buckets.iter().enumerate() {
            let pairs: Vec<(f64, f64)> = results
                .iter()
                .filter(|(e, _)| *e >= lo && *e <= hi)
                .map(|(_, v)| (v[s as usize] as f64 / scale, v[d as usize] as f64 / scale))
                .collect();
            let n = pairs.len() as f64;
            let mean = pairs.iter().map(|(a, b)| b - a).sum::<f64>() / n;
            let var = pairs
                .iter()
                .map(|(a, b)| (b - a - mean).powi(2))
                .sum::<f64>()
                / n;
            if bi == 0 {
                let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
                let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
                let sxy = pairs.iter().map(|(a, b)| (a - mx) * (b - my)).sum::<f64>();
                let sxx = pairs.iter().map(|(a, _)| (a - mx).powi(2)).sum::<f64>();
                line += &format!(" {:9.3} {:9.3} {:5.3} |", var.sqrt(), mean, sxy / sxx);
            } else {
                line += &format!(" {:6.3}", var.sqrt());
            }
        }
        println!("{line}");
    }
}

/// 並列化の速さを、同じ深さに届くまでの時間で測る
pub fn midgame_speed(matches: &ArgMatches) {
    let count = *matches.get_one::<usize>("count").unwrap();
    let depth = *matches.get_one::<i32>("depth").unwrap();
    let threads = *matches.get_one::<usize>("threads").unwrap();
    let repeat = *matches.get_one::<usize>("repeat").unwrap();
    let table = matches.get_one::<String>("table").unwrap();
    let evaluator = Arc::new(AnyEvaluator::load(Path::new(table)).unwrap());
    let mut boards = Vec::new();
    for seed in 0.. {
        if boards.len() == count {
            break;
        }
        let mut rng = SmallRng::seed_from_u64(seed + 54321);
        boards.extend(gen_midgame_position(&evaluator, &mut rng, 24, 50));
    }
    let settings: Vec<&String> = matches.get_many::<String>("params").unwrap().collect();
    // 設定ごとの、局面ごとの時間の合計とノード数の合計
    let mut times = vec![vec![0.0; count]; settings.len()];
    let mut nodes = vec![0; settings.len()];
    let mut idle = vec![0.0; settings.len()];
    for _ in 0..repeat {
        for (i, text) in settings.iter().enumerate() {
            let params = MidgameParams::parse(text).unwrap();
            let mut searcher = new_searcher(&evaluator, params, 1024);
            MIDGAME_IDLE_NANOS.store(0, Ordering::Relaxed);
            for (j, &board) in boards.iter().enumerate() {
                searcher.cache_generation += 1;
                let start = Instant::now();
                let (_, _, _, node_count) = think_parallel_to_depth(
                    &searcher,
                    board,
                    evaluator.score_min(),
                    evaluator.score_max(),
                    false,
                    threads,
                    depth,
                );
                times[i][j] += start.elapsed().as_secs_f64();
                nodes[i] += node_count;
            }
            idle[i] += MIDGAME_IDLE_NANOS.load(Ordering::Relaxed) as f64 / 1e9;
        }
    }
    let base: f64 = times[0].iter().sum();
    println!("{count} positions, depth {depth}, {threads} threads, {repeat} runs (average per run)");
    println!("time[s]  ratio  geomean  nodes[M]    Mnps  idle  params");
    for (i, text) in settings.iter().enumerate() {
        let total: f64 = times[i].iter().sum();
        // 局面ごとの時間の比（最初の設定に対する）の幾何平均
        let geomean = (times[i]
            .iter()
            .zip(&times[0])
            .map(|(a, b)| (a / b).ln())
            .sum::<f64>()
            / count as f64)
            .exp();
        println!(
            "{:7.2} {:6.3} {:8.3} {:9.1} {:7.1} {:4.0}%  {text}",
            total / repeat as f64,
            total / base,
            geomean,
            nodes[i] as f64 / repeat as f64 / 1e6,
            nodes[i] as f64 / total / 1e6,
            100.0 * idle[i] / (total * threads as f64),
        );
    }
}

struct Player {
    searcher: Searcher<AnyEvaluator>,
    // 勝敗読みに使う完全読みソルバー（置換表を対局の間で使い回す）
    solve_obj: Option<SolveObj<AnyEvaluator>>,
    depth_sum: usize,
    node_sum: usize,
    moves: usize,
    // 勝敗読みをした手の数と、それで中盤探索と違う手を選んだ数
    wld_moves: usize,
    wld_changed: usize,
    // 読み切れた手の数の合計と、1 手以上読み切れた局面の数
    wld_solved: usize,
    wld_any_solved: usize,
}

pub(crate) struct GameResult {
    // A から見た石差
    pub(crate) a_score: i8,
    a_depth: usize,
    a_nodes: usize,
    a_moves: usize,
    b_depth: usize,
    b_nodes: usize,
    b_moves: usize,
    // A と B の（勝敗読みをした手の数、それで手を変えた数）
    wld: [(usize, usize, usize, usize); 2],
}

/// 対局させる側の設定
#[derive(Clone, Debug)]
pub(crate) struct PlayerConfig {
    pub(crate) params: MidgameParams,
    // 探索スレッド数
    pub(crate) threads: usize,
    // 1 手の持ち時間（ミリ秒）
    pub(crate) time_ms: u128,
    // 0 でなければ、空きマスがこの数以下の局面で、中盤探索の手を勝敗読みで確かめる
    pub(crate) wld_empties: i8,
    // 勝敗読みをするとき、中盤探索に使う時間の割合
    pub(crate) wld_ratio: f64,
}

// evaluators: A と B の評価関数
pub(crate) fn play_game(
    evaluators: &[Arc<AnyEvaluator>; 2],
    opening: Board,
    a_is_first: bool,
    configs: &[PlayerConfig; 2],
    endgame_empties: i8,
) -> GameResult {
    let mut index = 0;
    let mut players = configs.clone().map(|config| {
        let evaluator = &evaluators[index];
        index += 1;
        Player {
            // 置換表はスレッド数に合わせて大きくする（対局ごとに確保するので、必要以上に大きくしない）
            searcher: new_searcher(evaluator, config.params, 256 * config.threads.min(4)),
            solve_obj: (config.wld_empties > 0).then(|| {
                SolveObj::new(
                    Arc::new(ResCacheTable::new(256, 4096)),
                    Arc::new(EvalCacheTable::new(64, 4096)),
                    evaluator.clone(),
                    SearchParams::default(),
                    0,
                )
            }),
            depth_sum: 0,
            node_sum: 0,
            moves: 0,
            wld_moves: 0,
            wld_changed: 0,
            wld_solved: 0,
            wld_any_solved: 0,
        }
    });
    let solve_threads = configs[0].threads.max(configs[1].threads);
    let mut board = opening;
    // 手番のプレイヤー（0: A, 1: B）
    let mut turn = if a_is_first { 0 } else { 1 };
    let a_score;
    loop {
        if board.is_gameover() {
            let s = board.score();
            a_score = if turn == 0 { s } else { -s };
            break;
        }
        if popcnt(board.empty()) <= endgame_empties {
            // ここから先は両者とも完全読みで打つので、結果は完全読みの値になる
            let mut solve_obj = SolveObj::new(
                Arc::new(ResCacheTable::new(64, 4096)),
                Arc::new(EvalCacheTable::new(64, 4096)),
                evaluators[0].clone(),
                SearchParams::default(),
                0,
            );
            let (s, _, _) = solve(
                &mut solve_obj,
                &[],
                board,
                (-64, 64),
                false,
                0,
                Some(solve_threads),
            );
            a_score = if turn == 0 { s } else { -s };
            break;
        }
        if board.mobility_bits() == 0 {
            board = board.pass_unchecked();
            turn ^= 1;
            continue;
        }
        let player = &mut players[turn];
        let config = &configs[turn];
        let evaluator = &evaluators[turn];
        let time_ms = config.time_ms;
        let start = Instant::now();
        let use_wld = popcnt(board.empty()) <= config.wld_empties;
        player.searcher.timer = Some(Timer {
            period: start,
            time_limit: if use_wld {
                (time_ms as f64 * config.wld_ratio) as u128
            } else {
                time_ms
            },
        });
        player.searcher.cache_generation += 1;
        let (_, hand, depth, node_count) = think_parallel_with_threads(
            &player.searcher,
            board,
            evaluator.score_min(),
            evaluator.score_max(),
            false,
            configs[turn].threads,
        );
        let hand = if let Some(solve_obj) = player.solve_obj.as_mut().filter(|_| use_wld) {
            solve_obj.cache_generation += 1;
            let deadline = start + std::time::Duration::from_millis(time_ms as u64);
            let (verified, solved) = verify_move_with_wld(solve_obj, board, hand, deadline, Some(config.threads));
            player.wld_moves += 1;
            player.wld_solved += solved;
            if solved > 0 {
                player.wld_any_solved += 1;
            }
            if verified != hand {
                player.wld_changed += 1;
            }
            verified
        } else {
            hand
        };
        player.depth_sum += depth as usize;
        player.node_sum += node_count;
        player.moves += 1;
        board = board.play_hand(hand).expect("illegal move");
        turn ^= 1;
    }
    GameResult {
        a_score,
        a_depth: players[0].depth_sum,
        a_nodes: players[0].node_sum,
        a_moves: players[0].moves,
        b_depth: players[1].depth_sum,
        b_nodes: players[1].node_sum,
        b_moves: players[1].moves,
        wld: [
            (
                players[0].wld_moves,
                players[0].wld_changed,
                players[0].wld_any_solved,
                players[0].wld_solved,
            ),
            (
                players[1].wld_moves,
                players[1].wld_changed,
                players[1].wld_any_solved,
                players[1].wld_solved,
            ),
        ],
    }
}

// 序盤のランダムな局面のうち、評価値が互角に近いもの
pub(crate) fn gen_openings(evaluator: &Arc<AnyEvaluator>, count: usize, plies: usize, seed: u64) -> Vec<Board> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut openings = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut searcher = new_searcher(evaluator, MidgameParams::legacy(), 64);
    while openings.len() < count {
        let mut board = Board::initial_state();
        let mut ok = true;
        for _ in 0..plies {
            match random_move(board, &mut rng) {
                Some(next) => board = next,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || board.is_gameover() || !seen.insert(board.normalize().0) {
            continue;
        }
        searcher.cache_generation += 1;
        let (v, _) = searcher
            .think(
                board,
                evaluator.score_min(),
                evaluator.score_max(),
                false,
                8 * DEPTH_SCALE,
            )
            .unwrap();
        if (v as i32).abs() <= 3 * evaluator.score_scale() as i32 {
            openings.push(board);
        }
    }
    openings
}

pub fn midgame_match(matches: &ArgMatches) {
    let params_a = MidgameParams::parse(matches.get_one::<String>("a").unwrap()).unwrap();
    let params_b = MidgameParams::parse(matches.get_one::<String>("b").unwrap()).unwrap();
    let games = *matches.get_one::<usize>("games").unwrap();
    let time_ms = *matches.get_one::<u128>("time").unwrap();
    let endgame_empties = *matches.get_one::<i8>("endgame").unwrap();
    let seed = *matches.get_one::<u64>("seed").unwrap();
    let plies = *matches.get_one::<usize>("plies").unwrap();
    let table = matches.get_one::<String>("table").unwrap();
    let configs = [
        PlayerConfig {
            params: params_a,
            threads: *matches.get_one::<usize>("threads-a").unwrap(),
            time_ms: matches
                .get_one::<u128>("time-a")
                .copied()
                .unwrap_or(time_ms),
            wld_empties: *matches.get_one::<i8>("wld-a").unwrap(),
            wld_ratio: *matches.get_one::<f64>("wld-ratio").unwrap(),
        },
        PlayerConfig {
            params: params_b,
            threads: *matches.get_one::<usize>("threads-b").unwrap(),
            time_ms: matches
                .get_one::<u128>("time-b")
                .copied()
                .unwrap_or(time_ms),
            wld_empties: *matches.get_one::<i8>("wld-b").unwrap(),
            wld_ratio: *matches.get_one::<f64>("wld-ratio").unwrap(),
        },
    ];
    // 並列に打つ対局数。指定が無ければ、探索スレッドの合計が論理 CPU 数になるようにする
    let parallel_games = match matches.get_one::<usize>("threads") {
        Some(&threads) => threads,
        None => (num_cpus() / configs[0].threads.max(configs[1].threads)).max(1),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(parallel_games)
        .build_global()
        .unwrap();
    eprintln!("A: {:?}", configs[0]);
    eprintln!("B: {:?}", configs[1]);
    eprintln!("games in parallel: {parallel_games}");
    let load = |name: &str| {
        let path = matches.get_one::<String>(name).unwrap_or(table);
        eprintln!("{name}: {path}");
        Arc::new(AnyEvaluator::load(Path::new(path)).unwrap())
    };
    // 開始局面は table の評価関数で選ぶ（A・B の評価関数によらず同じ局面になる）
    let evaluator = Arc::new(AnyEvaluator::load(Path::new(table)).unwrap());
    let evaluators = [load("table-a"), load("table-b")];
    let openings = gen_openings(&evaluator, games, plies, seed);
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    // 同じ開始局面で先後を入れ替えて 2 局ずつ打つ
    let results: Vec<(GameResult, GameResult)> = openings
        .par_iter()
        .map(|&opening| {
            let r1 = play_game(&evaluators, opening, true, &configs, endgame_empties);
            let r2 = play_game(&evaluators, opening, false, &configs, endgame_empties);
            let c = done.fetch_add(1, Ordering::Relaxed) + 1;
            if c % 20 == 0 {
                eprintln!("{c}/{games} pairs ({:.0}s)", start.elapsed().as_secs_f64());
            }
            (r1, r2)
        })
        .collect();
    let all: Vec<&GameResult> = results.iter().flat_map(|(a, b)| [a, b]).collect();
    let n = all.len() as f64;
    let wins = all.iter().filter(|r| r.a_score > 0).count();
    let draws = all.iter().filter(|r| r.a_score == 0).count();
    let losses = all.iter().filter(|r| r.a_score < 0).count();
    // 開始局面の組ごとの得点（0〜2）で分散を見積もる
    let pair_points: Vec<f64> = results
        .iter()
        .map(|(x, y)| {
            [x, y]
                .iter()
                .map(|r| match r.a_score.signum() {
                    1 => 1.0,
                    0 => 0.5,
                    _ => 0.0,
                })
                .sum::<f64>()
                / 2.0
        })
        .collect();
    let pn = pair_points.len() as f64;
    let p = pair_points.iter().sum::<f64>() / pn;
    let var = pair_points.iter().map(|x| (x - p).powi(2)).sum::<f64>() / (pn - 1.0);
    let se = (var / pn).sqrt();
    let elo = |p: f64| -400.0 * (1.0 / p.clamp(1e-6, 1.0 - 1e-6) - 1.0).log10();
    let disc_mean = all.iter().map(|r| r.a_score as f64).sum::<f64>() / n;
    let pair_disc: Vec<f64> = results
        .iter()
        .map(|(x, y)| (x.a_score as f64 + y.a_score as f64) / 2.0)
        .collect();
    let disc_var = pair_disc
        .iter()
        .map(|x| (x - disc_mean).powi(2))
        .sum::<f64>()
        / (pn - 1.0);
    let sum = |f: &dyn Fn(&GameResult) -> usize| all.iter().map(|r| f(r)).sum::<usize>() as f64;
    let a_moves = sum(&|r| r.a_moves);
    let b_moves = sum(&|r| r.b_moves);
    println!(
        "A vs B: {} games, +{} ={} -{}, score {:.1}% ± {:.1}%, Elo {:+.1} (95%: {:+.1} .. {:+.1}), discs {:+.2} ± {:.2}",
        all.len(),
        wins,
        draws,
        losses,
        p * 100.0,
        1.96 * se * 100.0,
        elo(p),
        elo(p - 1.96 * se),
        elo(p + 1.96 * se),
        disc_mean,
        1.96 * (disc_var / pn).sqrt(),
    );
    println!(
        "A: avg depth {:.2}, avg nodes/move {:.0}; B: avg depth {:.2}, avg nodes/move {:.0}",
        sum(&|r| r.a_depth) / a_moves,
        sum(&|r| r.a_nodes) / a_moves,
        sum(&|r| r.b_depth) / b_moves,
        sum(&|r| r.b_nodes) / b_moves,
    );
    for (i, name) in ["A", "B"].iter().enumerate() {
        let moves = sum(&|r| r.wld[i].0);
        if moves > 0.0 {
            println!(
                "{name}: win/loss/draw solve on {moves} moves: at least one move solved in {}, {} moves solved in total, changed {} moves",
                sum(&|r| r.wld[i].2),
                sum(&|r| r.wld[i].3),
                sum(&|r| r.wld[i].1)
            );
        }
    }
}

pub(crate) fn num_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}
