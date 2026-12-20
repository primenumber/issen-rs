#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::last_cache::*;
use crate::midgame::*;
use crate::table::*;
use crate::think::*;
use anyhow::Result;
use arrayvec::ArrayVec;
use crc64::Crc64;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::cmp::{max, min};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;

#[derive(Debug, Serialize, Deserialize)]
pub struct SolveRequest {
    pub board: String,
    pub alpha: i8,
    pub beta: i8,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SolveResponse {
    pub result: i8,
    pub node_count: usize,
    pub st_cut_count: usize,
}

/// 探索のパラメータ。空きマス数の閾値の意味は各フィールドのコメントを参照。
/// 設定ファイル（`SolverConfig`）から読むときは、書かれていないフィールドに `Default` の値を使う。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchParams {
    /// move ordering で評価値が最善手より大きく劣る手を探索しない（完全読みではなくなる）
    pub reduce: bool,
    /// この深さ以上では並列探索をやめて逐次探索に移る
    pub parallel_depth_limit: i8,
    /// 空きマスがこれより少ない局面は逐次探索（solve_inner）に移る
    pub parallel_empties_limit: i8,
    /// 空きマスがこれ以上の局面は、評価値で手を並べ替える
    pub eval_ordering_limit: i8,
    /// 空きマスがこれ以上で eval_ordering_limit より少ない局面は、fastest-first の代わりに、
    /// 子局面の評価値（ordering_evaluator）と相手の weighted mobility を足したもので手を並べ替える
    pub eval_mobility_ordering_limit: i8,
    /// 空きマスがこれ以上の局面は、共有置換表を使う
    pub res_cache_limit: i8,
    /// 空きマスがこれ以上の局面は、スレッドごとの置換表を使う
    pub local_res_cache_limit: i8,
    /// 空きマスがこれ以上の局面は、安定石による枝刈りを試す
    pub stability_cut_limit: i8,
    /// 空きマスがこれ以上の局面は、fastest-first で手を並べ替える
    pub ffs_ordering_limit: i8,
    /// 空きマスがこれ以上の局面は、マスの種類による静的な順序で手を並べる
    pub static_ordering_limit: i8,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            reduce: false,
            parallel_depth_limit: 16,
            parallel_empties_limit: 15,
            eval_ordering_limit: 15,
            eval_mobility_ordering_limit: 13,
            res_cache_limit: 13,
            local_res_cache_limit: 10,
            stability_cut_limit: 8,
            ffs_ordering_limit: 6,
            static_ordering_limit: 5,
        }
    }
}

pub struct SolveObj<Eval: Evaluator> {
    pub res_cache: Arc<ResCacheTable>,
    pub eval_cache: Arc<EvalCacheTable>,
    pub local_res_cache: LocalResCache,
    pub evaluator: Arc<Eval>,
    // move ordering の評価値探索（深さ 1 以上）の末端で使う評価関数。
    // パターンを減らした軽い評価関数を指定すると速くなる。指定しなければ evaluator と同じもの。
    // 深さ 0（子局面の評価値そのもの）で手を並べるときは、精度のよい evaluator を使う。
    // move ordering の評価値探索は eval_cache を使うので、evaluator と違う評価関数にするときは、
    // 同じ eval_cache を evaluator での探索と共有しないこと（置換表に違う評価関数の値が混ざる）
    pub ordering_evaluator: Arc<Eval>,
    pub last_cache: Arc<LastCache>,
    pub params: SearchParams,
    pub cache_generation: u32,
    pub local_cache_generation: u32,
    // move ordering 用の評価値探索器。スレッドごとに1つ持ち、使い回す。
    // 子局面ごとに作ると evaluator と eval_cache の Arc を clone することになり、
    // 全スレッドが同じ参照カウントのキャッシュラインに書き込んで、スレッド数が多いときに NPS が落ちる。
    ordering_searcher: Searcher<Eval>,
    /// 並列探索の部分で、この時刻を過ぎたら探索を打ち切る（`simplified_abdada_checked` が None を返す）
    pub deadline: Option<Instant>,
}

fn make_ordering_searcher<Eval: Evaluator>(
    evaluator: &Arc<Eval>,
    eval_cache: &Arc<EvalCacheTable>,
    cache_generation: u32,
) -> Searcher<Eval> {
    Searcher {
        evaluator: evaluator.clone(),
        cache: eval_cache.clone(),
        timer: None,
        node_count: 0,
        cache_generation,
        // 完全読みの move ordering は、以前と同じ探索で行う
        params: MidgameParams::legacy(),
        history: Default::default(),
    }
}

impl<Eval: Evaluator> Clone for SolveObj<Eval> {
    fn clone(&self) -> Self {
        SolveObj::<Eval> {
            res_cache: self.res_cache.clone(),
            eval_cache: self.eval_cache.clone(),
            local_res_cache: self.local_res_cache.clone(),
            evaluator: self.evaluator.clone(),
            ordering_evaluator: self.ordering_evaluator.clone(),
            last_cache: self.last_cache.clone(),
            params: self.params.clone(),
            cache_generation: self.cache_generation.clone(),
            local_cache_generation: self.local_cache_generation.clone(),
            ordering_searcher: self.ordering_searcher.clone(),
            deadline: self.deadline,
        }
    }
}

impl<Eval: Evaluator> SolveObj<Eval> {
    pub fn new(
        res_cache: Arc<ResCacheTable>,
        eval_cache: Arc<EvalCacheTable>,
        evaluator: Arc<Eval>,
        params: SearchParams,
        cache_generation: u32,
    ) -> SolveObj<Eval> {
        let ordering_searcher = make_ordering_searcher(&evaluator, &eval_cache, cache_generation);
        SolveObj {
            res_cache,
            eval_cache,
            local_res_cache: LocalResCache::new(65536),
            ordering_evaluator: evaluator.clone(),
            evaluator,
            last_cache: Arc::new(LastCache::new()),
            params,
            cache_generation,
            local_cache_generation: 0,
            ordering_searcher,
            deadline: None,
        }
    }
}

pub enum CutType {
    NoCut,
    MoreThanBeta(i8),
    LessThanAlpha(i8),
}

#[derive(Clone, Copy)]
pub struct SolveStat {
    pub node_count: usize,
    pub st_cut_count: usize,
}

impl SolveStat {
    pub fn one() -> SolveStat {
        SolveStat {
            node_count: 1,
            st_cut_count: 0,
        }
    }
    pub fn one_stcut() -> SolveStat {
        SolveStat {
            node_count: 1,
            st_cut_count: 1,
        }
    }
    pub fn zero() -> SolveStat {
        SolveStat {
            node_count: 0,
            st_cut_count: 0,
        }
    }
    pub fn merge(&mut self, that: SolveStat) {
        self.node_count += that.node_count;
        self.st_cut_count += that.st_cut_count;
    }
}

#[derive(Clone)]
pub struct SubSolver {
    pub client: Arc<Client>,
    pub sem: Arc<Semaphore>,
    pub workers: Arc<Vec<String>>,
}

impl SubSolver {
    pub fn new(worker_urls: &[String]) -> SubSolver {
        SubSolver {
            client: Arc::new(Client::new()),
            sem: Arc::new(Semaphore::new(128)),
            workers: Arc::new(worker_urls.to_vec()),
        }
    }

    #[allow(dead_code)]
    pub async fn solve_remote(&self, board: Board, (alpha, beta): (i8, i8)) -> Result<(i8, SolveStat)> {
        let data = SolveRequest {
            board: board.to_base81(),
            alpha,
            beta,
        };
        let mut hasher = Crc64::new();
        hasher.write(&board.player.to_le_bytes())?;
        hasher.write(&board.opponent.to_le_bytes())?;
        let data_json = serde_json::json!(data);
        let worker_id = hasher.get() as usize % self.workers.len();
        let url = &self.workers[worker_id];
        let permit = self.sem.acquire().await?;
        let resp = self.client.post(url).json(&data_json).send().await?;
        let res = resp.json::<SolveResponse>().await?;
        drop(permit);
        let stat = SolveStat {
            node_count: res.node_count,
            st_cut_count: res.st_cut_count,
        };
        Ok((res.result, stat))
    }
}

#[derive(PartialEq, Debug)]
pub enum CacheLookupResult {
    Cut(i8),
    NoCut(i8, i8, Option<Hand>),
}

pub fn make_lookup_result(res_cache: Option<ResCache>, (alpha, beta): (&mut i8, &mut i8)) -> CacheLookupResult {
    let (lower, upper, old_best) = match res_cache {
        Some(cache) => (cache.lower, cache.upper, cache.best.unpack()),
        None => (-(BOARD_SIZE as i8), BOARD_SIZE as i8, None),
    };
    let old_alpha = *alpha;
    *alpha = max(lower, *alpha);
    *beta = min(upper, *beta);
    if *alpha >= *beta {
        if old_alpha >= upper {
            CacheLookupResult::Cut(upper)
        } else {
            CacheLookupResult::Cut(lower)
        }
    } else {
        CacheLookupResult::NoCut(lower, upper, old_best)
    }
}

pub fn lookup_table<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (&mut i8, &mut i8),
) -> CacheLookupResult {
    let res_cache = solve_obj.res_cache.get(board);
    make_lookup_result(res_cache, (alpha, beta))
}

pub fn stability_cut(board: Board, (alpha, beta): (i8, i8)) -> CutType {
    let (bits_me, bits_op) = board.stable_partial();
    let lower = 2 * popcnt(bits_me) - BOARD_SIZE as i8;
    let upper = (BOARD_SIZE as i8) - 2 * popcnt(bits_op);
    if upper <= alpha {
        CutType::LessThanAlpha(upper)
    } else if lower >= beta {
        CutType::MoreThanBeta(lower)
    } else {
        CutType::NoCut
    }
}

fn calc_max_depth(rem: i8) -> i8 {
    let mut th_depth = 9;
    if rem <= 27 {
        th_depth += (30 - rem) / 3;
    }
    let mut max_depth = 0;
    if rem >= th_depth {
        max_depth = (rem - 15) / 3;
        if rem >= 27 {
            max_depth += 1;
        }
        max_depth = max_depth.max(0).min(6);
    }
    max_depth
}

/// move_ordering_impl が返す手の最大数
pub const MAX_NEXT_COUNT: usize = 32;

pub fn move_ordering_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    _old_best: Option<Hand>,
) -> ArrayVec<(Hand, Board), MAX_NEXT_COUNT> {
    // 子局面とその着手可能位置
    let mut children = ArrayVec::<(Board, u64), MAX_NEXT_COUNT>::new();
    let mut hands = ArrayVec::<Hand, MAX_NEXT_COUNT>::new();
    for (next, pos) in board.next_iter() {
        children.push((next, next.mobility_bits()));
        hands.push(pos);
    }

    let rem = popcnt(board.empty());
    let max_depth = calc_max_depth(rem);
    let min_depth = (max_depth - 3).max(0);
    // ordering_evaluator と eval_cache は pub なので、差し替えられていたら作り直す（ptr_eq は参照カウントに触れない）
    if !Arc::ptr_eq(
        &solve_obj.ordering_searcher.evaluator,
        &solve_obj.ordering_evaluator,
    ) || !Arc::ptr_eq(&solve_obj.ordering_searcher.cache, &solve_obj.eval_cache)
    {
        solve_obj.ordering_searcher = make_ordering_searcher(
            &solve_obj.ordering_evaluator,
            &solve_obj.eval_cache,
            solve_obj.cache_generation,
        );
    }
    solve_obj.ordering_searcher.cache_generation = solve_obj.cache_generation;
    let score_min = solve_obj.evaluator.score_min();
    let score_max = solve_obj.evaluator.score_max();
    let score_scale = solve_obj.evaluator.score_scale();
    // 相手の着手可能数が多い手を後回しにする加点
    let mut bonus = [0i16; MAX_NEXT_COUNT];
    for (b, &(_, mobility)) in bonus.iter_mut().zip(children.iter()) {
        let mobility_score = popcnt(mobility) as i16;
        *b = if rem < 18 {
            mobility_score * score_scale
        } else if rem < 22 {
            mobility_score * score_scale / 2
        } else {
            mobility_score * score_scale / 4
        };
    }
    // 現在の手の順序（children の添字）。反復のたびにその深さの探索結果で並べ替える
    let mut order: ArrayVec<u8, MAX_NEXT_COUNT> = (0..children.len() as u8).collect();
    let mut scores = [0i16; MAX_NEXT_COUNT];
    // 並べ替えのキー: 上位がスコア、下位 8 ビットが order での位置。
    // 位置が一意なので、同じスコアの手は前の順序のまま並ぶ（安定ソートと同じ順序になる）
    let mut keys = ArrayVec::<i32, MAX_NEXT_COUNT>::new();
    for think_depth in min_depth..=max_depth {
        if think_depth == 0 {
            // 深さ 0 の探索は評価値そのもの。親局面からの差分でまとめて評価する
            solve_obj.ordering_searcher.node_count += children.len();
            solve_obj
                .evaluator
                .eval_children(board, &children, &mut scores[..children.len()]);
        } else {
            // 置換表の状態が変わるので、探索は前の反復で並べた順に行う
            for &i in order.iter() {
                scores[i as usize] = solve_obj
                    .ordering_searcher
                    .think(
                        children[i as usize].0,
                        score_min,
                        score_max,
                        false,
                        think_depth as i32 * DEPTH_SCALE,
                    )
                    .unwrap()
                    .0;
            }
        }
        keys.clear();
        for (rank, &i) in order.iter().enumerate() {
            let score = scores[i as usize] + bonus[i as usize];
            keys.push(((score as i32) << 8) | rank as i32);
        }
        keys.sort_unstable();
        let prev_order = order.clone();
        for (o, &key) in order.iter_mut().zip(keys.iter()) {
            *o = prev_order[(key & 0xff) as usize];
        }
    }
    let mut result: ArrayVec<(Hand, Board), MAX_NEXT_COUNT> = order
        .iter()
        .map(|&i| (hands[i as usize], children[i as usize].0))
        .collect();
    if !keys.is_empty() && solve_obj.params.reduce {
        // 最善の手より評価値が大きく劣る手を探索しない
        let threshold = (keys[0] >> 8) + 16 * score_scale as i32;
        let count = keys
            .iter()
            .take_while(|&&key| (key >> 8) < threshold)
            .count();
        result.truncate(count);
    }
    result
}

pub fn solve<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    _worker_urls: &[String],
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (i8, Option<Hand>, SolveStat) {
    simplified_abdada(solve_obj, board, (alpha, beta), passed, depth, num_threads)
}

// num_threads: number of searching threads, use number of cpus when None
pub fn solve_with_move<Eval: Evaluator>(
    board: Board,
    solve_obj: &mut SolveObj<Eval>,
    _sub_solver: &Arc<SubSolver>,
    num_threads: Option<usize>,
) -> Hand {
    if let Some(best) = simplified_abdada(
        solve_obj,
        board,
        (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
        false,
        0,
        num_threads,
    )
    .1
    {
        return best;
    }
    let mut best_pos = None;
    let mut result = -65;
    for pos in board.mobility() {
        let next = board.play(pos).unwrap();
        let res = -simplified_abdada(
            solve_obj,
            next,
            (-(BOARD_SIZE as i8), -result),
            false,
            0,
            num_threads,
        )
        .0;
        if res > result {
            result = res;
            best_pos = Some(pos);
        }
    }
    if let Some(pos) = best_pos {
        Hand::Play(pos)
    } else {
        Hand::Pass
    }
}

/// 中盤探索で選んだ手を、締め切りまでの勝敗読み（勝ち・引き分け・負けだけを読む完全読み）で確かめる。
/// `best` は中盤探索の最善手。最善手、残りの手を評価値の良い順に、勝敗読みして、勝敗が最も良いと分かった手を返す（同じなら前の手）。
/// 勝ちと分かった手があればすぐに返す。締め切りを過ぎたら、それまでに分かった最も良い手を返す
/// （先頭の手が読み切れなかったときは先頭の手）。返り値は選んだ手と、読み切れた手の数
pub fn verify_move_with_wld<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    best: Hand,
    deadline: Instant,
    num_threads: Option<usize>,
) -> (Hand, usize) {
    let mut solved = 0;
    let mut others: Vec<(i16, Hand)> = board
        .next_iter()
        .filter(|&(_, hand)| hand != best)
        .map(|(next, hand)| (solve_obj.evaluator.eval(next), hand))
        .collect();
    others.sort_by_key(|&(score, _)| score);
    let moves = std::iter::once(best).chain(others.into_iter().map(|(_, hand)| hand));
    let mut best_hand = best;
    // 最善手の勝敗（1: 勝ち、0: 引き分け、-1: 負け、None: 不明）
    let mut best_class: Option<i8> = None;
    solve_obj.deadline = Some(deadline);
    for hand in moves {
        let Some(next) = board.play_hand(hand) else {
            continue;
        };
        // 勝ち・引き分け・負けを区別できる窓で、子局面を読む
        let (res, _) = simplified_abdada_checked(solve_obj, next, (-1, 1), false, 0, num_threads);
        let Some((child, _)) = res else {
            break;
        };
        solved += 1;
        let class = (-child).signum();
        if best_class.is_none_or(|c| class > c) {
            best_hand = hand;
            best_class = Some(class);
        }
        if best_class == Some(1) {
            break;
        }
    }
    solve_obj.deadline = None;
    (best_hand, solved)
}
