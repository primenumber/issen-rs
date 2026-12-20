use crate::bits::*;
use crate::board::*;
use crate::endgame::*;
use crate::eval::*;
use crate::hand::*;
use crate::search::*;
use crate::table::*;
use std::cmp::max;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// 並列部分で探索中の局面の印。局面のハッシュで引くカウンタの配列で、
// 値はその位置の局面を探索しているスレッド数。
// ハッシュが衝突すると別の局面も探索中に見えるが、後回しにする手が変わるだけで探索結果は変わらない。
// ロックもメモリ確保もしないので、全スレッドが同じ局面を同時に訪れてもブロックしない
struct SearchingTable {
    counts: Vec<AtomicU32>,
}

impl SearchingTable {
    const BITS: u32 = 16;

    fn new() -> Self {
        Self {
            counts: (0..(1usize << Self::BITS)).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    #[inline]
    fn slot(&self, board: Board) -> &AtomicU32 {
        let hash = board.player.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ board.opponent.wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(31);
        let index = (hash.wrapping_mul(0xff51_afd7_ed55_8ccd) >> (64 - Self::BITS)) as usize;
        unsafe { self.counts.get_unchecked(index) }
    }

    fn start_search(&self, board: Board) {
        self.slot(board).fetch_add(1, Ordering::Relaxed);
    }

    fn finish_search(&self, board: Board) {
        self.slot(board).fetch_sub(1, Ordering::Relaxed);
    }

    fn is_searching(&self, board: Board) -> bool {
        self.slot(board).load(Ordering::Relaxed) != 0
    }
}

struct ABDADAContext<Eval: Evaluator> {
    solve_obj: SolveObj<Eval>,
    // 並列部分で探索中の局面
    cs_hash: Arc<SearchingTable>,
    finished: Arc<AtomicBool>,
    stats: SolveStat,
    // 探索経路上の並列部分の局面と、その窓
    path: Vec<PathEntry>,
    // 祖先の結果がほかのスレッドによって確定したときの、打ち切り先（path の添字）とその結果
    abort: Option<(usize, i8, Option<Hand>)>,
}

struct PathEntry {
    board: Board,
    alpha: i8,
    beta: i8,
}

// 共有置換表の上下界だけで、窓 (alpha, beta) の局面の結果が決まるなら返す
fn decided_by_table(res_cache: &ResCacheTable, board: Board, alpha: i8, beta: i8) -> Option<(i8, Option<Hand>)> {
    let entry = res_cache.get(board)?;
    if entry.lower >= beta {
        Some((entry.lower, entry.best.unpack()))
    } else if entry.upper <= alpha {
        Some((entry.upper, entry.best.unpack()))
    } else {
        None
    }
}

// 子の探索が None で戻ったときの処理。自分の局面が打ち切り先ならその結果を返し、そうでなければ None を伝える
fn resolve_abort<Eval: Evaluator>(ctx: &mut ABDADAContext<Eval>, my_index: usize) -> Option<(i8, Option<Hand>)> {
    match ctx.abort {
        Some((index, res, best)) if index == my_index => {
            ctx.abort = None;
            Some((res, best))
        }
        _ => None,
    }
}

// 下界を共有置換表に書いて、ほかのスレッドに伝える
fn publish_lower<Eval: Evaluator>(ctx: &ABDADAContext<Eval>, board: Board, lower: i8, best: Option<Hand>) {
    update_table(
        &ctx.solve_obj.res_cache,
        ctx.solve_obj.cache_generation,
        board,
        lower,
        best,
        (lower - 1, lower),
        (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
    );
}

fn simplified_abdada_body<Eval: Evaluator>(
    ctx: &mut ABDADAContext<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
) -> Option<(i8, Option<Hand>)> {
    let my_index = ctx.path.len() - 1;
    macro_rules! child {
        ($e:expr) => {
            match $e {
                Some(r) => r,
                None => return resolve_abort(ctx, my_index),
            }
        };
    }
    let v = move_ordering_impl(&mut ctx.solve_obj, board, None);
    if v.is_empty() {
        if passed {
            return Some((board.score(), Some(Hand::Pass)));
        }
        let r = simplified_abdada_intro(ctx, board.pass_unchecked(), (-beta, -alpha), true, depth);
        let (child_res, _child_best) = child!(r);
        return Some((-child_res, Some(Hand::Pass)));
    }
    let pv_node = beta as i16 - alpha as i16 > 1;
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    let mut deffered = Vec::new();
    for (i, (pos, next)) in v.into_iter().enumerate() {
        if i == 0 {
            let r = simplified_abdada_intro(ctx, next, (-beta, -alpha), false, depth + 1);
            let (cres, _chand) = child!(r);
            res = -cres;
            best = Some(pos);
            if res > alpha {
                alpha = res;
                ctx.path[my_index].alpha = alpha;
                if pv_node && alpha < beta {
                    publish_lower(ctx, board, alpha, best);
                }
            }
            if alpha >= beta {
                return Some((res, best));
            }
            continue;
        }
        if ctx.cs_hash.is_searching(next) {
            deffered.push((pos, next));
            continue;
        }
        // ほかのスレッドがこの局面の上下界を狭めていたら使う
        if let Some(entry) = ctx.solve_obj.res_cache.get(board) {
            if entry.lower >= beta {
                return Some((entry.lower, entry.best.unpack()));
            } else if entry.upper <= alpha {
                return Some((entry.upper, entry.best.unpack()));
            } else if entry.lower > res {
                res = entry.lower;
                best = entry.best.unpack();
                alpha = max(alpha, res);
                ctx.path[my_index].alpha = alpha;
            }
        }
        ctx.cs_hash.start_search(next);
        let r = simplified_abdada_intro(ctx, next, (-alpha - 1, -alpha), false, depth + 1);
        ctx.cs_hash.finish_search(next);
        let (cres, _chand) = child!(r);
        let mut tmp = -cres;
        if alpha < tmp && tmp < beta {
            let r = simplified_abdada_intro(ctx, next, (-beta, -tmp), false, depth + 1);
            let (cres, _chand) = child!(r);
            tmp = -cres;
        }
        if tmp >= beta {
            return Some((tmp, Some(pos)));
        }
        if tmp > res {
            best = Some(pos);
            res = tmp;
            if res > alpha {
                alpha = res;
                ctx.path[my_index].alpha = alpha;
                if pv_node {
                    publish_lower(ctx, board, alpha, best);
                }
            }
        }
    }
    for (pos, next) in deffered {
        if let Some(r) = decided_by_table(&ctx.solve_obj.res_cache, board, alpha, beta) {
            return Some(r);
        }
        // NWS
        let r = simplified_abdada_intro(ctx, next, (-alpha - 1, -alpha), false, depth + 1);
        let (cres, _chand) = child!(r);
        let mut tmp = -cres;
        if alpha < tmp && tmp < beta {
            let r = simplified_abdada_intro(ctx, next, (-beta, -tmp), false, depth + 1);
            let (cres, _chand) = child!(r);
            tmp = -cres;
        }
        if tmp >= beta {
            return Some((tmp, Some(pos)));
        }
        if tmp > res {
            best = Some(pos);
            res = tmp;
            if res > alpha {
                alpha = res;
                ctx.path[my_index].alpha = alpha;
                if pv_node {
                    publish_lower(ctx, board, alpha, best);
                }
            }
        }
    }
    Some((res, best))
}

fn simplified_abdada_intro<Eval: Evaluator>(
    ctx: &mut ABDADAContext<Eval>,
    board: Board,
    (mut alpha, mut beta): (i8, i8),
    passed: bool,
    depth: i8,
) -> Option<(i8, Option<Hand>)> {
    let rem = popcnt(board.empty());
    if depth >= ctx.solve_obj.params.parallel_depth_limit || rem < ctx.solve_obj.params.parallel_empties_limit {
        let (res, stat) = solve_inner(&mut ctx.solve_obj, board, (alpha, beta), passed);
        ctx.stats.merge(stat);
        ctx.solve_obj.local_cache_generation += 1;
        return Some((res, None));
    }
    ctx.stats.merge(SolveStat::one());
    if ctx.finished.load(Ordering::SeqCst) {
        return None;
    }
    // 締め切りを過ぎたら打ち切る（逐次探索の部分は打ち切らないので、少し遅れることがある）
    if let Some(deadline) = ctx.solve_obj.deadline {
        if Instant::now() >= deadline {
            return None;
        }
    }
    match stability_cut(board, (alpha, beta)) {
        CutType::NoCut => (),
        CutType::MoreThanBeta(v) => return Some((v, None)),
        CutType::LessThanAlpha(v) => return Some((v, None)),
    }
    let (lower, upper, _old_best) = match lookup_table(&mut ctx.solve_obj, board, (&mut alpha, &mut beta)) {
        CacheLookupResult::Cut(v) => return Some((v, None)),
        CacheLookupResult::NoCut(l, u, b) => (l, u, b),
    };
    // 祖先の結果がほかのスレッドによって確定していたら（兄弟を探索していたスレッドがカットを見つけた、など）、
    // ここから先の探索は無駄になるので、その祖先まで打ち切る
    let res_cache = &ctx.solve_obj.res_cache;
    for (index, entry) in ctx.path.iter().enumerate() {
        if let Some((res, best)) = decided_by_table(res_cache, entry.board, entry.alpha, entry.beta) {
            ctx.abort = Some((index, res, best));
            return None;
        }
    }
    ctx.path.push(PathEntry { board, alpha, beta });
    let r = simplified_abdada_body(ctx, board, (alpha, beta), passed, depth);
    ctx.path.pop();
    let (res, best) = r?;
    if rem >= ctx.solve_obj.params.res_cache_limit {
        update_table(
            &ctx.solve_obj.res_cache,
            ctx.solve_obj.cache_generation,
            board,
            res,
            best,
            (alpha, beta),
            (lower, upper),
        );
    }
    Some((res, best))
}

pub fn simplified_abdada<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (i8, Option<Hand>, SolveStat) {
    let (res, stat) = simplified_abdada_checked(solve_obj, board, (alpha, beta), passed, depth, num_threads);
    let (res, best) = res.unwrap_or((-(BOARD_SIZE as i8), None));
    (res, best, stat)
}

/// `simplified_abdada` と同じ探索をする。`solve_obj.deadline` を過ぎて打ち切ったときは None を返す
pub fn simplified_abdada_checked<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (Option<(i8, Option<Hand>)>, SolveStat) {
    thread::scope(|s| {
        let mut handles = Vec::new();
        let cs_hash = Arc::new(SearchingTable::new());
        let finished = Arc::new(AtomicBool::new(false));
        let num_threads = num_threads.unwrap_or(num_cpus::get());
        for _ in 0..num_threads {
            let solve_obj = solve_obj.clone();
            let cs_hash = cs_hash.clone();
            let finished = finished.clone();
            let finished2 = finished.clone();
            handles.push(s.spawn(move || {
                let mut ctx = ABDADAContext {
                    solve_obj,
                    cs_hash,
                    finished,
                    stats: SolveStat::zero(),
                    path: Vec::new(),
                    abort: None,
                };
                let res = simplified_abdada_intro(&mut ctx, board, (alpha, beta), passed, depth);
                finished2.store(true, Ordering::SeqCst);
                (res, ctx.stats)
            }));
        }
        let mut stat = SolveStat::zero();
        let mut res = None;
        for h in handles {
            let (tres, tstat) = h.join().unwrap();
            stat.merge(tstat);
            if tres.is_some() {
                res = tres;
            }
        }
        (res, stat)
    })
}
