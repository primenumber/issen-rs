#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::search::*;
use crate::table::*;
use arrayvec::ArrayVec;
use crc64::Crc64;
use std::cmp::max;
use std::io::Write;

fn near_leaf<Eval: Evaluator>(solve_obj: &mut SolveObj<Eval>, board: Board) -> (i8, SolveStat) {
    let (score, node_count) = solve_obj.last_cache.solve_last(board);
    (
        score,
        SolveStat {
            node_count,
            st_cut_count: 0,
        },
    )
}

fn naive<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
) -> (i8, SolveStat) {
    let mut pass = true;
    let mut res = -(BOARD_SIZE as i8);
    let mut stat = SolveStat::one();
    for (next, _pos) in board.next_iter() {
        pass = false;
        let (child_res, child_stat) = solve_inner(solve_obj, next, (-beta, -alpha), false);
        res = max(res, -child_res);
        stat.merge(child_stat);
        alpha = max(alpha, res);
        if alpha >= beta {
            return (res, stat);
        }
    }
    if pass {
        if passed {
            return (board.score(), stat);
        } else {
            let (child_res, child_stat) = solve_inner(solve_obj, board.pass_unchecked(), (-beta, -alpha), true);
            stat.merge(child_stat);
            return (-child_res, stat);
        }
    }
    (res, stat)
}

fn static_order<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
) -> (i8, SolveStat) {
    let mut pass = true;
    let mut res = -(BOARD_SIZE as i8);
    let mut stat = SolveStat::one();
    const MASKS: [u64; 3] = [
        0x8100_0000_0000_0081, // Corner
        0x3C3C_FFFF_FFFF_3C3C, // Normal
        0x42C3_0000_0000_C342, // C + X
    ];
    let mobility_bits = mobility.unwrap_or_else(|| board.mobility_bits());
    for mask in MASKS.iter() {
        let mut remain = mobility_bits & mask;
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain = remain & (remain - 1);
            let next = board.play_unchecked(pos);
            pass = false;
            let (child_res, child_stat) = solve_inner(solve_obj, next, (-beta, -alpha), false);
            res = max(res, -child_res);
            stat.merge(child_stat);
            alpha = max(alpha, res);
            if alpha >= beta {
                return (res, stat);
            }
        }
    }
    if pass {
        if passed {
            return (board.score(), stat);
        } else {
            let (child_res, child_stat) = solve_inner(solve_obj, board.pass_unchecked(), (-beta, -alpha), true);
            stat.merge(child_stat);
            return (-child_res, stat);
        }
    }
    (res, stat)
}

// next_mobility: 分かっていれば next.mobility_bits() の値
fn negascout_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    next: Board,
    (alpha, beta): (i8, i8),
    is_first: bool,
    next_mobility: Option<u64>,
) -> (i8, SolveStat) {
    if is_first {
        solve_inner_impl(solve_obj, next, (-beta, -alpha), false, next_mobility)
    } else {
        let (res, mut stat) = solve_inner_impl(solve_obj, next, (-alpha - 1, -alpha), false, next_mobility);
        let mut neg_result = -res;
        if neg_result >= beta {
            return (res, stat);
        }
        if neg_result > alpha {
            let (res2, stat2) = solve_inner_impl(solve_obj, next, (-beta, -neg_result), false, next_mobility);
            stat.merge(stat2);
            neg_result = -res2;
        }
        (-neg_result, stat)
    }
}

fn fastest_first<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
) -> (i8, SolveStat) {
    const MAX_FFS_NEXT: usize = 20;
    let mobility = mobility.unwrap_or_else(|| board.mobility_bits());
    // 子局面とその着手可能位置。着手可能位置は並べ替えに使い、子の探索にも渡して計算し直さないようにする
    let mut nexts = ArrayVec::<(Board, u64), MAX_FFS_NEXT>::new();
    // 並べ替えのキー: 上位 8 ビットが weighted_mobility、下位 8 ビットが nexts の添字。
    // 添字が一意なので、同じ weighted_mobility の手は生成順のまま並ぶ（安定ソートと同じ順序になる）
    let mut order = ArrayVec::<u16, MAX_FFS_NEXT>::new();
    for (next, _pos) in board.next_iter_with_mobility(mobility) {
        let next_mobility = next.mobility_bits();
        let weighted = weighted_mobility_from_bits(next_mobility);
        order.push(((weighted as u16) << 8) | nexts.len() as u16);
        nexts.push((next, next_mobility));
    }
    order.sort_unstable();
    let mut res = -(BOARD_SIZE as i8);
    let mut stat = SolveStat::one();
    for (i, &key) in order.iter().enumerate() {
        let (next, next_mobility) = nexts[(key & 0xff) as usize];
        let (child_res, child_stat) = negascout_impl(solve_obj, next, (alpha, beta), i == 0, Some(next_mobility));
        res = max(res, -child_res);
        stat.merge(child_stat);
        alpha = max(alpha, res);
        if alpha >= beta {
            return (res, stat);
        }
    }
    if nexts.is_empty() {
        if passed {
            return (board.score(), stat);
        } else {
            let (child_result, child_stat) = solve_inner(solve_obj, board.pass_unchecked(), (-beta, -alpha), true);
            stat.merge(child_stat);
            return (-child_result, stat);
        }
    }
    (res, stat)
}

fn move_ordering_by_eval<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    old_best: Option<Hand>,
) -> (i8, Option<Hand>, SolveStat) {
    let v = move_ordering_impl(solve_obj, board, old_best);
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    let mut stat = SolveStat::one();
    for (i, &(pos, next)) in v.iter().enumerate() {
        let (child_res, child_stat) = negascout_impl(solve_obj, next, (alpha, beta), i == 0, None);
        if -child_res > res {
            res = -child_res;
            best = Some(pos);
        }
        stat.merge(child_stat);
        alpha = max(alpha, res);
        if res >= beta {
            return (res, best, stat);
        }
    }
    if v.is_empty() {
        if passed {
            return (board.score(), Some(Hand::Pass), stat);
        } else {
            let (child_res, child_stat) = solve_inner(solve_obj, board.pass_unchecked(), (-beta, -alpha), true);
            stat.merge(child_stat);
            return (-child_res, Some(Hand::Pass), stat);
        }
    }
    (res, best, stat)
}

pub fn solve_inner<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
) -> (i8, SolveStat) {
    solve_inner_impl(solve_obj, board, (alpha, beta), passed, None)
}

// mobility: 分かっていれば board.mobility_bits() の値（親の fastest-first で計算済みのもの）
fn solve_inner_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, mut beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
) -> (i8, SolveStat) {
    let rem = popcnt(board.empty());
    if rem == 0 {
        (board.score(), SolveStat::zero())
    } else if rem == 1 {
        near_leaf(solve_obj, board)
    } else if rem < solve_obj.params.static_ordering_limit {
        naive(solve_obj, board, (alpha, beta), passed)
    } else if rem < solve_obj.params.ffs_ordering_limit {
        static_order(solve_obj, board, (alpha, beta), passed, mobility)
    } else {
        if rem >= solve_obj.params.stability_cut_limit {
            match stability_cut(board, (alpha, beta)) {
                CutType::NoCut => (),
                CutType::MoreThanBeta(v) => return (v, SolveStat::one_stcut()),
                CutType::LessThanAlpha(v) => return (v, SolveStat::one_stcut()),
            }
        }
        if rem < solve_obj.params.local_res_cache_limit {
            fastest_first(solve_obj, board, (alpha, beta), passed, mobility)
        } else if rem < solve_obj.params.res_cache_limit {
            let mut crc64 = Crc64::new();
            crc64.write(&board.player.to_le_bytes()).unwrap();
            crc64.write(&board.opponent.to_le_bytes()).unwrap();
            let hash = crc64.get();
            let res_cache = solve_obj.local_res_cache.get(board, hash);
            let lookup_result = make_lookup_result(res_cache, (&mut alpha, &mut beta));
            let (lower, upper) = match lookup_result {
                CacheLookupResult::Cut(v) => return (v, SolveStat::zero()),
                CacheLookupResult::NoCut(l, u, _) => (l, u),
            };
            let (res, stat) = fastest_first(solve_obj, board, (alpha, beta), passed, mobility);
            let record = make_record(
                solve_obj.local_cache_generation,
                board,
                res,
                None,
                (alpha, beta),
                (lower, upper),
            );
            solve_obj.local_res_cache.update(&record, hash);
            (res, stat)
        } else if rem < solve_obj.params.eval_ordering_limit {
            let (lower, upper) = match lookup_table(solve_obj, board, (&mut alpha, &mut beta)) {
                CacheLookupResult::Cut(v) => return (v, SolveStat::zero()),
                CacheLookupResult::NoCut(l, u, _) => (l, u),
            };
            let (res, stat) = fastest_first(solve_obj, board, (alpha, beta), passed, mobility);
            update_table(
                &solve_obj.res_cache,
                solve_obj.cache_generation,
                board,
                res,
                None,
                (alpha, beta),
                (lower, upper),
            );
            (res, stat)
        } else {
            let (lower, upper, old_best) = match lookup_table(solve_obj, board, (&mut alpha, &mut beta)) {
                CacheLookupResult::Cut(v) => return (v, SolveStat::zero()),
                CacheLookupResult::NoCut(l, u, b) => (l, u, b),
            };
            let (res, best, stat) = move_ordering_by_eval(solve_obj, board, (alpha, beta), passed, old_best);
            if rem >= solve_obj.params.res_cache_limit {
                update_table(
                    &solve_obj.res_cache,
                    solve_obj.cache_generation,
                    board,
                    res,
                    best,
                    (alpha, beta),
                    (lower, upper),
                );
            }
            (res, stat)
        }
    }
}
