#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::last_cache::*;
use crate::search::*;
use crate::table::*;
use arrayvec::ArrayVec;
use std::cmp::max;

// fastest-first のキーで、weighted mobility が同じ手のあいだの順序を決める値の上限と、偶数理論の重み。
// 着手可能数の差を覆さない範囲で、空きマスが奇数個の象限の手、マスの種類の順に先に試す
const FFS_M: u32 = 16;
const FFS_P: u32 = 8;

// マスの種類（小さいほど先に試す）: 隅、A、B、中、C、X
const SQUARE_CLASS: [u8; 64] = {
    let rows: [[u8; 8]; 4] = [
        [0, 5, 1, 2, 2, 1, 5, 0],
        [5, 7, 4, 4, 4, 4, 7, 5],
        [1, 4, 3, 3, 3, 3, 4, 1],
        [2, 4, 3, 3, 3, 3, 4, 2],
    ];
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let r = i / 8;
        let r = if r < 4 { r } else { 7 - r };
        t[i] = rows[r][i % 8];
        i += 1;
    }
    t
};

// 以下の内部関数は、探索したノード数などを戻り値で返さずに引数 stat へ足し込む。
// 戻り値の SolveStat（u64 が2つ）を呼び出し元が 16 バイトのベクトルとして読むと、
// 呼び出された側の 8 バイトずつの書き込みからのストアフォワーディングが効かずに待たされるため。

fn near_leaf<Eval: Evaluator>(solve_obj: &mut SolveObj<Eval>, board: Board, stat: &mut SolveStat) -> i8 {
    let (score, node_count) = solve_obj.last_cache.solve_last(board);
    stat.node_count += node_count;
    score
}

// 空きマスが少ない局面（naive の範囲）の探索。空きマス数 rem を引数で受け取り、
// solve_inner_impl を経由せずに自分自身を呼ぶ。手の順序は naive と同じ
fn solve_small(
    last_cache: &LastCache,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    rem: u32,
    stat: &mut SolveStat,
) -> i8 {
    if rem == 1 {
        let (score, node_count) = last_cache.solve_last(board);
        stat.node_count += node_count;
        return score;
    }
    stat.node_count += 1;
    let mut res = -(BOARD_SIZE as i8);
    let mut pass = true;
    let mut remain = board.empty();
    while remain != 0 {
        let pos = remain.trailing_zeros() as usize;
        remain &= remain - 1;
        let flip_bits = board.flip_unchecked(pos);
        if flip_bits == 0 {
            continue;
        }
        let next = Board {
            player: board.opponent ^ flip_bits,
            opponent: (board.player ^ flip_bits) | (1u64 << pos),
        };
        pass = false;
        let child_res = solve_small(last_cache, next, (-beta, -alpha), false, rem - 1, stat);
        res = max(res, -child_res);
        alpha = max(alpha, res);
        if alpha >= beta {
            return res;
        }
    }
    if pass {
        if passed {
            return board.score();
        }
        let passed_board = board.pass_unchecked();
        return -solve_small(last_cache, passed_board, (-beta, -alpha), true, rem, stat);
    }
    res
}

fn naive<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    stat: &mut SolveStat,
) -> i8 {
    let mut pass = true;
    let mut res = -(BOARD_SIZE as i8);
    stat.node_count += 1;
    for (next, _pos) in board.next_iter() {
        pass = false;
        let child_res = solve_inner_impl(solve_obj, next, (-beta, -alpha), false, None, stat);
        res = max(res, -child_res);
        alpha = max(alpha, res);
        if alpha >= beta {
            return res;
        }
    }
    if pass {
        if passed {
            return board.score();
        } else {
            let child_res = solve_inner_impl(
                solve_obj,
                board.pass_unchecked(),
                (-beta, -alpha),
                true,
                None,
                stat,
            );
            return -child_res;
        }
    }
    res
}

fn static_order<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
    stat: &mut SolveStat,
) -> i8 {
    let mut pass = true;
    let mut res = -(BOARD_SIZE as i8);
    stat.node_count += 1;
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
            let child_res = solve_inner_impl(solve_obj, next, (-beta, -alpha), false, None, stat);
            res = max(res, -child_res);
            alpha = max(alpha, res);
            if alpha >= beta {
                return res;
            }
        }
    }
    if pass {
        if passed {
            return board.score();
        } else {
            let child_res = solve_inner_impl(
                solve_obj,
                board.pass_unchecked(),
                (-beta, -alpha),
                true,
                None,
                stat,
            );
            return -child_res;
        }
    }
    res
}

// next_mobility: 分かっていれば next.mobility_bits() の値
fn negascout_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    next: Board,
    (alpha, beta): (i8, i8),
    is_first: bool,
    next_mobility: Option<u64>,
    stat: &mut SolveStat,
) -> i8 {
    if is_first {
        solve_inner_impl(solve_obj, next, (-beta, -alpha), false, next_mobility, stat)
    } else {
        let res = solve_inner_impl(
            solve_obj,
            next,
            (-alpha - 1, -alpha),
            false,
            next_mobility,
            stat,
        );
        let mut neg_result = -res;
        if neg_result >= beta {
            return res;
        }
        if neg_result > alpha {
            let res2 = solve_inner_impl(
                solve_obj,
                next,
                (-beta, -neg_result),
                false,
                next_mobility,
                stat,
            );
            neg_result = -res2;
        }
        -neg_result
    }
}

fn fastest_first<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
    stat: &mut SolveStat,
) -> i8 {
    const MAX_FFS_NEXT: usize = 20;
    let mobility = mobility.unwrap_or_else(|| board.mobility_bits());
    // 子局面とその着手可能位置。着手可能位置は並べ替えに使い、子の探索にも渡して計算し直さないようにする
    let mut nexts = ArrayVec::<(Board, u64), MAX_FFS_NEXT>::new();
    // 並べ替えのキー: 上位 8 ビットが weighted_mobility、下位 8 ビットが nexts の添字。
    // 添字が一意なので、同じ weighted_mobility の手は生成順のまま並ぶ（安定ソートと同じ順序になる）
    let mut order = ArrayVec::<u32, MAX_FFS_NEXT>::new();
    // 子局面が共有置換表を引くなら、並べ替えているあいだにクラスタを読み込み始めておく
    let prefetch_children = popcnt(board.empty()) > solve_obj.params.res_cache_limit;
    // 空きマスが奇数個の象限（4×4）のマスの集合。行、列の順に xor で畳むと、象限ごとの偶奇がビット 0・4・32・36 に残る
    let odd_quadrants = {
        let mut x = board.empty();
        x ^= x >> 8;
        x ^= x >> 16;
        x ^= x >> 2;
        x ^= x >> 1;
        (x & 0x0000_0011_0000_0011).wrapping_mul(0x0F0F_0F0F)
    };
    for (next, hand) in board.next_iter_with_mobility(mobility) {
        if prefetch_children {
            solve_obj.res_cache.prefetch(next);
        }
        let next_mobility = next.mobility_bits();
        let weighted = weighted_mobility_from_bits(next_mobility);
        let Hand::Play(pos) = hand else { unreachable!() };
        let tie = ((!odd_quadrants >> pos) & 1) as u32 * FFS_P + SQUARE_CLASS[pos] as u32;
        order.push(((weighted as u32 * FFS_M + tie) << 8) | nexts.len() as u32);
        nexts.push((next, next_mobility));
    }
    if popcnt(board.empty()) >= solve_obj.params.eval_mobility_ordering_limit {
        // 子局面の評価値（相手から見た値なので小さいほどよい）に、相手の weighted mobility を
        // 1 あたり EVAL_MOBILITY_WEIGHT 石として加点して並べる。
        // キーの上位がスコア（負にならないようずらす）、下位 8 ビットが nexts の添字
        const EVAL_MOBILITY_WEIGHT: i32 = 3;
        let mut scores = [0i16; MAX_FFS_NEXT];
        solve_obj
            .ordering_evaluator
            .eval_children(board, &nexts, &mut scores[..nexts.len()]);
        let mobility_scale = EVAL_MOBILITY_WEIGHT * solve_obj.ordering_evaluator.score_scale() as i32;
        for key in order.iter_mut() {
            let idx = (*key & 0xff) as usize;
            let weighted = weighted_mobility_from_bits(nexts[idx].1) as i32;
            let score = scores[idx] as i32 + weighted * mobility_scale + 0x8000;
            *key = ((score as u32) << 8) | idx as u32;
        }
    }
    order.sort_unstable();
    let mut res = -(BOARD_SIZE as i8);
    stat.node_count += 1;
    for (i, &key) in order.iter().enumerate() {
        let (next, next_mobility) = nexts[(key & 0xff) as usize];
        let child_res = negascout_impl(
            solve_obj,
            next,
            (alpha, beta),
            i == 0,
            Some(next_mobility),
            stat,
        );
        res = max(res, -child_res);
        alpha = max(alpha, res);
        if alpha >= beta {
            return res;
        }
    }
    if nexts.is_empty() {
        if passed {
            return board.score();
        } else {
            let child_result = solve_inner_impl(
                solve_obj,
                board.pass_unchecked(),
                (-beta, -alpha),
                true,
                None,
                stat,
            );
            return -child_result;
        }
    }
    res
}

fn move_ordering_by_eval<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    old_best: Option<Hand>,
    stat: &mut SolveStat,
) -> (i8, Option<Hand>) {
    if let Some((res, pos)) = etc_cut(solve_obj, board, beta) {
        return (res, Some(pos));
    }
    let (v, estimate) = move_ordering_impl(solve_obj, board, old_best);
    if let Some(estimate) = estimate
        && let Some(res) = selective_cut(solve_obj, estimate, (alpha, beta))
    {
        return (res, Some(v[0].0));
    }
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    stat.node_count += 1;
    for (i, &(pos, next)) in v.iter().enumerate() {
        let child_res = negascout_impl(solve_obj, next, (alpha, beta), i == 0, None, stat);
        if -child_res > res {
            res = -child_res;
            best = Some(pos);
        }
        alpha = max(alpha, res);
        if res >= beta {
            return (res, best);
        }
    }
    if v.is_empty() {
        if passed {
            return (board.score(), Some(Hand::Pass));
        } else {
            let child_res = solve_inner_impl(
                solve_obj,
                board.pass_unchecked(),
                (-beta, -alpha),
                true,
                None,
                stat,
            );
            return (-child_res, Some(Hand::Pass));
        }
    }
    (res, best)
}

pub fn solve_inner<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
) -> (i8, SolveStat) {
    let mut stat = SolveStat::zero();
    let res = solve_inner_impl(solve_obj, board, (alpha, beta), passed, None, &mut stat);
    (res, stat)
}

// mobility: 分かっていれば board.mobility_bits() の値（親の fastest-first で計算済みのもの）
fn solve_inner_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (mut alpha, mut beta): (i8, i8),
    passed: bool,
    mobility: Option<u64>,
    stat: &mut SolveStat,
) -> i8 {
    let rem = popcnt(board.empty());
    if rem == 0 {
        board.score()
    } else if rem == 1 {
        near_leaf(solve_obj, board, stat)
    } else if rem < solve_obj.params.static_ordering_limit && rem <= 4 {
        solve_small(
            &solve_obj.last_cache,
            board,
            (alpha, beta),
            passed,
            rem as u32,
            stat,
        )
    } else if rem < solve_obj.params.static_ordering_limit {
        naive(solve_obj, board, (alpha, beta), passed, stat)
    } else if rem < solve_obj.params.ffs_ordering_limit {
        static_order(solve_obj, board, (alpha, beta), passed, mobility, stat)
    } else {
        if solve_obj.eval_leaf && rem < solve_obj.params.eval_ordering_limit {
            // 末端を評価値にする事前パス。この値は置換表に書かない（呼び出し側は hint_cache にしか書かない）
            stat.node_count += 1;
            let scale = solve_obj.evaluator.score_scale() as i32;
            let value = solve_obj.evaluator.eval(board) as i32;
            return (value + scale / 2)
                .div_euclid(scale)
                .clamp(-(BOARD_SIZE as i32), BOARD_SIZE as i32) as i8;
        }
        if rem >= solve_obj.params.stability_cut_limit {
            match stability_cut(board, (alpha, beta)) {
                CutType::NoCut => (),
                CutType::MoreThanBeta(v) | CutType::LessThanAlpha(v) => {
                    stat.merge(SolveStat::one_stcut());
                    return v;
                }
            }
        }
        if rem < solve_obj.params.local_res_cache_limit {
            return fastest_first(solve_obj, board, (alpha, beta), passed, mobility, stat);
        }
        // 並列探索が終わっていたら打ち切る。このあとの戻り値には意味が無いので、置換表には書かない
        if solve_obj.check_stop() {
            return 0;
        }
        if rem < solve_obj.params.res_cache_limit {
            let hash = board_hash(board);
            let res_cache = solve_obj.local_res_cache.get(board, hash);
            let lookup_result = make_lookup_result(res_cache, (&mut alpha, &mut beta));
            let (lower, upper) = match lookup_result {
                CacheLookupResult::Cut(v) => return v,
                CacheLookupResult::NoCut(l, u, _) => (l, u),
            };
            let res = fastest_first(solve_obj, board, (alpha, beta), passed, mobility, stat);
            if solve_obj.stopped {
                return res;
            }
            let record = make_record(
                solve_obj.local_cache_generation,
                board,
                res,
                None,
                (alpha, beta),
                (lower, upper),
            );
            solve_obj.local_res_cache.update(&record, hash);
            res
        } else if rem < solve_obj.params.eval_ordering_limit {
            let (lower, upper) = match lookup_table(solve_obj, board, (&mut alpha, &mut beta)) {
                CacheLookupResult::Cut(v) => return v,
                CacheLookupResult::NoCut(l, u, _) => (l, u),
            };
            let res = fastest_first(solve_obj, board, (alpha, beta), passed, mobility, stat);
            if solve_obj.stopped {
                return res;
            }
            update_table(
                &solve_obj.res_cache,
                solve_obj.cache_generation,
                board,
                res,
                None,
                (alpha, beta),
                (lower, upper),
            );
            res
        } else {
            let (lower, upper, old_best) = match lookup_upper(solve_obj, board, (&mut alpha, &mut beta)) {
                CacheLookupResult::Cut(v) => return v,
                CacheLookupResult::NoCut(l, u, b) => (l, u, b),
            };
            let (res, best) = move_ordering_by_eval(solve_obj, board, (alpha, beta), passed, old_best, stat);
            if rem >= solve_obj.params.res_cache_limit && !solve_obj.stopped {
                update_upper(solve_obj, board, res, best, (alpha, beta), (lower, upper));
            }
            res
        }
    }
}
