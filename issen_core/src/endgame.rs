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

// fastest-first で、相手の weighted mobility がこの値以下の子局面が見つかったら、残りを作る前に探索する。
// 2 以上にすると、もっと良い手を見逃してノードが増える（2 で +10%）
const FFS_EARLY_MOBILITY: i8 = 1;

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

// 各マスの周囲 8 マス。ここに相手の石が無ければ、そのマスには打てない（flip を計算するまでもない）
const NEIGHBOUR: [u64; 64] = {
    let mut t = [0u64; 64];
    let mut pos = 0;
    while pos < 64 {
        let b = 1u64 << pos;
        let h = b & 0x7E7E_7E7E_7E7E_7E7E;
        let l = b & 0xFEFE_FEFE_FEFE_FEFE;
        let r = b & 0x7F7F_7F7F_7F7F_7F7F;
        let _ = h;
        t[pos] = (l >> 1) | (r << 1) | (b << 8) | (b >> 8) | (l << 7) | (l >> 9) | (r << 9) | (r >> 7);
        pos += 1;
    }
    t
};

// 空きマスが 2〜4 個の局面 1 つ分の処理。打てる手を順に試し、子局面の探索は child に任せる。
// パスは再帰せずにその場で手番を入れ替える（呼び出し側へインライン展開できるようにするため）。
// 手の順序とノード数の数え方は、以前の再帰版と同じ
#[inline(always)]
fn small_node(
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    stat: &mut SolveStat,
    mut child: impl FnMut(Board, (i8, i8), &mut SolveStat) -> i8,
) -> i8 {
    let mut board = board;
    let (mut alpha, mut beta) = (alpha, beta);
    let mut passed = passed;
    let mut negate = false;
    loop {
        stat.node_count += 1;
        let mut res = -(BOARD_SIZE as i8);
        let mut moved = false;
        let mut remain = board.empty();
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain &= remain - 1;
            if NEIGHBOUR[pos] & board.opponent == 0 {
                continue;
            }
            let flip_bits = board.flip_unchecked(pos);
            if flip_bits == 0 {
                continue;
            }
            let next = Board {
                player: board.opponent ^ flip_bits,
                opponent: (board.player ^ flip_bits) | (1u64 << pos),
            };
            moved = true;
            let child_res = child(next, (-beta, -alpha), stat);
            res = max(res, -child_res);
            alpha = max(alpha, res);
            if alpha >= beta {
                break;
            }
        }
        if !moved {
            if passed {
                res = board.score();
            } else {
                board = board.pass_unchecked();
                (alpha, beta) = (-beta, -alpha);
                passed = true;
                negate = !negate;
                continue;
            }
        }
        return if negate { -res } else { res };
    }
}

#[inline(always)]
fn solve_2(last_cache: &LastCache, board: Board, window: (i8, i8), passed: bool, stat: &mut SolveStat) -> i8 {
    small_node(board, window, passed, stat, |next, _, stat| {
        let (score, node_count) = last_cache.solve_last(next);
        stat.node_count += node_count;
        score
    })
}

#[inline(always)]
fn solve_3(last_cache: &LastCache, board: Board, window: (i8, i8), passed: bool, stat: &mut SolveStat) -> i8 {
    small_node(board, window, passed, stat, |next, window, stat| {
        solve_2(last_cache, next, window, false, stat)
    })
}

// 空き 2 の局面の null window 探索。2 つの空きマスの位置を先に求めておき、最後の 1 手にはその位置を渡す
// （返したあとの盤面から空きマスを求め直さないので、表の参照が flip の結果を待たずに始まる）
#[inline(always)]
fn solve_2_nws(last_cache: &LastCache, board: Board, alpha: i8, passed: bool, stat: &mut SolveStat) -> i8 {
    let empty = board.empty();
    let first = empty.trailing_zeros() as usize;
    let second = (63 - empty.leading_zeros()) as usize;
    solve_2_nws_at(last_cache, board, alpha, passed, (first, second), stat)
}

#[inline(always)]
fn solve_2_nws_at(
    last_cache: &LastCache,
    board: Board,
    alpha: i8,
    passed: bool,
    (first, second): (usize, usize),
    stat: &mut SolveStat,
) -> i8 {
    let mut board = board;
    let mut alpha = alpha;
    let mut passed = passed;
    let mut negate = false;
    loop {
        stat.node_count += 1;
        let mut res = -(BOARD_SIZE as i8);
        let mut moved = false;
        macro_rules! try_move {
            ($pos:expr, $last:expr) => {
                let pos = $pos;
                if NEIGHBOUR[pos] & board.opponent != 0 {
                    let flip_bits = board.flip_unchecked(pos);
                    if flip_bits != 0 {
                        let next = Board {
                            player: board.opponent ^ flip_bits,
                            opponent: (board.player ^ flip_bits) | (1u64 << pos),
                        };
                        moved = true;
                        let (score, node_count) = last_cache.solve_last_nws(next, $last, -alpha - 1);
                        stat.node_count += node_count;
                        let value = -score;
                        if value > alpha {
                            return if negate { -value } else { value };
                        }
                        res = max(res, value);
                    }
                }
            };
        }
        try_move!(first, second);
        try_move!(second, first);
        if !moved {
            if passed {
                res = board.score();
            } else {
                board = board.pass_unchecked();
                alpha = -alpha - 1;
                passed = true;
                negate = !negate;
                continue;
            }
        }
        return if negate { -res } else { res };
    }
}

// 空き 3・4 の局面の null window 探索。空きマスの位置（小さい順）を親から受け取り、子には残りの位置を渡す
#[inline(always)]
fn solve_3_nws(last_cache: &LastCache, board: Board, alpha: i8, passed: bool, stat: &mut SolveStat) -> i8 {
    let mut empty = board.empty();
    let x0 = empty.trailing_zeros() as usize;
    empty &= empty - 1;
    let x1 = empty.trailing_zeros() as usize;
    let x2 = (63 - empty.leading_zeros()) as usize;
    solve_3_nws_at(last_cache, board, alpha, passed, [x0, x1, x2], stat)
}

#[inline(always)]
fn solve_3_nws_at(
    last_cache: &LastCache,
    board: Board,
    alpha: i8,
    passed: bool,
    squares: [usize; 3],
    stat: &mut SolveStat,
) -> i8 {
    let mut board = board;
    let mut alpha = alpha;
    let mut passed = passed;
    let mut negate = false;
    loop {
        stat.node_count += 1;
        let mut res = -(BOARD_SIZE as i8);
        let mut moved = false;
        for i in 0..3 {
            let pos = squares[i];
            if NEIGHBOUR[pos] & board.opponent == 0 {
                continue;
            }
            let flip_bits = board.flip_unchecked(pos);
            if flip_bits == 0 {
                continue;
            }
            let next = Board {
                player: board.opponent ^ flip_bits,
                opponent: (board.player ^ flip_bits) | (1u64 << pos),
            };
            moved = true;
            // i 番目を除いた残り（小さい順）
            let rest = (squares[(i == 0) as usize], squares[1 + (i <= 1) as usize]);
            let value = -solve_2_nws_at(last_cache, next, -alpha - 1, false, rest, stat);
            if value > alpha {
                return if negate { -value } else { value };
            }
            res = max(res, value);
        }
        if !moved {
            if passed {
                res = board.score();
            } else {
                board = board.pass_unchecked();
                alpha = -alpha - 1;
                passed = true;
                negate = !negate;
                continue;
            }
        }
        return if negate { -res } else { res };
    }
}

// empty は board の空きマス（呼び出し側が、打つ前の空きマスから求めて渡す。盤面から求めると flip の結果を待つことになる）
fn solve_4_nws(last_cache: &LastCache, board: Board, empty: u64, alpha: i8, passed: bool, stat: &mut SolveStat) -> i8 {
    let mut board = board;
    let mut alpha = alpha;
    let mut passed = passed;
    let mut negate = false;
    let mut empty = empty;
    let x0 = empty.trailing_zeros() as usize;
    empty &= empty - 1;
    let x1 = empty.trailing_zeros() as usize;
    empty &= empty - 1;
    let x2 = empty.trailing_zeros() as usize;
    let x3 = (63 - empty.leading_zeros()) as usize;
    let squares = [x0, x1, x2, x3];
    loop {
        stat.node_count += 1;
        let mut res = -(BOARD_SIZE as i8);
        let mut moved = false;
        for i in 0..4 {
            let pos = squares[i];
            if NEIGHBOUR[pos] & board.opponent == 0 {
                continue;
            }
            let flip_bits = board.flip_unchecked(pos);
            if flip_bits == 0 {
                continue;
            }
            let next = Board {
                player: board.opponent ^ flip_bits,
                opponent: (board.player ^ flip_bits) | (1u64 << pos),
            };
            moved = true;
            let rest = [
                squares[(i == 0) as usize],
                squares[1 + (i <= 1) as usize],
                squares[2 + (i <= 2) as usize],
            ];
            let value = -solve_3_nws_at(last_cache, next, -alpha - 1, false, rest, stat);
            if value > alpha {
                return if negate { -value } else { value };
            }
            res = max(res, value);
        }
        if !moved {
            if passed {
                res = board.score();
            } else {
                board = board.pass_unchecked();
                alpha = -alpha - 1;
                passed = true;
                negate = !negate;
                continue;
            }
        }
        return if negate { -res } else { res };
    }
}

fn solve_4_open(last_cache: &LastCache, board: Board, window: (i8, i8), passed: bool, stat: &mut SolveStat) -> i8 {
    small_node(board, window, passed, stat, |next, window, stat| {
        solve_3(last_cache, next, window, false, stat)
    })
}

#[inline(always)]
fn solve_4(last_cache: &LastCache, board: Board, window: (i8, i8), passed: bool, stat: &mut SolveStat) -> i8 {
    if window.1 as i16 - window.0 as i16 == 1 {
        solve_4_nws(last_cache, board, board.empty(), window.0, passed, stat)
    } else {
        solve_4_open(last_cache, board, window, passed, stat)
    }
}

// 空きマスが少ない局面（naive の範囲）の探索。空きマス数 rem ごとの専用の関数に振り分ける
fn solve_small(
    last_cache: &LastCache,
    board: Board,
    window: (i8, i8),
    passed: bool,
    rem: u32,
    stat: &mut SolveStat,
) -> i8 {
    let nws = window.1 as i16 - window.0 as i16 == 1;
    match rem {
        1 => {
            let (score, node_count) = last_cache.solve_last(board);
            stat.node_count += node_count;
            score
        }
        2 if nws => solve_2_nws(last_cache, board, window.0, passed, stat),
        3 if nws => solve_3_nws(last_cache, board, window.0, passed, stat),
        2 => solve_2(last_cache, board, window, passed, stat),
        3 => solve_3(last_cache, board, window, passed, stat),
        _ => solve_4(last_cache, board, window, passed, stat),
    }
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
    // 子局面の空きマスが 4 以下なら、振り分け（solve_inner_impl）を通さずに専用の関数を呼ぶ
    let child_rem = popcnt(board.empty()) as u32 - 1;
    let small_child = child_rem <= 4 && (child_rem as i8) < solve_obj.params.static_ordering_limit;
    if small_child && child_rem == 4 && beta as i16 - alpha as i16 == 1 {
        // ふつうの場合（空き 5 の局面を null window で探索する）の専用の経路
        let empty = board.empty();
        for mask in MASKS.iter() {
            let mut remain = mobility_bits & mask;
            while remain != 0 {
                let pos = remain.trailing_zeros() as usize;
                remain &= remain - 1;
                let next = board.play_unchecked(pos);
                pass = false;
                let value = -solve_4_nws(
                    &solve_obj.last_cache,
                    next,
                    empty ^ (1u64 << pos),
                    -beta,
                    false,
                    stat,
                );
                if value > alpha {
                    return value;
                }
                res = max(res, value);
            }
        }
        if !pass {
            return res;
        }
    }
    for mask in MASKS.iter() {
        let mut remain = mobility_bits & mask;
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain = remain & (remain - 1);
            let next = board.play_unchecked(pos);
            pass = false;
            let child_res = if small_child && child_rem == 4 {
                solve_4(&solve_obj.last_cache, next, (-beta, -alpha), false, stat)
            } else if small_child {
                solve_small(
                    &solve_obj.last_cache,
                    next,
                    (-beta, -alpha),
                    false,
                    child_rem,
                    stat,
                )
            } else {
                solve_inner_impl(solve_obj, next, (-beta, -alpha), false, None, stat)
            };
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

// 子局面を negascout で探索する。search は、窓（子局面の手番から見たもの）を受け取って子局面を探索する
#[inline(always)]
fn negascout_impl((alpha, beta): (i8, i8), is_first: bool, mut search: impl FnMut((i8, i8)) -> i8) -> i8 {
    if is_first {
        search((-beta, -alpha))
    } else {
        let res = search((-alpha - 1, -alpha));
        let mut neg_result = -res;
        if neg_result >= beta {
            return res;
        }
        if neg_result > alpha {
            let res2 = search((-beta, -neg_result));
            neg_result = -res2;
        }
        -neg_result
    }
}

// 空きマス数ごとの専用版に振り分ける（閾値が定数になって、使わない経路が消える）
#[inline(always)]
fn fastest_first<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    window: (i8, i8),
    passed: bool,
    mobility: Option<u64>,
    stat: &mut SolveStat,
) -> i8 {
    let rem = popcnt(board.empty());
    let child_rem = rem - 1;
    let by_eval = rem >= solve_obj.params.eval_mobility_ordering_limit;
    let static_child =
        child_rem >= solve_obj.params.static_ordering_limit && child_rem < solve_obj.params.ffs_ordering_limit;
    // ほとんどの局面は null window で探索される。その専用版は、探索し直しの分岐を持たない
    let nws = window.1 as i16 - window.0 as i16 == 1;
    match (by_eval, static_child, nws) {
        (false, false, true) => {
            fastest_first_impl::<Eval, false, false, true>(solve_obj, board, window, passed, mobility, stat)
        }
        (false, true, true) => {
            fastest_first_impl::<Eval, false, true, true>(solve_obj, board, window, passed, mobility, stat)
        }
        (false, false, false) => {
            fastest_first_impl::<Eval, false, false, false>(solve_obj, board, window, passed, mobility, stat)
        }
        (false, true, false) => {
            fastest_first_impl::<Eval, false, true, false>(solve_obj, board, window, passed, mobility, stat)
        }
        (true, false, _) => {
            fastest_first_impl::<Eval, true, false, false>(solve_obj, board, window, passed, mobility, stat)
        }
        (true, true, _) => {
            fastest_first_impl::<Eval, true, true, false>(solve_obj, board, window, passed, mobility, stat)
        }
    }
}

fn fastest_first_impl<Eval: Evaluator, const BY_EVAL: bool, const STATIC_CHILD: bool, const NWS: bool>(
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
    let prefetch_children = BY_EVAL && popcnt(board.empty()) > solve_obj.params.res_cache_limit;
    // 空きマスが奇数個の象限（4×4）のマスの集合。行、列の順に xor で畳むと、象限ごとの偶奇がビット 0・4・32・36 に残る
    let odd_quadrants = {
        let mut x = board.empty();
        x ^= x >> 8;
        x ^= x >> 16;
        x ^= x >> 2;
        x ^= x >> 1;
        (x & 0x0000_0011_0000_0011).wrapping_mul(0x0F0F_0F0F)
    };
    let rem = popcnt(board.empty());
    // 子局面が静的な順序で探索する空きマス数なら、振り分け（solve_inner_impl）を通さずに呼ぶ
    let child_rem = rem - 1;
    let static_child = STATIC_CHILD;
    // 着手可能数だけで並べる局面では、相手の weighted mobility がこの値以下の子局面が見つかったら、
    // 残りの子局面を作る前にそれを探索する。カットすれば、残りの flip と着手可能位置の計算が要らない
    let early_limit: i8 = if !BY_EVAL { FFS_EARLY_MOBILITY } else { -1 };
    let mut remain = mobility;
    let mut early = false;
    while remain != 0 {
        let pos = remain.trailing_zeros() as usize;
        remain &= remain - 1;
        let next = board.play_unchecked(pos);
        if prefetch_children {
            solve_obj.res_cache.prefetch(next);
        }
        let next_mobility = next.mobility_bits();
        let weighted = weighted_mobility_from_bits(next_mobility);
        let tie = ((!odd_quadrants >> pos) & 1) as u32 * FFS_P + SQUARE_CLASS[pos] as u32;
        order.push(((weighted as u32 * FFS_M + tie) << 8) | nexts.len() as u32);
        nexts.push((next, next_mobility));
        if weighted <= early_limit {
            early = true;
            break;
        }
    }
    let mut res = -(BOARD_SIZE as i8);
    stat.node_count += 1;
    if early {
        let index = nexts.len() - 1;
        let (next, next_mobility) = nexts[index];
        let child_res = if static_child {
            static_order(
                solve_obj,
                next,
                (-beta, -alpha),
                false,
                Some(next_mobility),
                stat,
            )
        } else {
            solve_inner_impl(
                solve_obj,
                next,
                (-beta, -alpha),
                false,
                Some(next_mobility),
                stat,
            )
        };
        res = -child_res;
        alpha = max(alpha, res);
        if alpha >= beta {
            return res;
        }
        order.pop();
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain &= remain - 1;
            let next = board.play_unchecked(pos);
            let next_mobility = next.mobility_bits();
            let weighted = weighted_mobility_from_bits(next_mobility);
            let tie = ((!odd_quadrants >> pos) & 1) as u32 * FFS_P + SQUARE_CLASS[pos] as u32;
            order.push(((weighted as u32 * FFS_M + tie) << 8) | nexts.len() as u32);
            nexts.push((next, next_mobility));
        }
        order.sort_unstable();
    }
    // 子局面が共有置換表に載る空きマス数なら、並べる前に子局面の置換表を引き、上界だけでカットできる手が
    // あればそこで返す（ETC）。クラスタは上でプリフェッチしてある
    if BY_EVAL && child_rem >= solve_obj.params.res_cache_limit {
        for &(next, _) in nexts.iter() {
            if let Some(cache) = solve_obj.res_cache.get(next)
                && -cache.upper >= beta
            {
                return -cache.upper;
            }
        }
    }
    let mut scores = [0i16; MAX_FFS_NEXT];
    // 子局面に、その評価値を node_eval で渡す
    let mut scored = false;
    // 親がこの局面の評価値を求めていて、それが窓から ordering_far 石以上離れていたら、評価値では並べない
    // （着手可能数だけで並べる）。上に離れていれば最初の手でたいていカットでき、
    // 下に離れていれば全部の手を探索するので、評価のコストに見合わない
    let far = solve_obj.params.ordering_far as i32;
    let by_eval = BY_EVAL && {
        let node_eval = std::mem::replace(&mut solve_obj.node_eval, i16::MIN);
        node_eval == i16::MIN || {
            let scale = solve_obj.ordering_evaluator.score_scale() as i32;
            let e = node_eval as i32;
            e < (beta as i32 + far) * scale && e > (alpha as i32 - far) * scale
        }
    };
    if by_eval {
        scored = far < i8::MAX as i32;
        // 子局面の評価値（相手から見た値なので小さいほどよい）に、相手の weighted mobility を
        // 1 あたり EVAL_MOBILITY_WEIGHT 石として加点して並べる。
        // キーの上位がスコア（負にならないようずらす）、下位 8 ビットが nexts の添字
        const EVAL_MOBILITY_WEIGHT: i32 = 3;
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
    // カットはほとんど最初の手で起こるので、まずキーが最小の手だけを先頭に出し、
    // カットしなかったときに残りを並べる（キーは一意なので、全体をソートしたのと同じ順序になる）
    if !early && let Some(first) = (0..order.len()).min_by_key(|&i| order[i]) {
        order.swap(0, first);
    }
    for i in 0..order.len() {
        if !early && i == 1 {
            order[1..].sort_unstable();
        }
        let key = order[i];
        let (next, next_mobility) = nexts[(key & 0xff) as usize];
        let child_eval = scores[(key & 0xff) as usize];
        let mut search = |window: (i8, i8)| {
            if static_child {
                static_order(solve_obj, next, window, false, Some(next_mobility), stat)
            } else if scored {
                solve_obj.node_eval = child_eval;
                let child_res = solve_inner_impl(solve_obj, next, window, false, Some(next_mobility), stat);
                solve_obj.node_eval = i16::MIN;
                child_res
            } else {
                solve_inner_impl(solve_obj, next, window, false, Some(next_mobility), stat)
            }
        };
        let child_res = if NWS {
            // 窓は (alpha, alpha + 1) のまま変わらない（alpha を超えたらカット）
            search((-beta, -alpha))
        } else {
            negascout_impl((alpha, beta), !early && i == 0, search)
        };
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
    let (v, estimate) = move_ordering_impl(solve_obj, board, old_best, (alpha, beta));
    if let Some(estimate) = estimate
        && let Some(res) = selective_cut(solve_obj, estimate, (alpha, beta))
    {
        return (res, Some(v[0].0));
    }
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    stat.node_count += 1;
    for (i, &(pos, next)) in v.iter().enumerate() {
        let child_res = negascout_impl((alpha, beta), i == 0, |window| {
            solve_inner_impl(solve_obj, next, window, false, None, stat)
        });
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
