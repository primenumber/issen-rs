//! 終盤のレーン並列探索。
//!
//! u64x8 を 2 本、計 16 のレーンが、それぞれ別の局面の fail-soft alpha-beta 探索を進める（SIMT 方式。
//! GPUOthello2 の CPU 版にあたる）。再帰の代わりにレーンごとのスタックを持つ状態機械にして、
//! 分岐をマスク演算に置き換えている。1 ステップでは各レーンが石を返す計算を 1 回だけ行い、
//! 「空きマスを 1 つ試す」→「打てたら子に降りる／ノードが終わったら親に戻る」と進む。
//!
//! 使い方は 2 通りある。
//! - `solve_batch`: 多数の局面をまとめて解く。探索が終わったレーンに次の局面を補充する。
//! - `LaneSolver::solve`: 1 つの局面を全レーンで解く。空いたレーンは、他のレーンが探索中のノードから
//!   まだ試していない手を 1 つ引き取って探索する（長男の探索が終わったノードからだけ引き取る、
//!   Young Brothers Wait 方式）。
//!
//! ノード数の数え方は `endgame.rs` の `solve_small` に合わせてある。手の順序は `MoveOrdering` で選び、
//! `Naive`（下位ビットのマスから）なら `solve_batch` は同じ局面・同じ窓で結果もノード数も `solve_small` と一致する。
//!
//! ステップの本体 `Lanes::run` は、AVX-512（F/CD/BW/VPOPCNTDQ）用と `std::simd` 用の 2 つがある。
//! 後者はどの CPU でも動くが遅い。一方を変えるときは他方も同じ挙動に揃えること。
#[cfg(test)]
mod test;
use crate::board::*;
use crate::search::{CacheLookupResult, CutType, make_lookup_result, stability_cut};
use crate::table::*;
use arrayvec::ArrayVec;

/// 1 本のベクトルに入るレーン数
const WIDTH: usize = 8;
/// 同じループで交互に進めるベクトルの組の数。
/// 1 ステップの計算は前のステップの結果を待つ長い依存の連鎖になっていて、演算器には空きがある。
/// 独立な組を複数進めると、連鎖どうしが重なって実行される
const GROUPS: usize = 2;
pub const LANES: usize = WIDTH * GROUPS;
/// レーンの集合を表すビットマスク
type LaneMask = u16;
/// 扱える空きマス数の上限。スタックの段数はこれより 1 少ない
pub const MAX_EMPTIES: usize = 12;
const MAX_LEVELS: usize = MAX_EMPTIES - 1;

// ノードの状態は 3 つの u64 で持つ。
//   x = !opponent, y = !player。まだ試していない空きマスは両方 1、試した空きマスは両方 0。
//     player = x & !y, opponent = !x & y, 未試行 = x & y, 空きマス全体 = !(x ^ y)
//   w = [alpha: 16, -beta: 16, result: 8, 親の result: 8, フラグ: 8, 親の -beta: 8]（下位から）
//     スコアはすべて SCORE_BIAS を足した符号なしの値で持つ（8 ビットに収まる）。
//     -beta で持つと、子の窓 (-beta, -alpha) は 2 つのフィールドを入れ替えるだけで作れる。
//     result は、まだ 1 手も打っていないあいだ 0（どのスコアよりも小さい）
//   上位の「親の…」とフラグ 2 つは、子に降りるときに親から写す。ノードが終わった時点で
//   「親もこれで終わる」（親の窓が閉じるか、親に試すマスが残っていない）と分かれば、
//   親を読み出さずに 1 ステップで 2 段戻れる。
//   親が終わるのは、スコア <= 親の -beta（= このノードに入ったときの alpha）のときと、
//   W_PARENT_LAST_BIT が立っているとき。パスした後のノードではこれらを 0 にして、2 段戻らないようにする
const SCORE_BIAS: u64 = 128;
const W_SCORE: u64 = 0xFF;
const W_RES_SHIFT: u32 = 32;
const W_RES_MASK: u64 = W_SCORE << W_RES_SHIFT;
const W_PARENT_RES_SHIFT: u32 = 40;
const W_PASSED_BIT: u64 = 1 << 48;
/// 親がパスした後のノードである
const W_PARENT_PASSED_BIT: u64 = 1 << 49;
/// 親に、試していない空きマスが残っていない
const W_PARENT_LAST_BIT: u64 = 1 << 50;
const W_PARENT_NBETA_SHIFT: u32 = 56;
// alpha + (-beta) >= 0 のとき、バイアス込みの和 (alpha + 128) + (128 - beta) のこのビットが立つ
const W_CLOSED_BIT: u64 = 2 * SCORE_BIAS;

const FLIP_MASK1: [u64; 4] = [
    0x0080808080808080,
    0x7f00000000000000,
    0x0102040810204000,
    0x0040201008040201,
];
const FLIP_MASK2: [u64; 4] = [
    0x0101010101010100,
    0x00000000000000fe,
    0x0002040810204080,
    0x8040201008040200,
];

const CORNERS: u64 = 0x8100_0000_0000_0081;
const NOT_A_FILE: u64 = 0xFEFE_FEFE_FEFE_FEFE;
const NOT_H_FILE: u64 = 0x7F7F_7F7F_7F7F_7F7F;
// 盤面を 4x4 の 4 区画に分けたときの、左半分と右半分
const QUADRANT_LOW: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const QUADRANT_HIGH: u64 = 0xF0F0_F0F0_F0F0_F0F0;

/// レーンの中で手を試す順序。どれも分岐なしで選べる軽いもの
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveOrdering {
    /// 下位ビットのマスから（`solve_small` と同じ）
    Naive = 0,
    /// 隅を先に
    Corner = 1,
    /// 偶数理論: 空きマスが奇数個の区画（盤面を 4x4 の 4 つに分けたもの）のマスを先に
    Parity = 2,
    /// 奇数個の区画を先に、その中では隅を先に
    ParityCorner = 3,
}

impl MoveOrdering {
    pub fn from_index(index: usize) -> MoveOrdering {
        match index {
            0 => MoveOrdering::Naive,
            1 => MoveOrdering::Corner,
            2 => MoveOrdering::Parity,
            _ => MoveOrdering::ParityCorner,
        }
    }
}

const ORD_CORNER: usize = 1;
const ORD_PARITY: usize = 2;

fn pack_window(alpha: i8, beta: i8) -> u64 {
    let a = (alpha as i64 + SCORE_BIAS as i64) as u64;
    let nb = (SCORE_BIAS as i64 - beta as i64) as u64;
    a | (nb << 16)
}

// 子の w。alpha と -beta を入れ替え、result と passed を消す
fn child_window(w: u64) -> u64 {
    ((w >> 16) & W_SCORE) | ((w & W_SCORE) << 16)
}

fn window_closed(w: u64) -> bool {
    ((w + (w >> 16)) & W_CLOSED_BIT) != 0
}

// w の alpha と result を、それぞれ score との max にする
fn commit_score(w: u64, score: i8) -> u64 {
    let s = (score as i64 + SCORE_BIAS as i64) as u64;
    let alpha = (w & W_SCORE).max(s);
    let res = ((w >> W_RES_SHIFT) & W_SCORE).max(s);
    (w & !(W_SCORE | W_RES_MASK)) | alpha | (res << W_RES_SHIFT)
}

/// 全レーンの探索状態。
///
/// 各レーンの「いま見ているノード」が `x`/`y`/`w`、その祖先が `stack_*` にある。
/// `dbit` は深さ d を 1 << d で表したもので、深さ 0 がそのレーンに与えた局面。
#[repr(C, align(64))]
struct Lanes {
    x: [u64; LANES],
    y: [u64; LANES],
    w: [u64; LANES],
    dbit: [u64; LANES],
    /// ビット d が立っている深さのノードは、探索が終わっても親に戻らずに `run` から抜ける（trap）。
    /// ビット 0 は常に立てておく（与えた局面の探索が終わったら抜ける）
    trap: [u64; LANES],
    stack_x: [[u64; LANES]; MAX_LEVELS],
    stack_y: [[u64; LANES]; MAX_LEVELS],
    stack_w: [[u64; LANES]; MAX_LEVELS],
    /// 動いているレーン
    act: LaneMask,
    /// 使うスタックの段数（与えた局面の空きマス数の最大値 - 1）
    levels: usize,
    ordering: MoveOrdering,
    /// `run` は、trap したレーンがこの数になるまで抜けない（動いているレーンがそれより少なければ、全部が trap するまで）。
    /// trap したレーンは止まったまま待つ。抜けるたびにレジスタへの出し入れがあるので、
    /// 短い探索を大量に流すときは 2 以上にするとよい
    min_trapped: u32,
    node_count: usize,
    /// 進めたステップ数と、そのうちレーンが動いていた延べ数（計測用）
    steps: usize,
    lane_steps: usize,
}

impl Lanes {
    fn new() -> Lanes {
        Lanes {
            x: [0; LANES],
            y: [0; LANES],
            w: [0; LANES],
            dbit: [1; LANES],
            trap: [1; LANES],
            stack_x: [[0; LANES]; MAX_LEVELS],
            stack_y: [[0; LANES]; MAX_LEVELS],
            stack_w: [[0; LANES]; MAX_LEVELS],
            act: 0,
            levels: 0,
            ordering: MoveOrdering::Naive,
            min_trapped: 1,
            node_count: 0,
            steps: 0,
            lane_steps: 0,
        }
    }

    /// レーンに局面を与えて動かす。空きマスは 2 以上 `MAX_EMPTIES` 以下、alpha < beta であること
    fn start(&mut self, lane: usize, board: Board, window: u64) {
        let rem = board.empty().count_ones() as usize;
        debug_assert!(2 <= rem && rem <= MAX_EMPTIES && !window_closed(window));
        self.node_count += 1;
        self.levels = self.levels.max(rem - 1);
        self.x[lane] = !board.opponent;
        self.y[lane] = !board.player;
        self.w[lane] = window;
        self.dbit[lane] = 1;
        self.trap[lane] = 1;
        self.act |= 1 << lane;
    }

    fn stop(&mut self, lane: usize) {
        self.act &= !(1 << lane);
    }

    fn depth(&self, lane: usize) -> usize {
        self.dbit[lane].trailing_zeros() as usize
    }

    /// レーンの深さ `level` にあるノード（x, y, w）
    fn node(&self, lane: usize, level: usize) -> (u64, u64, u64) {
        if level == self.depth(lane) {
            (self.x[lane], self.y[lane], self.w[lane])
        } else {
            (
                self.stack_x[level][lane],
                self.stack_y[level][lane],
                self.stack_w[level][lane],
            )
        }
    }

    fn set_node(&mut self, lane: usize, level: usize, (x, y, w): (u64, u64, u64)) {
        if level == self.depth(lane) {
            self.x[lane] = x;
            self.y[lane] = y;
            self.w[lane] = w;
        } else {
            self.stack_x[level][lane] = x;
            self.stack_y[level][lane] = y;
            self.stack_w[level][lane] = w;
        }
    }

    /// trap したレーンのノードのスコア（そのノードに入ったときの手番から見た値）
    fn trapped_score(&self, lane: usize) -> i8 {
        let w = self.w[lane];
        let passed = (w & W_PASSED_BIT) != 0;
        let res = if (w & W_RES_MASK) == 0 {
            // パスした後で、どちらも打てなかった
            debug_assert!(passed);
            Board {
                player: self.x[lane] & !self.y[lane],
                opponent: !self.x[lane] & self.y[lane],
            }
            .score()
        } else {
            (((w >> W_RES_SHIFT) & W_SCORE) as i64 - SCORE_BIAS as i64) as i8
        };
        // パスした後のノードは相手の手番になっている
        if passed { -res } else { res }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512bw",
    target_feature = "avx512vpopcntdq"
))]
mod kernel {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    fn splat(v: u64) -> __m512i {
        unsafe { _mm512_set1_epi64(v as i64) }
    }

    #[inline(always)]
    unsafe fn load(a: &[u64; LANES], at: usize) -> __m512i {
        unsafe { _mm512_load_si512(a[at..at + WIDTH].as_ptr() as *const _) }
    }

    #[inline(always)]
    unsafe fn store(a: &mut [u64; LANES], at: usize, v: __m512i) {
        unsafe { _mm512_store_si512(a[at..at + WIDTH].as_mut_ptr() as *mut _, v) }
    }

    /// 各レーンで、`pos` に打ったときに返る石。`lz` は 63 - pos。
    /// 打つマスが空いているかどうかは見ない。`lz` が 64 のレーンは 0 を返す。
    /// 1 方向あたりの命令数を減らすため、奥原氏のページ
    /// （http://www.amy.hi-ho.ne.jp/okuhara/bitboard.htm の「AVX512CD/VL (マスクレジスタ)」）の方法を使う
    #[inline(always)]
    unsafe fn flip8(p: __m512i, o: __m512i, pos: __m512i, lz: __m512i) -> __m512i {
        unsafe {
            let om = _mm512_and_si512(o, splat(0x7E7E_7E7E_7E7E_7E7E));
            let ones = splat(!0);
            let mut flipped = _mm512_setzero_si512();
            for i in 0..4 {
                let oo = if i == 0 { o } else { om };
                // pos より下位の方向。線上で相手の石でない最上位のマスが自分の石なら、それより上が返る。
                // 「自分の石」と「相手でも自分でもないマス」を整数として比べると、どちらが上位にあるか分かる
                let mask = _mm512_srlv_epi64(splat(FLIP_MASK1[i]), lz);
                let mine = _mm512_and_si512(p, mask);
                // mask & !oo & !mine
                let other = _mm512_ternarylogic_epi64(oo, mask, mine, 0x04);
                let below = _mm512_srlv_epi64(ones, _mm512_lzcnt_epi64(mine));
                let k = _mm512_cmpgt_epi64_mask(mine, other);
                // flipped | (mask & !below)
                flipped = _mm512_mask_ternarylogic_epi64(flipped, k, below, mask, 0xF2);
                // pos より上位の方向。相手の石でない最下位のマスまで（BLSMSK）に自分の石があれば、
                // その最下位のマスが自分の石なので、間が返る
                let mask = _mm512_sllv_epi64(splat(FLIP_MASK2[i]), pos);
                let stop = _mm512_andnot_si512(oo, mask);
                // mask & (stop ^ (stop - 1))
                let upto = _mm512_ternarylogic_epi64(mask, _mm512_add_epi64(stop, ones), stop, 0x60);
                let k = _mm512_test_epi64_mask(p, upto);
                // flipped | (upto & !p)
                flipped = _mm512_mask_ternarylogic_epi64(flipped, k, p, upto, 0xF2);
            }
            flipped
        }
    }

    /// 未試行のマス `u` のうち、次に試す候補。`u` が 0 でなければ 0 でないものを返す
    #[inline(always)]
    unsafe fn candidates<const ORD: usize>(u: __m512i, empties: __m512i) -> __m512i {
        unsafe {
            let mut c = u;
            if ORD & ORD_PARITY != 0 {
                // 32 ビットごとの popcount が、区画ごとの空きマス数になる
                let low = _mm512_popcnt_epi32(_mm512_and_si512(empties, splat(QUADRANT_LOW)));
                let high = _mm512_popcnt_epi32(_mm512_and_si512(empties, splat(QUADRANT_HIGH)));
                let one = _mm512_set1_epi32(1);
                let low_k = _mm512_test_epi32_mask(low, one);
                let high_k = _mm512_test_epi32_mask(high, one);
                let odd = _mm512_maskz_mov_epi32(low_k, splat(QUADRANT_LOW));
                let odd = _mm512_mask_or_epi32(odd, high_k, odd, splat(QUADRANT_HIGH));
                let t = _mm512_and_si512(c, odd);
                c = _mm512_mask_mov_epi64(c, _mm512_test_epi64_mask(t, t), t);
            }
            if ORD & ORD_CORNER != 0 {
                let t = _mm512_and_si512(c, splat(CORNERS));
                c = _mm512_mask_mov_epi64(c, _mm512_test_epi64_mask(t, t), t);
            }
            c
        }
    }

    #[inline(never)]
    unsafe fn final_score8(p: __m512i, o: __m512i) -> __m512i {
        unsafe {
            let pc = _mm512_popcnt_epi64(p);
            let oc = _mm512_popcnt_epi64(o);
            let win = _mm512_sub_epi64(splat(64), _mm512_add_epi64(oc, oc));
            let lose = _mm512_sub_epi64(_mm512_add_epi64(pc, pc), splat(64));
            let s = _mm512_mask_mov_epi64(lose, _mm512_cmpgt_epi64_mask(pc, oc), win);
            let s = _mm512_maskz_mov_epi64(_mm512_cmpneq_epi64_mask(pc, oc), s);
            _mm512_add_epi64(s, splat(SCORE_BIAS))
        }
    }

    impl Lanes {
        /// いずれかのレーンが trap するか、`max_steps` ステップ進むまで動かす。
        /// 戻り値は trap したレーンのビットマスク。
        /// trap したレーンは、探索の終わったノードを見ている状態のまま止まっている
        pub(super) fn run(&mut self, max_steps: usize) -> LaneMask {
            // 手の順序とスタックの段数ごとに特殊化する。段数が定数なら、スタックをレジスタに置ける
            match self.ordering {
                MoveOrdering::Naive => self.run_levels::<0>(max_steps),
                MoveOrdering::Corner => self.run_levels::<1>(max_steps),
                MoveOrdering::Parity => self.run_levels::<2>(max_steps),
                MoveOrdering::ParityCorner => self.run_levels::<3>(max_steps),
            }
        }

        #[inline(always)]
        fn run_levels<const ORD: usize>(&mut self, max_steps: usize) -> LaneMask {
            // 上位の組に動いているレーンが無ければ、下位の組だけを進める
            if (self.act >> WIDTH) == 0 {
                self.run_groups::<ORD, 1>(max_steps)
            } else {
                self.run_groups::<ORD, GROUPS>(max_steps)
            }
        }

        #[inline(always)]
        fn run_groups<const ORD: usize, const G: usize>(&mut self, max_steps: usize) -> LaneMask {
            match self.levels {
                0 => self.run_impl::<0, ORD, G>(max_steps),
                1 => self.run_impl::<1, ORD, G>(max_steps),
                2 => self.run_impl::<2, ORD, G>(max_steps),
                3 => self.run_impl::<3, ORD, G>(max_steps),
                4 => self.run_impl::<4, ORD, G>(max_steps),
                5 => self.run_impl::<5, ORD, G>(max_steps),
                6 => self.run_impl::<6, ORD, G>(max_steps),
                7 => self.run_impl::<7, ORD, G>(max_steps),
                8 => self.run_impl::<8, ORD, G>(max_steps),
                9 => self.run_impl::<9, ORD, G>(max_steps),
                10 => self.run_impl::<10, ORD, G>(max_steps),
                _ => self.run_impl::<MAX_LEVELS, ORD, G>(max_steps),
            }
        }
    }

    /// ベクトル 1 本分（8 レーン）の状態。スタックもレジスタに置けるように、ここに写して使う
    struct Group<const L: usize> {
        x: __m512i,
        y: __m512i,
        w: __m512i,
        dbit: __m512i,
        trap: __m512i,
        sx: [__m512i; L],
        sy: [__m512i; L],
        sw: [__m512i; L],
        act: __mmask8,
    }

    /// 1 ステップ進める。戻り値は trap したレーン
    #[inline(always)]
    unsafe fn step<const L: usize, const ORD: usize>(g: &mut Group<L>, node_count: &mut i32) -> __mmask8 {
        unsafe {
            let zero = _mm512_setzero_si512();
            let one = splat(1);
            let (x, y, w, dbit, trap, act) = (g.x, g.y, g.w, g.dbit, g.trap, g.act);
            let bias2 = splat(2 * SCORE_BIAS);
            // 1. 未試行の空きマスを 1 つ試す
            // 相手の石に隣接していないマスには打てないので、候補から外す
            let o = _mm512_andnot_si512(x, y);
            let side = _mm512_ternarylogic_epi64(
                o,
                _mm512_and_si512(_mm512_slli_epi64(o, 1), splat(NOT_A_FILE)),
                _mm512_and_si512(_mm512_srli_epi64(o, 1), splat(NOT_H_FILE)),
                0xFE,
            );
            let near = _mm512_ternarylogic_epi64(side, _mm512_slli_epi64(side, 8), _mm512_srli_epi64(side, 8), 0xFE);
            let u = _mm512_ternarylogic_epi64(x, y, near, 0x80);
            // !(x ^ y)
            let empties = _mm512_ternarylogic_epi64(x, y, y, 0xC3);
            let c = candidates::<ORD>(u, empties);
            let bit = _mm512_and_si512(c, _mm512_sub_epi64(zero, c));
            let lz = _mm512_lzcnt_epi64(bit);
            let pos = _mm512_sub_epi64(splat(63), lz);
            let p = _mm512_andnot_si512(y, x);
            let flip = flip8(p, o, pos, lz);
            // 窓が開いているレーン
            let closed = _mm512_add_epi64(w, _mm512_srli_epi64(w, 16));
            let open_k = _mm512_mask_testn_epi64_mask(act, closed, splat(W_CLOSED_BIT));
            let moved = _mm512_mask_test_epi64_mask(open_k, flip, flip);
            let x1 = _mm512_xor_si512(x, bit);
            let y1 = _mm512_xor_si512(y, bit);
            let rest = _mm512_xor_si512(empties, bit);
            // 最後の空きマスに打てたら、子に降りずにスコアを求める
            let leaf_k = _mm512_mask_testn_epi64_mask(moved, rest, rest);
            let push_k = moved & !leaf_k;
            let passed_k = _mm512_test_epi64_mask(w, splat(W_PASSED_BIT));
            let stones = _mm512_popcnt_epi64(_mm512_or_si512(p, flip));
            // 2 * stones - 62 にバイアスを足したもの
            let leaf_score = _mm512_add_epi64(_mm512_add_epi64(stones, stones), splat(SCORE_BIAS - 62));

            // 2. 子に降りなかったレーンのうち、ノードが終わったもの（試すマスが無いか、窓が閉じた）
            let u1 = _mm512_xor_si512(u, bit);
            let cont_k = _mm512_mask_test_epi64_mask(open_k, u1, u1);
            let done_k = act & !push_k & !cont_k;
            // 1 手も打てなかった: パスするか、すでにパスした後なら終局
            let no_move_k = _mm512_mask_testn_epi64_mask(done_k & !leaf_k, w, splat(W_RES_MASK));
            let pass_k = no_move_k & !passed_k;
            let end_k = no_move_k & passed_k;
            let commit_k = done_k & !pass_k;
            let trap_k = _mm512_mask_test_epi64_mask(commit_k, dbit, trap);
            let pop_k = commit_k & !trap_k;
            let mut res = _mm512_and_si512(_mm512_srli_epi64(w, W_RES_SHIFT), splat(W_SCORE));
            res = _mm512_mask_mov_epi64(res, leaf_k, leaf_score);
            // ノード数は solve_small と同じ数え方になるように数える。
            // 空きマス 1 のノードは、打てたら 1、パスして相手が打てたら 2、どちらも打てなければ 0
            *node_count += (push_k.count_ones() + pass_k.count_ones()) as i32;
            if end_k != 0 {
                res = _mm512_mask_mov_epi64(res, end_k, final_score8(p, o));
                let end1_k = _mm512_mask_testn_epi64_mask(end_k, empties, _mm512_sub_epi64(empties, one));
                *node_count -= 2 * end1_k.count_ones() as i32;
            }
            // 親から見たスコア。パスした後のノードは相手の手番になっているので、符号を変えない
            let neg = _mm512_sub_epi64(bias2, res);
            let value = _mm512_mask_mov_epi64(neg, passed_k, res);
            // 親もこれで終わるなら、2 段戻る（親が trap する深さのときは戻らない）
            let parent_done_k = _mm512_cmple_epu64_mask(res, _mm512_srli_epi64(w, W_PARENT_NBETA_SHIFT))
                | _mm512_test_epi64_mask(w, splat(W_PARENT_LAST_BIT));
            let pop2_k = pop_k & parent_done_k & _mm512_testn_epi64_mask(dbit, _mm512_slli_epi64(trap, 1));
            // 親のスコアは、それまでの result と今回の値の max。それを祖父から見た値にする
            let parent_res = _mm512_and_si512(_mm512_srli_epi64(w, W_PARENT_RES_SHIFT), splat(W_SCORE));
            let parent_res = _mm512_max_epu64(parent_res, neg);
            let parent_passed_k = _mm512_test_epi64_mask(w, splat(W_PARENT_PASSED_BIT));
            let value2 = _mm512_mask_sub_epi64(parent_res, !parent_passed_k, bias2, parent_res);
            let value = _mm512_mask_mov_epi64(value, pop2_k, value2);
            // 読み出す段を決める深さ
            let load_dbit = _mm512_mask_srli_epi64(dbit, pop2_k, dbit, 1);

            // スタックの読み書き。レーンごとに深さが違うので、段ごとにマスクして行う
            let mut nx = x1;
            let mut ny = y1;
            let mut pw = zero;
            for level in 0..L {
                let store_k = _mm512_mask_test_epi64_mask(push_k, dbit, splat(1 << level));
                let load_k = _mm512_mask_test_epi64_mask(pop_k, load_dbit, splat(2 << level));
                nx = _mm512_mask_mov_epi64(nx, load_k, g.sx[level]);
                ny = _mm512_mask_mov_epi64(ny, load_k, g.sy[level]);
                pw = _mm512_mask_mov_epi64(pw, load_k, g.sw[level]);
                g.sx[level] = _mm512_mask_mov_epi64(g.sx[level], store_k, x1);
                g.sy[level] = _mm512_mask_mov_epi64(g.sy[level], store_k, y1);
                g.sw[level] = _mm512_mask_mov_epi64(g.sw[level], store_k, w);
            }

            // 次の状態
            // 子: x = !((p ^ flip) | bit), y = !(o ^ flip)
            nx = _mm512_mask_mov_epi64(nx, push_k, _mm512_ternarylogic_epi64(p, flip, bit, 0x41));
            ny = _mm512_mask_mov_epi64(ny, push_k, _mm512_ternarylogic_epi64(o, flip, flip, 0xC3));
            // パス: 手番を入れ替えて、空きマスをすべて未試行に戻す
            nx = _mm512_mask_or_epi64(nx, pass_k, y1, empties);
            ny = _mm512_mask_or_epi64(ny, pass_k, x1, empties);
            // 親に戻る: alpha と result を value との max にする
            let sv = _mm512_or_si512(value, _mm512_slli_epi64(value, W_RES_SHIFT));
            let mut nw = _mm512_mask_mov_epi64(w, pop_k, _mm512_max_epu8(pw, sv));
            // 子、パス: alpha と -beta を入れ替え、result を消す
            let swapped = _mm512_maskz_rol_epi32(0x5555, w, 16);
            // 子には、このノードの result、-beta（下位 8 ビット）とフラグも写す
            // （バイトの並べ替えは 128 ビットごとなので、上位の 64 ビットは添字が 8 ずれる）
            let lo = 0x02_80_04_80_01_00_03_02u64 as i64;
            let hi = 0x0A_80_0C_80_09_08_0B_0Au64 as i64;
            let child = _mm512_shuffle_epi8(w, _mm512_set_epi64(hi, lo, hi, lo, hi, lo, hi, lo));
            let child = _mm512_ternarylogic_epi64(child, _mm512_slli_epi64(w, 1), splat(W_PARENT_PASSED_BIT), 0xF8);
            nw = _mm512_mask_mov_epi64(nw, push_k, child);
            let last_k = _mm512_mask_testn_epi64_mask(push_k, u1, u1);
            nw = _mm512_mask_or_epi64(nw, last_k, nw, splat(W_PARENT_LAST_BIT));
            nw = _mm512_mask_or_epi64(nw, pass_k, swapped, splat(W_PASSED_BIT));
            g.x = nx;
            g.y = ny;
            g.w = nw;
            let dbit = _mm512_mask_slli_epi64(dbit, push_k, dbit, 1);
            g.dbit = _mm512_mask_srli_epi64(dbit, pop_k, load_dbit, 1);
            trap_k
        }
    }

    impl Lanes {
        #[inline(never)]
        fn run_impl<const L: usize, const ORD: usize, const G: usize>(&mut self, max_steps: usize) -> LaneMask {
            unsafe {
                let mut groups: [Group<L>; G] = std::array::from_fn(|i| {
                    let at = i * WIDTH;
                    Group {
                        x: load(&self.x, at),
                        y: load(&self.y, at),
                        w: load(&self.w, at),
                        dbit: load(&self.dbit, at),
                        trap: load(&self.trap, at),
                        sx: std::array::from_fn(|level| load(&self.stack_x[level], at)),
                        sy: std::array::from_fn(|level| load(&self.stack_y[level], at)),
                        sw: std::array::from_fn(|level| load(&self.stack_w[level], at)),
                        act: (self.act >> at) as __mmask8,
                    }
                });
                let min_trapped = self.min_trapped.min(self.act.count_ones());
                let mut node_count = 0i32;
                let mut steps = 0;
                let trapped = loop {
                    let mut trapped: LaneMask = 0;
                    for (i, g) in groups.iter_mut().enumerate() {
                        trapped |= (step::<L, ORD>(g, &mut node_count) as LaneMask) << (i * WIDTH);
                    }
                    steps += 1;
                    if trapped.count_ones() >= min_trapped || steps >= max_steps {
                        break trapped;
                    }
                };
                for (i, g) in groups.iter().enumerate() {
                    let at = i * WIDTH;
                    for level in 0..L {
                        store(&mut self.stack_x[level], at, g.sx[level]);
                        store(&mut self.stack_y[level], at, g.sy[level]);
                        store(&mut self.stack_w[level], at, g.sw[level]);
                    }
                    store(&mut self.x, at, g.x);
                    store(&mut self.y, at, g.y);
                    store(&mut self.w, at, g.w);
                    store(&mut self.dbit, at, g.dbit);
                }
                self.node_count = self.node_count.wrapping_add(node_count as isize as usize);
                self.steps += steps;
                self.lane_steps += steps * self.act.count_ones() as usize;
                trapped
            }
        }
    }
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512cd",
    target_feature = "avx512bw",
    target_feature = "avx512vpopcntdq"
)))]
mod kernel {
    use super::*;
    use std::mem::transmute;
    use std::simd::prelude::*;

    type V = u64x8;
    type M = Mask<i64, WIDTH>;

    #[inline(always)]
    fn splat(v: u64) -> V {
        V::splat(v)
    }

    #[inline(always)]
    fn nonzero(v: V) -> M {
        v.simd_ne(splat(0))
    }

    // シフト量が 64 以上なら 0 になるシフト（std::simd のシフトはシフト量を 63 でマスクする）
    #[inline(always)]
    fn shr_var(a: V, count: V) -> V {
        count.simd_lt(splat(64)).select(a >> count, splat(0))
    }

    #[inline(always)]
    fn shl_var(a: V, count: V) -> V {
        count.simd_lt(splat(64)).select(a << count, splat(0))
    }

    #[inline(always)]
    fn flip8(p: V, o: V, pos: V, lz: V) -> V {
        let om = o & splat(0x7E7E_7E7E_7E7E_7E7E);
        let zero = splat(0);
        let one = splat(1);
        let msb = splat(1 << 63);
        let mut flipped = zero;
        for i in 0..4 {
            let oo = if i == 0 { o } else { om };
            let mask = shr_var(splat(FLIP_MASK1[i]), lz);
            let outflank = shr_var(msb, (!oo & mask).leading_zeros()) & p;
            flipped |= ((zero - outflank) << 1) & mask;
            let mask = shl_var(splat(FLIP_MASK2[i]), pos);
            let outflank = !((!oo & mask) - one) & mask & p;
            flipped |= nonzero(outflank).select(outflank - one, zero) & mask;
        }
        flipped
    }

    /// 未試行のマス `u` のうち、次に試す候補。`u` が 0 でなければ 0 でないものを返す
    #[inline(always)]
    fn candidates(ordering: MoveOrdering, u: V, empties: V) -> V {
        let mut c = u;
        if ordering as usize & ORD_PARITY != 0 {
            // 32 ビットごとの popcount が、区画ごとの空きマス数になる
            let odd_of = |quadrant: u64| -> V {
                unsafe {
                    let e: u32x16 = transmute(empties & splat(quadrant));
                    let odd = (e.count_ones() & u32x16::splat(1)).simd_ne(u32x16::splat(0));
                    let q: u32x16 = transmute(splat(quadrant));
                    transmute(odd.select(q, u32x16::splat(0)))
                }
            };
            let t = c & (odd_of(QUADRANT_LOW) | odd_of(QUADRANT_HIGH));
            c = nonzero(t).select(t, c);
        }
        if ordering as usize & ORD_CORNER != 0 {
            let t = c & splat(CORNERS);
            c = nonzero(t).select(t, c);
        }
        c
    }

    #[inline(always)]
    fn max_u8(a: V, b: V) -> V {
        unsafe {
            let a: u8x64 = transmute(a);
            let b: u8x64 = transmute(b);
            transmute(a.simd_max(b))
        }
    }

    // alpha と -beta を入れ替え、result と passed を消す
    #[inline(always)]
    fn swap_window(w: V) -> V {
        ((w >> 16) & splat(W_SCORE)) | ((w & splat(W_SCORE)) << 16)
    }

    #[inline(always)]
    fn has_one_bit(v: V) -> M {
        (v & (v - splat(1))).simd_eq(splat(0))
    }

    fn final_score8(p: V, o: V) -> V {
        let pc: i64x8 = p.count_ones().cast();
        let oc: i64x8 = o.count_ones().cast();
        let win = i64x8::splat(64) - oc - oc;
        let lose = pc + pc - i64x8::splat(64);
        let s = pc.simd_gt(oc).select(win, lose);
        let s: V = pc.simd_eq(oc).select(i64x8::splat(0), s).cast();
        s + splat(SCORE_BIAS)
    }

    fn count(m: M) -> usize {
        m.to_bitmask().count_ones() as usize
    }

    #[inline(always)]
    fn group(a: &[u64; LANES], at: usize) -> V {
        V::from_slice(&a[at..at + WIDTH])
    }

    #[inline(always)]
    fn set_group(a: &mut [u64; LANES], at: usize, v: V) {
        v.copy_to_slice(&mut a[at..at + WIDTH]);
    }

    impl Lanes {
        /// いずれかのレーンが trap するか、`max_steps` ステップ進むまで動かす。
        /// 戻り値は trap したレーンのビットマスク。
        /// trap したレーンは、探索の終わったノードを見ている状態のまま止まっている
        pub(super) fn run(&mut self, max_steps: usize) -> LaneMask {
            let zero = splat(0);
            let levels = self.levels;
            let ordering = self.ordering;
            let min_trapped = self.min_trapped.min(self.act.count_ones());
            let mut node_count = 0usize;
            let mut steps = 0;
            let trapped = loop {
                let mut trapped: LaneMask = 0;
                // 遅くてよいので、状態はレジスタに持ち回らずに毎回メモリから読み書きする
                for at in (0..LANES).step_by(WIDTH) {
                    if (self.act >> at) & 0xFF == 0 {
                        continue;
                    }
                    let act = M::from_bitmask((self.act >> at) as u64 & 0xFF);
                    let trap = group(&self.trap, at);
                    let x = group(&self.x, at);
                    let y = group(&self.y, at);
                    let w = group(&self.w, at);
                    let dbit = group(&self.dbit, at);
                    // 1. 未試行の空きマスを 1 つ試す
                    // 相手の石に隣接していないマスには打てないので、候補から外す
                    let o = !x & y;
                    let side = o | ((o << 1) & splat(NOT_A_FILE)) | ((o >> 1) & splat(NOT_H_FILE));
                    let u = x & y & (side | (side << 8) | (side >> 8));
                    let empties = !(x ^ y);
                    let c = candidates(ordering, u, empties);
                    let bit = c & (zero - c);
                    let lz = bit.leading_zeros();
                    let pos = splat(63) - lz;
                    let p = x & !y;
                    let flip = flip8(p, o, pos, lz);
                    let open = act & ((w + (w >> 16)) & splat(W_CLOSED_BIT)).simd_eq(zero);
                    let moved = open & nonzero(flip);
                    let x1 = x ^ bit;
                    let y1 = y ^ bit;
                    let rest = empties ^ bit;
                    // 最後の空きマスに打てたら、子に降りずにスコアを求める
                    let leaf_m = moved & rest.simd_eq(zero);
                    let push_m = moved & !leaf_m;
                    let passed = nonzero(w & splat(W_PASSED_BIT));
                    let stones = (p | flip).count_ones();
                    let leaf_score = stones + stones + splat(SCORE_BIAS - 62);

                    // 2. 子に降りなかったレーンのうち、ノードが終わったもの
                    let u1 = u ^ bit;
                    let done = act & !push_m & !(open & nonzero(u1));
                    let no_move = done & !leaf_m & (w & splat(W_RES_MASK)).simd_eq(zero);
                    let pass_m = no_move & !passed;
                    let end_m = no_move & passed;
                    let commit_m = done & !pass_m;
                    let trap_m = commit_m & nonzero(dbit & trap);
                    let pop_m = commit_m & !trap_m;
                    let mut res = (w >> W_RES_SHIFT as u64) & splat(W_SCORE);
                    res = leaf_m.select(leaf_score, res);
                    node_count += count(push_m) + count(pass_m);
                    if end_m.any() {
                        res = end_m.select(final_score8(p, o), res);
                        node_count = node_count.wrapping_sub(2 * count(end_m & has_one_bit(empties)));
                    }
                    let neg = splat(2 * SCORE_BIAS) - res;
                    let value = passed.select(res, neg);
                    // 親もこれで終わるなら、2 段戻る（親が trap する深さのときは戻らない）
                    let parent_done = res.simd_le(w >> W_PARENT_NBETA_SHIFT as u64) | nonzero(w & splat(W_PARENT_LAST_BIT));
                    let pop2_m = pop_m & parent_done & (dbit & (trap << 1)).simd_eq(zero);
                    let parent_res = ((w >> W_PARENT_RES_SHIFT as u64) & splat(W_SCORE)).simd_max(neg);
                    let parent_passed = nonzero(w & splat(W_PARENT_PASSED_BIT));
                    let value2 = parent_passed.select(parent_res, splat(2 * SCORE_BIAS) - parent_res);
                    let value = pop2_m.select(value2, value);
                    let load_dbit = pop2_m.select(dbit >> 1, dbit);

                    // スタックの読み書き
                    let mut nx = x1;
                    let mut ny = y1;
                    let mut pw = zero;
                    for level in 0..levels {
                        let store_m = push_m & nonzero(dbit & splat(1 << level));
                        let load_m = pop_m & nonzero(load_dbit & splat(2 << level));
                        let sx = group(&self.stack_x[level], at);
                        let sy = group(&self.stack_y[level], at);
                        let sw = group(&self.stack_w[level], at);
                        nx = load_m.select(sx, nx);
                        ny = load_m.select(sy, ny);
                        pw = load_m.select(sw, pw);
                        set_group(&mut self.stack_x[level], at, store_m.select(x1, sx));
                        set_group(&mut self.stack_y[level], at, store_m.select(y1, sy));
                        set_group(&mut self.stack_w[level], at, store_m.select(w, sw));
                    }

                    // 次の状態
                    nx = push_m.select(!((p ^ flip) | bit), nx);
                    ny = push_m.select(!(o ^ flip), ny);
                    nx = pass_m.select(y1 | empties, nx);
                    ny = pass_m.select(x1 | empties, ny);
                    let sv = value | (value << W_RES_SHIFT as u64);
                    let swapped = swap_window(w);
                    let mut nw = pop_m.select(max_u8(pw, sv), w);
                    // 子には、このノードの result、-beta（下位 8 ビット）とフラグも写す
                    let mut child = swapped
                        | ((w << 8) & splat(W_SCORE << W_PARENT_RES_SHIFT))
                        | (w << 40 & splat(W_SCORE << W_PARENT_NBETA_SHIFT))
                        | ((w << 1) & splat(W_PARENT_PASSED_BIT));
                    child = nonzero(u1).select(child, child | splat(W_PARENT_LAST_BIT));
                    nw = push_m.select(child, nw);
                    nw = pass_m.select(swapped | splat(W_PASSED_BIT), nw);
                    set_group(&mut self.x, at, nx);
                    set_group(&mut self.y, at, ny);
                    set_group(&mut self.w, at, nw);
                    set_group(&mut self.dbit, at, push_m.select(dbit << 1, pop_m.select(load_dbit >> 1, dbit)));
                    trapped |= (trap_m.to_bitmask() as LaneMask) << at;
                }
                steps += 1;
                if trapped.count_ones() >= min_trapped || steps >= max_steps {
                    break trapped;
                }
            };
            self.node_count = self.node_count.wrapping_add(node_count);
            self.steps += steps;
            self.lane_steps += steps * self.act.count_ones() as usize;
            trapped
        }
    }
}

// レーンを使わない fail-soft の alpha-beta。隅を先に試す
fn solve_scalar(board: Board, (mut alpha, beta): (i8, i8), passed: bool, rem: u32, node_count: &mut usize) -> i8 {
    if rem <= 1 {
        let (score, count) = solve_last(board);
        *node_count += count;
        return score;
    }
    *node_count += 1;
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let mut res = -(BOARD_SIZE as i8);
    let mut pass = true;
    let empties = board.empty();
    for mask in [CORNERS, !CORNERS] {
        let mut remain = empties & mask;
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain &= remain - 1;
            let flip = board.flip_unchecked(pos);
            if flip == 0 {
                continue;
            }
            let next = Board {
                player: board.opponent ^ flip,
                opponent: (board.player ^ flip) | (1 << pos),
            };
            pass = false;
            res = res.max(-solve_scalar(next, (-beta, -alpha), false, rem - 1, node_count));
            alpha = alpha.max(res);
            if alpha >= beta {
                return res;
            }
        }
    }
    if pass {
        if passed {
            return board.score();
        }
        return -solve_scalar(board.pass_unchecked(), (-beta, -alpha), true, rem, node_count);
    }
    res
}

// 空きマスが 1 以下の局面は、レーンを使わずに解く。戻り値は (スコア, ノード数)
fn solve_last(board: Board) -> (i8, usize) {
    if board.empty() == 0 {
        return (board.score(), 0);
    }
    let pos = board.empty().trailing_zeros() as usize;
    if let Some(next) = board.play(pos) {
        (-next.score(), 1)
    } else if let Some(next) = board.pass_unchecked().play(pos) {
        (next.score(), 2)
    } else {
        (board.score(), 0)
    }
}

/// 上位ノード（空きマスがレーンに流す上限より多いノード）。
/// 数が少ないので、合法手をすべて生成して並べ替える。子の探索結果は fail-soft で受け取る
struct UpperNode {
    // i8 にすると、1 バイトずつ書いた直後にまとめて読むコードになって、ストアフォワーディングに失敗する
    alpha: i32,
    beta: i32,
    res: i32,
    /// moves がパス 1 つだけ（手番を入れ替えた局面）である
    pass_move: bool,
    board: Board,
    /// 並べ替えた手。上位が並べ替えのキー、下位 6 ビットが打つマス。
    /// 子局面は配るときに作り直す（ノードを小さく保って、コピーとキャッシュミスを減らす）
    moves: ArrayVec<u16, MAX_UPPER_MOVES>,
    next: usize,
}

const MAX_UPPER_MOVES: usize = 34;

impl UpperNode {
    fn empty() -> UpperNode {
        UpperNode {
            alpha: 0,
            beta: 0,
            res: 0,
            pass_move: false,
            board: Board { player: 0, opponent: 0 },
            moves: ArrayVec::new(),
            next: 0,
        }
    }

    /// index 番目の手を打った局面
    #[inline]
    fn child(&self, index: usize) -> Board {
        if self.pass_move {
            return self.board.pass_unchecked();
        }
        let pos = (self.moves[index] & 63) as usize;
        let flip = self.board.flip_unchecked(pos);
        Board {
            player: self.board.opponent ^ flip,
            opponent: (self.board.player ^ flip) | (1 << pos),
        }
    }

    // 大きいので、作り直さずにその場で書き換える
    fn reset(&mut self, board: Board, (alpha, beta): (i8, i8), passed: bool) {
        self.alpha = alpha as i32;
        self.beta = beta as i32;
        self.res = -(BOARD_SIZE as i32);
        self.pass_move = false;
        self.next = 0;
        // 相手の weighted mobility が小さい手から（fastest-first）。同じなら下位ビットのマスから
        self.board = board;
        self.moves.clear();
        let mut remain = board.mobility_bits();
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain &= remain - 1;
            let flip = board.flip_unchecked(pos);
            let next = Board {
                player: board.opponent ^ flip,
                opponent: (board.player ^ flip) | (1 << pos),
            };
            let weighted = weighted_mobility_from_bits(next.mobility_bits());
            self.moves.push(((weighted as u16) << 6) | pos as u16);
        }
        self.moves.sort_unstable();
        if self.moves.is_empty() {
            if passed {
                self.res = board.score() as i32;
            } else {
                self.pass_move = true;
                self.moves.push(0);
            }
        }
    }

    fn commit(&mut self, child_score: i8) {
        self.res = self.res.max(-(child_score as i32));
        self.alpha = self.alpha.max(self.res);
    }
}

/// 1 つの局面の上位ノードの探索。レーンごとに 1 つ持つ
struct UpperSearch {
    /// stack[..depth] が探索中のノード。その先は使い回すための領域
    stack: Vec<UpperNode>,
    depth: usize,
    /// 空きマスがこれ以下の局面はレーンで探索する
    lower_empties: u32,
}

enum UpperStep {
    /// この局面と窓をレーンで探索して、結果を `resume` に渡す
    Lane(Board, (i8, i8)),
    /// 探索が終わった
    Done(i8),
}

impl UpperSearch {
    fn new(lower_empties: u32) -> UpperSearch {
        assert!(2 <= lower_empties && lower_empties as usize <= MAX_EMPTIES);
        UpperSearch {
            stack: Vec::new(),
            depth: 0,
            lower_empties,
        }
    }

    fn begin(&mut self, board: Board, window: (i8, i8), node_count: &mut usize) -> UpperStep {
        debug_assert!(self.depth == 0);
        match self.enter(board, window, false, node_count) {
            Some(step) => step,
            None => self.advance(node_count),
        }
    }

    /// レーンに頼んだ探索の結果を受け取って、続きを進める
    fn resume(&mut self, score: i8, node_count: &mut usize) -> UpperStep {
        if self.depth == 0 {
            return UpperStep::Done(score);
        }
        self.stack[self.depth - 1].commit(score);
        self.advance(node_count)
    }

    // 局面に入る。上位ノードならスタックに積んで None を返す
    fn enter(&mut self, board: Board, window: (i8, i8), passed: bool, node_count: &mut usize) -> Option<UpperStep> {
        let rem = board.empty().count_ones();
        if rem > self.lower_empties {
            *node_count += 1;
            if self.depth == self.stack.len() {
                self.stack.push(UpperNode::empty());
            }
            self.stack[self.depth].reset(board, window, passed);
            self.depth += 1;
            return None;
        }
        if rem >= 2 {
            return Some(UpperStep::Lane(board, window));
        }
        let (score, count) = solve_last(board);
        *node_count += count;
        if self.depth == 0 {
            return Some(UpperStep::Done(score));
        }
        self.stack[self.depth - 1].commit(score);
        None
    }

    fn advance(&mut self, node_count: &mut usize) -> UpperStep {
        loop {
            let node = &mut self.stack[self.depth - 1];
            if node.alpha < node.beta && node.next < node.moves.len() {
                let child = node.child(node.next);
                node.next += 1;
                let (window, passed) = (((-node.beta) as i8, (-node.alpha) as i8), node.pass_move);
                if let Some(step) = self.enter(child, window, passed, node_count) {
                    return step;
                }
                continue;
            }
            let score = node.res as i8;
            self.depth -= 1;
            if self.depth == 0 {
                return UpperStep::Done(score);
            }
            self.stack[self.depth - 1].commit(score);
        }
    }
}

/// `problems` の各局面を窓 (alpha, beta) で fail-soft に探索し、スコアを `results` に書く。
/// 戻り値は探索したノード数。
/// 各局面の空きマスは `MAX_EMPTIES` 以下で、alpha < beta であること。
/// 探索が終わったレーンには、次の局面をその場で補充する
pub fn solve_batch(problems: &[(Board, (i8, i8))], results: &mut [i8], ordering: MoveOrdering) -> usize {
    solve_batch_two_level(problems, results, ordering, MAX_EMPTIES as u32)
}

/// `solve_batch` の二層版。空きマスが `lower_empties` より多いノードは、レーンごとのスカラーの探索で
/// 合法手を fastest-first に並べて展開し、`lower_empties` 以下の部分木だけをレーンで探索する。
/// 局面の空きマス数に上限は無い
pub fn solve_batch_two_level(
    problems: &[(Board, (i8, i8))],
    results: &mut [i8],
    ordering: MoveOrdering,
    lower_empties: u32,
) -> usize {
    let mut lanes = Lanes::new();
    lanes.ordering = ordering;
    // 部分木ごとの探索は短いので、終わったレーンが 2 本たまってから補充する
    if (lower_empties as usize) < MAX_EMPTIES {
        lanes.min_trapped = 2;
    }
    solve_batch_impl(&mut lanes, problems, results, LANES, lower_empties);
    lanes.node_count
}

// lanes_used: 使うレーン数（WIDTH の倍数）
fn solve_batch_impl(
    lanes: &mut Lanes,
    problems: &[(Board, (i8, i8))],
    results: &mut [i8],
    lanes_used: usize,
    lower_empties: u32,
) {
    assert_eq!(problems.len(), results.len());
    let mut job = [0; LANES];
    let mut upper: [UpperSearch; LANES] = std::array::from_fn(|_| UpperSearch::new(lower_empties));
    let mut next = 0;
    // 探索結果を受け取るレーンと、そのスコア。None は、まだ局面を持っていないレーン
    let mut pending: ArrayVec<(usize, Option<i8>), LANES> = (0..lanes_used).map(|lane| (lane, None)).collect();
    loop {
        for (lane, score) in pending.drain(..) {
            let mut step = match score {
                Some(score) => upper[lane].resume(score, &mut lanes.node_count),
                None => UpperStep::Done(0),
            };
            // まだ局面を持っていないレーンには、書き出す結果が無い
            let mut first = score.is_none();
            loop {
                match step {
                    UpperStep::Lane(board, (alpha, beta)) => {
                        lanes.start(lane, board, pack_window(alpha, beta));
                        break;
                    }
                    UpperStep::Done(score) => {
                        if !first {
                            results[job[lane]] = score;
                        }
                        first = false;
                        if next == problems.len() {
                            break;
                        }
                        let (board, window) = problems[next];
                        assert!(window.0 < window.1);
                        job[lane] = next;
                        next += 1;
                        step = upper[lane].begin(board, window, &mut lanes.node_count);
                    }
                }
            }
        }
        if lanes.act == 0 {
            break;
        }
        let mut trapped = lanes.run(usize::MAX);
        while trapped != 0 {
            let lane = trapped.trailing_zeros() as usize;
            trapped &= trapped - 1;
            pending.push((lane, Some(lanes.trapped_score(lane))));
            lanes.stop(lane);
        }
    }
}

const NO_PARENT: u16 = 0xFFFF;

/// 1 つの局面を全レーンで並列に探索する。
///
/// 最初はレーン 0 だけが動く。空いたレーンは、他のレーンのスタックにあるノードのうち、
/// 少なくとも 1 つの子の探索が終わっていて、まだ試していない手があるものから手を 1 つ引き取り、
/// その子を探索する。引き取った子の結果は、終わったときに元のノードへ反映する。
pub struct LaneSolver {
    lanes: Lanes,
    /// レーンが探索している局面の親ノード（レーン * 16 + 深さ）。引き取ったものでなければ NO_PARENT
    parent: [u16; LANES],
    /// ノードごとの、他のレーンが引き取って探索中の子の数
    pending: [[u8; MAX_EMPTIES]; LANES],
    /// 引き取られた子の結果を待っているレーン
    waiting: LaneMask,
    /// 引き取る子の空きマス数の下限
    pub min_split_empties: u32,
    /// 空いたレーンがあるとき、何ステップごとに引き取れる手を探すか
    pub steal_interval: usize,
    /// 使うレーン数（8 か 16）。レーンを増やすと、引き取れる手が足りずに空くレーンも増える
    pub lanes_used: usize,
    /// 空きマスがこれより多い局面は二層で解く: 上位ノードはスカラーの木として展開して
    /// 合法手を fastest-first に並べ、空きマスがこれ以下の部分木だけをレーンに流す。
    /// 上位ノードでは、長男の探索が終わったら残りの手を同時に配る。
    /// これ以下の局面は、レーンどうしで手を引き取る方式で解く
    pub lower_empties: u32,
    /// 二層で解くときに使うレーン数
    pub upper_lanes_used: usize,
    /// 二層で解くとき、レーンが空いていたら、長男の探索が終わる前のノードからも手を配るか。
    /// 0: 配らない、1: 全部の子を探索することになりそうなノードだけ、2: どのノードでも
    pub speculate: u8,
    /// 二層で解くとき、空きマスがこれ以上の上位ノードで安定石による枝刈りをする
    pub stability_cut_empties: u32,
    /// 二層で解くとき、空きマスがこれ以上の上位ノードで置換表を使う
    pub table_empties: u32,
    /// 上位ノードの置換表。局面の値の上下界なので、別の局面を解くときにもそのまま使える
    table: LocalResCache,
    generation: u32,
    /// 長男の探索が終わって、残りの手を配れるノード
    ready: Vec<u32>,
    /// 長男が終わる前でも手を配ってよいノード
    speculative: Vec<u32>,
    tree: Vec<TreeNode>,
    free_nodes: Vec<u32>,
    /// レーンが探索している部分木の親（tree の添字）
    lane_node: [u32; LANES],
    root_score: Option<i8>,
    upper_node_count: usize,
}

const NO_NODE: u32 = u32::MAX;


/// 上位ノードを展開する前に、安定石と置換表で枝刈りを試みる。
/// Err ならそのスコアで探索を終えられる。Ok なら、狭めた窓などを返す
fn probe_node(
    table: &LocalResCache,
    stability_cut_empties: u32,
    table_empties: u32,
    board: Board,
    hash: u64,
    (mut alpha, mut beta): (i8, i8),
) -> Result<Entry, i8> {
    let rem = board.empty().count_ones();
    if rem >= stability_cut_empties {
        match stability_cut(board, (alpha, beta)) {
            CutType::NoCut => {}
            CutType::MoreThanBeta(score) | CutType::LessThanAlpha(score) => return Err(score),
        }
    }
    if rem < table_empties {
        return Ok(Entry {
            window: (alpha, beta),
            range: (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
            record: false,
        });
    }
    match make_lookup_result(table.get(board, hash), (&mut alpha, &mut beta)) {
        CacheLookupResult::Cut(score) => Err(score),
        CacheLookupResult::NoCut(lower, upper, _) => Ok(Entry {
            window: (alpha, beta),
            range: (lower, upper),
            record: true,
        }),
    }
}

/// 二層で解くときの上位ノード。複数の子を同時に探索するので、スタックではなく木で持つ
struct TreeNode {
    node: UpperNode,
    /// 置換表に結果を書くときに使う。ノードに入ったときの窓と、表にあった上下界
    entry: Entry,
    parent: u32,
    /// 探索中の子の数（レーンに流したものと、上位ノードの両方）
    running: u8,
    /// 探索が終わった子の数
    finished: u8,
    /// 根からの手順（何番目の手か）を 6 ビットずつ、上位から詰めたもの。
    /// 小さいほど木の左（よい手の側）にある
    path: u64,
    depth: u8,
    /// ノードを作った時点での見込み
    kind: NodeKind,
    /// 木の中にある（片付けられていない）
    alive: bool,
    /// `ready` に入っている
    queued: bool,
    /// 探索中の子のうち、上位ノードであるもの（手の順）
    kids: ArrayVec<u32, MAX_UPPER_MOVES>,
}

/// ノードの見込み。手の順序がよければ、枝刈りされるノードは最初の手で枝刈りされる
#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeKind {
    Unknown,
    /// 全部の子を探索することになりそう
    All,
    /// 最初の手で枝刈りされそう
    Cut,
}

impl TreeNode {
    /// 次の手の、木の中での位置。探索中の子（より前の手）の中にある手のほうが小さくなる
    fn next_key(&self) -> u64 {
        self.path | path_digit(self.depth, self.node.next)
    }
}

fn path_digit(depth: u8, index: usize) -> u64 {
    // 深すぎて入りきらない分は区別しない
    if depth < 10 { (index as u64) << (58 - 6 * depth as u32) } else { 0 }
}

impl NodeKind {
    fn child(self, eldest: bool) -> NodeKind {
        match self {
            NodeKind::All => NodeKind::Cut,
            NodeKind::Cut if eldest => NodeKind::All,
            _ => NodeKind::Unknown,
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    window: (i8, i8),
    range: (i8, i8),
    /// 終わったら置換表に書く
    record: bool,
}

enum Work {
    /// この局面と窓をレーンで探索する。結果は tree の添字 .2 のノードに返す
    Lane(Board, (i8, i8), u32),
    /// レーンに流す局面は無かったが、木の形が変わった。配るノードを選び直す
    Retry,
}

impl Default for LaneSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl LaneSolver {
    pub fn new() -> LaneSolver {
        LaneSolver {
            lanes: Lanes::new(),
            parent: [NO_PARENT; LANES],
            pending: [[0; MAX_EMPTIES]; LANES],
            waiting: 0,
            min_split_empties: 4,
            steal_interval: 4,
            lanes_used: WIDTH,
            lower_empties: 6,
            upper_lanes_used: WIDTH,
            speculate: 1,
            stability_cut_empties: 8,
            table_empties: 8,
            table: LocalResCache::new(1 << 16),
            generation: 0,
            ready: Vec::new(),
            speculative: Vec::new(),
            tree: Vec::new(),
            free_nodes: Vec::new(),
            lane_node: [NO_NODE; LANES],
            root_score: None,
            upper_node_count: 0,
        }
    }

    pub fn set_ordering(&mut self, ordering: MoveOrdering) {
        self.lanes.ordering = ordering;
    }

    /// これまでに進めたステップ数と、そのうちレーンが動いていた延べ数
    pub fn steps(&self) -> (usize, usize) {
        (self.lanes.steps, self.lanes.lane_steps)
    }

    /// `board` を窓 (alpha, beta) で fail-soft に探索する。戻り値は (スコア, ノード数)。
    /// alpha < beta であること。空きマスが `lower_empties` 以下なら、`MAX_EMPTIES` 以下であること
    pub fn solve(&mut self, board: Board, (alpha, beta): (i8, i8)) -> (i8, usize) {
        let rem = board.empty().count_ones() as usize;
        assert!(alpha < beta);
        if rem <= 1 {
            return solve_last(board);
        }
        if rem > self.lower_empties as usize {
            return self.solve_two_level(board, (alpha, beta));
        }
        assert!(rem <= MAX_EMPTIES);
        debug_assert!(self.lanes.act == 0 && self.waiting == 0);
        self.lanes.levels = 0;
        self.lanes.node_count = 0;
        self.lanes.start(0, board, pack_window(alpha, beta));
        loop {
            let usable: LaneMask = !0 >> (LANES - self.lanes_used);
            let mut free = !(self.lanes.act | self.waiting) & usable;
            if free != 0 {
                self.steal(free);
                free = !(self.lanes.act | self.waiting) & usable;
            }
            debug_assert!(self.lanes.act != 0);
            let max_steps = if free != 0 { self.steal_interval } else { usize::MAX };
            let mut trapped = self.lanes.run(max_steps);
            while trapped != 0 {
                let lane = trapped.trailing_zeros() as usize;
                trapped &= trapped - 1;
                // 先に処理したレーンのせいで、探索が打ち切られていることがある
                if (self.lanes.act >> lane) & 1 == 0 {
                    continue;
                }
                if let Some(score) = self.handle_trap(lane) {
                    debug_assert!(self.lanes.act == 0 && self.waiting == 0);
                    return (score, self.lanes.node_count);
                }
            }
        }
    }

    fn solve_two_level(&mut self, board: Board, window: (i8, i8)) -> (i8, usize) {
        assert!(2 <= self.lower_empties && self.lower_empties as usize <= MAX_EMPTIES);
        debug_assert!(self.lanes.act == 0 && self.free_nodes.len() == self.tree.len());
        self.lanes.levels = 0;
        self.lanes.node_count = 0;
        self.upper_node_count = 0;
        self.root_score = None;
        self.generation = self.generation.wrapping_add(1);
        let entry = match self.probe(board, window) {
            Ok(entry) => entry,
            Err(score) => return (score, 0),
        };
        self.ready.clear();
        self.speculative.clear();
        let root = self.new_node(board, entry, false, NO_NODE, NodeKind::Unknown);
        if self.tree[root as usize].node.moves.is_empty() {
            self.settle(root);
        } else {
            self.tree[root as usize].queued = true;
            self.ready.push(root);
            if self.may_speculate(NodeKind::Unknown) {
                self.speculative.push(root);
            }
        }
        let usable: LaneMask = !0 >> (LANES - self.upper_lanes_used);
        while self.root_score.is_none() {
            let mut free = usable & !self.lanes.act;
            while free != 0 && self.root_score.is_none() {
                let Some(index) = self.next_ready() else {
                    break;
                };
                let work = self.take_move(index);
                match work {
                    Work::Lane(board, (alpha, beta), owner) => {
                        // 動いているレーンが無く、他に配れる局面も無いなら、レーンを使わずに解く。
                        // 1 レーンだけ動かすステップは、スカラーの探索より割に合わない
                        if self.lanes.act == 0 && self.next_ready().is_none() {
                            let rem = board.empty().count_ones();
                            let score = solve_scalar(board, (alpha, beta), false, rem, &mut self.upper_node_count);
                            self.commit_child(owner, score);
                            continue;
                        }
                        let lane = free.trailing_zeros() as usize;
                        free &= free - 1;
                        self.lanes.start(lane, board, pack_window(alpha, beta));
                        self.lane_node[lane] = owner;
                    }
                    Work::Retry => {}
                }
            }
            if self.root_score.is_some() {
                break;
            }
            debug_assert!(self.lanes.act != 0);
            let mut trapped = self.lanes.run(usize::MAX);
            while trapped != 0 {
                let lane = trapped.trailing_zeros() as usize;
                trapped &= trapped - 1;
                // 先に処理したレーンのせいで、探索が打ち切られていることがある
                if (self.lanes.act >> lane) & 1 == 0 {
                    continue;
                }
                let score = self.lanes.trapped_score(lane);
                self.lanes.stop(lane);
                let owner = std::mem::replace(&mut self.lane_node[lane], NO_NODE);
                self.commit_child(owner, score);
            }
        }
        (self.root_score.unwrap(), self.lanes.node_count + self.upper_node_count)
    }

    fn probe(&mut self, board: Board, window: (i8, i8)) -> Result<Entry, i8> {
        probe_node(
            &self.table,
            self.stability_cut_empties,
            self.table_empties,
            board,
            board_hash(board),
            window,
        )
    }

    fn new_node(&mut self, board: Board, entry: Entry, passed: bool, parent: u32, kind: NodeKind) -> u32 {
        self.upper_node_count += 1;
        let index = self.free_nodes.pop().unwrap_or_else(|| {
            self.tree.push(TreeNode {
                node: UpperNode::empty(),
                entry,
                parent: NO_NODE,
                running: 0,
                finished: 0,
                path: 0,
                depth: 0,
                kind: NodeKind::Unknown,
                alive: false,
                queued: false,
                kids: ArrayVec::new(),
            });
            self.tree.len() as u32 - 1
        });
        let tree_node = &mut self.tree[index as usize];
        tree_node.node.reset(board, entry.window, passed);
        tree_node.entry = entry;
        tree_node.parent = parent;
        tree_node.running = 0;
        tree_node.finished = 0;
        tree_node.kind = kind;
        tree_node.path = 0;
        tree_node.depth = 0;
        tree_node.alive = true;
        tree_node.queued = false;
        tree_node.kids.clear();
        index
    }

    fn may_speculate(&self, kind: NodeKind) -> bool {
        match self.speculate {
            0 => false,
            1 => kind == NodeKind::All,
            _ => true,
        }
    }

    /// 次に手を配るノード。長男の探索が終わったノードを優先し、無ければ先読みしてよいノード。
    /// どちらも、木の左にある手（よい手の側）を先に選ぶ
    fn next_ready(&mut self) -> Option<u32> {
        let mut best = (u64::MAX, NO_NODE);
        let mut i = 0;
        while i < self.ready.len() {
            let index = self.ready[i];
            let tree_node = &mut self.tree[index as usize];
            if tree_node.alive
                && tree_node.node.next < tree_node.node.moves.len()
                && (tree_node.finished > 0 || tree_node.running == 0)
            {
                best = best.min((tree_node.next_key(), index));
                i += 1;
            } else {
                tree_node.queued = false;
                self.ready.swap_remove(i);
            }
        }
        if best.1 != NO_NODE {
            return Some(best.1);
        }
        let mut i = 0;
        while i < self.speculative.len() {
            let index = self.speculative[i];
            let tree_node = &self.tree[index as usize];
            // 長男が終わったノードは ready に入っている
            if tree_node.alive
                && tree_node.node.next < tree_node.node.moves.len()
                && tree_node.finished == 0
                && self.may_speculate(tree_node.kind)
            {
                best = best.min((tree_node.next_key(), index));
                i += 1;
            } else {
                self.speculative.swap_remove(i);
            }
        }
        (best.1 != NO_NODE).then_some(best.1)
    }

    /// ノードの次の手を配る
    fn take_move(&mut self, index: u32) -> Work {
        let tree_node = &mut self.tree[index as usize];
        let (path, depth) = (tree_node.next_key(), tree_node.depth + 1);
        let node = &mut tree_node.node;
        let child = node.child(node.next);
        // 長男で枝刈りされなかったノードは、全部の子を探索することになりそう
        let kind = if tree_node.finished > 0 { NodeKind::All } else { tree_node.kind }.child(node.next == 0);
        node.next += 1;
        let (window, passed) = (((-node.beta) as i8, (-node.alpha) as i8), node.pass_move);
        let rem = child.empty().count_ones();
        if rem > self.lower_empties {
            tree_node.running += 1;
            let entry = match self.probe(child, window) {
                Ok(entry) => entry,
                Err(score) => {
                    self.commit_child(index, score);
                    return Work::Retry;
                }
            };
            let kid = self.new_node(child, entry, passed, index, kind);
            self.tree[index as usize].kids.push(kid);
            self.tree[kid as usize].path = path;
            self.tree[kid as usize].depth = depth;
            if self.tree[kid as usize].node.moves.is_empty() {
                // どちらも打てない局面
                self.settle(kid);
                return Work::Retry;
            }
            if self.may_speculate(kind) {
                self.speculative.push(kid);
            }
            // 新しいノードの最初の手
            return self.take_move(kid);
        }
        if rem >= 2 {
            tree_node.running += 1;
            return Work::Lane(child, window, index);
        }
        let (score, count) = solve_last(child);
        self.upper_node_count += count;
        tree_node.running += 1;
        self.commit_child(index, score);
        Work::Retry
    }

    /// 子の探索結果をノードに反映する
    fn commit_child(&mut self, index: u32, score: i8) {
        let tree_node = &mut self.tree[index as usize];
        tree_node.node.commit(score);
        tree_node.running -= 1;
        tree_node.finished += 1;
        if self.settle(index) {
            return;
        }
        // 長男が終わったので、残りの手を配れる
        let tree_node = &mut self.tree[index as usize];
        if tree_node.node.next < tree_node.node.moves.len() && !tree_node.queued {
            tree_node.queued = true;
            self.ready.push(index);
        }
    }

    /// ノードの探索が終わっていたら、片付けて結果を親に返し、true を返す
    fn settle(&mut self, index: u32) -> bool {
        let tree_node = &self.tree[index as usize];
        let node = &tree_node.node;
        let closed = node.alpha >= node.beta;
        if !closed && (node.next < node.moves.len() || tree_node.running > 0) {
            return false;
        }
        let (score, parent) = (node.res as i8, tree_node.parent);
        if tree_node.entry.record {
            let entry = tree_node.entry;
            let record = make_record(self.generation, node.board, score, None, entry.window, entry.range);
            self.table.update(&record, board_hash(node.board));
        }
        // 窓が閉じたのなら、探索中の子は要らない
        self.abort_children(index);
        self.tree[index as usize].alive = false;
        self.free_nodes.push(index);
        if parent == NO_NODE {
            self.root_score = Some(score);
            return true;
        }
        let kids = &mut self.tree[parent as usize].kids;
        let at = kids.iter().position(|&kid| kid == index).unwrap();
        kids.remove(at);
        self.commit_child(parent, score);
        true
    }

    fn abort_children(&mut self, index: u32) {
        if self.tree[index as usize].running == 0 {
            return;
        }
        for lane in 0..LANES {
            if self.lane_node[lane] == index {
                self.lane_node[lane] = NO_NODE;
                self.lanes.stop(lane);
            }
        }
        while let Some(kid) = self.tree[index as usize].kids.pop() {
            self.abort_children(kid);
            self.tree[kid as usize].alive = false;
            self.free_nodes.push(kid);
        }
        self.tree[index as usize].running = 0;
    }

    /// 空いているレーンに、他のレーンのノードから手を引き取らせる
    fn steal(&mut self, mut free: LaneMask) {
        while free != 0 {
            let lane = free.trailing_zeros() as usize;
            // 引き取れるノードのうち、空きマスが最も多いもの
            let mut best: Option<(u32, usize, usize)> = None;
            let mut busy = self.lanes.act | self.waiting;
            while busy != 0 {
                let victim = busy.trailing_zeros() as usize;
                busy &= busy - 1;
                for level in 0..=self.lanes.depth(victim) {
                    let (x, y, w) = self.lanes.node(victim, level);
                    let rem = (!(x ^ y)).count_ones();
                    if rem <= self.min_split_empties {
                        break;
                    }
                    if (x & y) == 0 || (w & W_RES_MASK) == 0 || window_closed(w) {
                        continue;
                    }
                    if best.is_none_or(|(best_rem, _, _)| rem > best_rem) {
                        best = Some((rem, victim, level));
                    }
                    break;
                }
            }
            let Some((_, victim, level)) = best else {
                return;
            };
            // 打てる手が見つかるまで、未試行のマスを試す
            let (mut x, mut y, w) = self.lanes.node(victim, level);
            let board = Board {
                player: x & !y,
                opponent: !x & y,
            };
            let mut next = None;
            while (x & y) != 0 {
                let pos = (x & y).trailing_zeros() as usize;
                x ^= 1 << pos;
                y ^= 1 << pos;
                let flip = board.flip_unchecked(pos);
                if flip != 0 {
                    next = Some(Board {
                        player: board.opponent ^ flip,
                        opponent: (board.player ^ flip) | (1 << pos),
                    });
                    break;
                }
            }
            self.lanes.set_node(victim, level, (x, y, w));
            if let Some(next) = next {
                self.lanes.start(lane, next, child_window(w));
                self.parent[lane] = (victim * 16 + level) as u16;
                self.pending[victim][level] += 1;
                self.lanes.trap[victim] |= 1 << level;
                free &= free - 1;
            }
        }
    }

    /// trap したレーンを処理する。探索全体が終わったら、そのスコアを返す
    fn handle_trap(&mut self, lane: usize) -> Option<i8> {
        let depth = self.lanes.depth(lane);
        if self.pending[lane][depth] > 0 {
            if window_closed(self.lanes.w[lane]) {
                // 引き取られた子の結果を待たずに終われる
                self.abort_thieves(lane, depth);
                if depth != 0 {
                    return None;
                }
            } else {
                self.lanes.stop(lane);
                self.waiting |= 1 << lane;
                return None;
            }
        }
        if depth != 0 {
            // 同じステップで、待つはずだった子の結果が先に届いた。そのまま親に戻ればよい
            return None;
        }
        let score = self.lanes.trapped_score(lane);
        self.lanes.stop(lane);
        let parent = self.parent[lane];
        if parent == NO_PARENT {
            return Some(score);
        }
        self.parent[lane] = NO_PARENT;
        self.commit_to(parent as usize / 16, parent as usize % 16, -score);
        None
    }

    /// 引き取って探索した子のスコアを、元のノードに反映する
    fn commit_to(&mut self, lane: usize, level: usize, score: i8) {
        self.pending[lane][level] -= 1;
        if self.pending[lane][level] == 0 && level != 0 {
            self.lanes.trap[lane] &= !(1 << level);
        }
        let (x, y, w) = self.lanes.node(lane, level);
        let w = commit_score(w, score);
        self.lanes.set_node(lane, level, (x, y, w));
        if self.lanes.depth(lane) > level {
            // 探索中の子が持っている「親の result」の写しにも反映する
            let (cx, cy, cw) = self.lanes.node(lane, level + 1);
            let s = (score as i64 + SCORE_BIAS as i64) as u64;
            let parent_res = ((cw >> W_PARENT_RES_SHIFT) & W_SCORE).max(s);
            let cw = (cw & !(W_SCORE << W_PARENT_RES_SHIFT)) | (parent_res << W_PARENT_RES_SHIFT);
            self.lanes.set_node(lane, level + 1, (cx, cy, cw));
        }
        let is_waiting = (self.waiting >> lane) & 1 != 0;
        if window_closed(w) {
            // このノードの探索は終わり。レーンがその子孫を探索中なら打ち切って、このノードに戻す
            if self.lanes.depth(lane) > level {
                self.truncate(lane, level);
            }
            if is_waiting {
                self.wake(lane);
            }
        } else if is_waiting && self.pending[lane][level] == 0 && self.lanes.depth(lane) == level {
            self.wake(lane);
        }
    }

    fn wake(&mut self, lane: usize) {
        self.waiting &= !(1 << lane);
        self.lanes.act |= 1 << lane;
    }

    /// レーンの探索を深さ `level` のノードまで巻き戻す
    fn truncate(&mut self, lane: usize, level: usize) {
        for l in level + 1..=self.lanes.depth(lane) {
            if self.pending[lane][l] > 0 {
                self.abort_thieves(lane, l);
            }
        }
        let node = self.lanes.node(lane, level);
        self.lanes.dbit[lane] = 1 << level;
        self.lanes.set_node(lane, level, node);
    }

    /// ノードから引き取られた子の探索を、すべて打ち切る
    fn abort_thieves(&mut self, lane: usize, level: usize) {
        let id = (lane * 16 + level) as u16;
        for thief in 0..LANES {
            if self.parent[thief] == id {
                for l in 0..=self.lanes.depth(thief) {
                    if self.pending[thief][l] > 0 {
                        self.abort_thieves(thief, l);
                    }
                }
                self.parent[thief] = NO_PARENT;
                self.lanes.stop(thief);
                self.waiting &= !(1 << thief);
            }
        }
        self.pending[lane][level] = 0;
        if level != 0 {
            self.lanes.trap[lane] &= !(1 << level);
        }
    }
}
