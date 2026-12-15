// AVX-512 のレーン探索の本体。ベクトルの幅ごとのモジュール（simd_endgame.rs の kernel::wide と
// kernel::half）から include! で取り込む。取り込む側が、ベクトルの型 V、命令の別名（v_...）、
// splat / load / store / pairs、定数 VECTOR_LANES / LANE_MASK / EVEN_DWORDS、型 ShiftCount を用意する

/// 各レーンで、`pos` に打ったときに返る石。`lz` は 63 - pos。
/// 打つマスが空いているかどうかは見ない。`lz` が 64 のレーンは 0 を返す。
/// 1 方向あたりの命令数を減らすため、奥原氏のページ
/// （http://www.amy.hi-ho.ne.jp/okuhara/bitboard.htm の「AVX512CD/VL (マスクレジスタ)」）の方法を使う
#[inline(always)]
unsafe fn flip(p: V, o: V, pos: V, lz: V) -> V {
    unsafe {
        let om = v_and(o, splat(0x7E7E_7E7E_7E7E_7E7E));
        let ones = splat(!0);
        let mut flipped = v_setzero();
        for i in 0..4 {
            let oo = if i == 0 { o } else { om };
            // pos より下位の方向。線上で相手の石でない最上位のマスが自分の石なら、それより上が返る。
            // 「自分の石」と「相手でも自分でもないマス」を整数として比べると、どちらが上位にあるか分かる
            let mask = v_srlv_epi64(splat(FLIP_MASK1[i]), lz);
            let mine = v_and(p, mask);
            // mask & !oo & !mine
            let other = v_ternarylogic_epi64(oo, mask, mine, 0x04);
            let below = v_srlv_epi64(ones, v_lzcnt_epi64(mine));
            let k = v_cmpgt_epi64_mask(mine, other);
            // flipped | (mask & !below)
            flipped = v_mask_ternarylogic_epi64(flipped, k, below, mask, 0xF2);
            // pos より上位の方向。相手の石でない最下位のマスまで（BLSMSK）に自分の石があれば、
            // その最下位のマスが自分の石なので、間が返る
            let mask = v_sllv_epi64(splat(FLIP_MASK2[i]), pos);
            let stop = v_andnot(oo, mask);
            // mask & (stop ^ (stop - 1))
            let upto = v_ternarylogic_epi64(mask, v_add_epi64(stop, ones), stop, 0x60);
            let k = v_test_epi64_mask(p, upto);
            // flipped | (upto & !p)
            flipped = v_mask_ternarylogic_epi64(flipped, k, p, upto, 0xF2);
        }
        flipped
    }
}

/// 未試行のマス `u` のうち、次に試す候補。`u` が 0 でなければ 0 でないものを返す
#[inline(always)]
unsafe fn candidates<const ORD: usize>(u: V, empties: V) -> V {
    unsafe {
        let mut c = u;
        if ORD & ORD_PARITY != 0 {
            // 32 ビットごとの popcount が、区画ごとの空きマス数になる
            let low = v_popcnt_epi32(v_and(empties, splat(QUADRANT_LOW)));
            let high = v_popcnt_epi32(v_and(empties, splat(QUADRANT_HIGH)));
            let one = v_set1_epi32(1);
            let low_k = v_test_epi32_mask(low, one);
            let high_k = v_test_epi32_mask(high, one);
            let odd = v_maskz_mov_epi32(low_k, splat(QUADRANT_LOW));
            let odd = v_mask_or_epi32(odd, high_k, odd, splat(QUADRANT_HIGH));
            let t = v_and(c, odd);
            c = v_mask_mov_epi64(c, v_test_epi64_mask(t, t), t);
        }
        if ORD & ORD_CORNER != 0 {
            let t = v_and(c, splat(CORNERS));
            c = v_mask_mov_epi64(c, v_test_epi64_mask(t, t), t);
        }
        c
    }
}

#[inline(never)]
unsafe fn final_score(p: V, o: V) -> V {
    unsafe {
        let pc = v_popcnt_epi64(p);
        let oc = v_popcnt_epi64(o);
        let win = v_sub_epi64(splat(64), v_add_epi64(oc, oc));
        let lose = v_sub_epi64(v_add_epi64(pc, pc), splat(64));
        let s = v_mask_mov_epi64(lose, v_cmpgt_epi64_mask(pc, oc), win);
        let s = v_maskz_mov_epi64(v_cmpneq_epi64_mask(pc, oc), s);
        v_add_epi64(s, splat(SCORE_BIAS))
    }
}

/// ベクトル 1 本分の状態。スタックもレジスタに置けるように、ここに写して使う
struct Group<const L: usize> {
    x: V,
    y: V,
    w: V,
    dbit: V,
    trap: V,
    sx: [V; L],
    sy: [V; L],
    sw: [V; L],
    act: __mmask8,
}

/// 1 ステップ進める。戻り値は trap したレーン
#[inline(always)]
unsafe fn step<const L: usize, const ORD: usize>(g: &mut Group<L>, node_count: &mut i32) -> __mmask8 {
    unsafe {
        let zero = v_setzero();
        let one = splat(1);
        let (x, y, w, dbit, trap, act) = (g.x, g.y, g.w, g.dbit, g.trap, g.act);
        let bias2 = splat(2 * SCORE_BIAS);
        // 1. 未試行の空きマスを 1 つ試す
        // 相手の石に隣接していないマスには打てないので、候補から外す
        let o = v_andnot(x, y);
        let side = v_ternarylogic_epi64(
            o,
            v_and(v_slli_epi64(o, 1), splat(NOT_A_FILE)),
            v_and(v_srli_epi64(o, 1), splat(NOT_H_FILE)),
            0xFE,
        );
        let near = v_ternarylogic_epi64(side, v_slli_epi64(side, 8), v_srli_epi64(side, 8), 0xFE);
        let u = v_ternarylogic_epi64(x, y, near, 0x80);
        // !(x ^ y)
        let empties = v_ternarylogic_epi64(x, y, y, 0xC3);
        let c = candidates::<ORD>(u, empties);
        let bit = v_and(c, v_sub_epi64(zero, c));
        let lz = v_lzcnt_epi64(bit);
        let pos = v_sub_epi64(splat(63), lz);
        let p = v_andnot(y, x);
        let flip = flip(p, o, pos, lz);
        // 窓が開いているレーン
        let closed = v_add_epi64(w, v_srli_epi64(w, 16));
        let open_k = v_mask_testn_epi64_mask(act, closed, splat(W_CLOSED_BIT));
        let moved = v_mask_test_epi64_mask(open_k, flip, flip);
        let x1 = v_xor(x, bit);
        let y1 = v_xor(y, bit);
        let rest = v_xor(empties, bit);
        // 最後の空きマスに打てたら、子に降りずにスコアを求める
        let leaf_k = v_mask_testn_epi64_mask(moved, rest, rest);
        let push_k = moved & !leaf_k;
        let passed_k = v_test_epi64_mask(w, splat(W_PASSED_BIT));
        let stones = v_popcnt_epi64(v_or(p, flip));
        // 2 * stones - 62 にバイアスを足したもの
        let leaf_score = v_add_epi64(v_add_epi64(stones, stones), splat(SCORE_BIAS - 62));

        // 2. 子に降りなかったレーンのうち、ノードが終わったもの（試すマスが無いか、窓が閉じた）
        let u1 = v_xor(u, bit);
        let cont_k = v_mask_test_epi64_mask(open_k, u1, u1);
        let done_k = act & !push_k & !cont_k;
        // 1 手も打てなかった: パスするか、すでにパスした後なら終局
        let no_move_k = v_mask_testn_epi64_mask(done_k & !leaf_k, w, splat(W_RES_MASK));
        let pass_k = no_move_k & !passed_k;
        let end_k = no_move_k & passed_k;
        let commit_k = done_k & !pass_k;
        let trap_k = v_mask_test_epi64_mask(commit_k, dbit, trap);
        let pop_k = commit_k & !trap_k;
        let mut res = v_and(v_srli_epi64::<{ W_RES_SHIFT as ShiftCount }>(w), splat(W_SCORE));
        res = v_mask_mov_epi64(res, leaf_k, leaf_score);
        // ノード数は solve_small と同じ数え方になるように数える。
        // 空きマス 1 のノードは、打てたら 1、パスして相手が打てたら 2、どちらも打てなければ 0
        *node_count += (push_k.count_ones() + pass_k.count_ones()) as i32;
        if end_k != 0 {
            res = v_mask_mov_epi64(res, end_k, final_score(p, o));
            let end1_k = v_mask_testn_epi64_mask(end_k, empties, v_sub_epi64(empties, one));
            *node_count -= 2 * end1_k.count_ones() as i32;
        }
        // 親から見たスコア。パスした後のノードは相手の手番になっているので、符号を変えない
        let neg = v_sub_epi64(bias2, res);
        let value = v_mask_mov_epi64(neg, passed_k, res);
        // 親もこれで終わるなら、2 段戻る（親が trap する深さのときは戻らない）
        let parent_done_k = v_cmple_epu64_mask(res, v_srli_epi64::<{ W_PARENT_NBETA_SHIFT as ShiftCount }>(w))
            | v_test_epi64_mask(w, splat(W_PARENT_LAST_BIT));
        let pop2_k = pop_k & parent_done_k & v_testn_epi64_mask(dbit, v_slli_epi64(trap, 1));
        // 親のスコアは、それまでの result と今回の値の max。それを祖父から見た値にする
        let parent_res = v_and(v_srli_epi64::<{ W_PARENT_RES_SHIFT as ShiftCount }>(w), splat(W_SCORE));
        let parent_res = v_max_epu64(parent_res, neg);
        let parent_passed_k = v_test_epi64_mask(w, splat(W_PARENT_PASSED_BIT));
        let value2 = v_mask_sub_epi64(parent_res, !parent_passed_k, bias2, parent_res);
        let value = v_mask_mov_epi64(value, pop2_k, value2);
        // 読み出す段を決める深さ
        let load_dbit = v_mask_srli_epi64(dbit, pop2_k, dbit, 1);

        // スタックの読み書き。レーンごとに深さが違うので、段ごとにマスクして行う
        let mut nx = x1;
        let mut ny = y1;
        let mut pw = zero;
        for level in 0..L {
            let store_k = v_mask_test_epi64_mask(push_k, dbit, splat(1 << level));
            let load_k = v_mask_test_epi64_mask(pop_k, load_dbit, splat(2 << level));
            nx = v_mask_mov_epi64(nx, load_k, g.sx[level]);
            ny = v_mask_mov_epi64(ny, load_k, g.sy[level]);
            pw = v_mask_mov_epi64(pw, load_k, g.sw[level]);
            g.sx[level] = v_mask_mov_epi64(g.sx[level], store_k, x1);
            g.sy[level] = v_mask_mov_epi64(g.sy[level], store_k, y1);
            g.sw[level] = v_mask_mov_epi64(g.sw[level], store_k, w);
        }

        // 次の状態
        // 子: x = !((p ^ flip) | bit), y = !(o ^ flip)
        nx = v_mask_mov_epi64(nx, push_k, v_ternarylogic_epi64(p, flip, bit, 0x41));
        ny = v_mask_mov_epi64(ny, push_k, v_ternarylogic_epi64(o, flip, flip, 0xC3));
        // パス: 手番を入れ替えて、空きマスをすべて未試行に戻す
        nx = v_mask_or_epi64(nx, pass_k, y1, empties);
        ny = v_mask_or_epi64(ny, pass_k, x1, empties);
        // 親に戻る: alpha と result を value との max にする
        let sv = v_or(value, v_slli_epi64::<{ W_RES_SHIFT as ShiftCount }>(value));
        let mut nw = v_mask_mov_epi64(w, pop_k, v_max_epu8(pw, sv));
        // 子、パス: alpha と -beta を入れ替え、result を消す
        let swapped = v_maskz_rol_epi32(EVEN_DWORDS, w, 16);
        // 子には、このノードの result、-beta（下位 8 ビット）とフラグも写す
        // （バイトの並べ替えは 128 ビットごとなので、上位の 64 ビットは添字が 8 ずれる）
        let lo = 0x02_80_04_80_01_00_03_02u64 as i64;
        let hi = 0x0A_80_0C_80_09_08_0B_0Au64 as i64;
        let child = v_shuffle_epi8(w, pairs(hi, lo));
        let child = v_ternarylogic_epi64(child, v_slli_epi64(w, 1), splat(W_PARENT_PASSED_BIT), 0xF8);
        nw = v_mask_mov_epi64(nw, push_k, child);
        let last_k = v_mask_testn_epi64_mask(push_k, u1, u1);
        nw = v_mask_or_epi64(nw, last_k, nw, splat(W_PARENT_LAST_BIT));
        nw = v_mask_or_epi64(nw, pass_k, swapped, splat(W_PASSED_BIT));
        g.x = nx;
        g.y = ny;
        g.w = nw;
        let dbit = v_mask_slli_epi64(dbit, push_k, dbit, 1);
        g.dbit = v_mask_srli_epi64(dbit, pop_k, load_dbit, 1);
        trap_k
    }
}

/// いずれかのレーンが trap するか、`max_steps` ステップ進むまで、下位の G 本のベクトルにあるレーンを動かす
#[inline(never)]
pub(super) fn run_impl<const L: usize, const ORD: usize, const G: usize>(
    lanes: &mut Lanes,
    max_steps: usize,
) -> LaneMask {
    unsafe {
        let mut groups: [Group<L>; G] = std::array::from_fn(|i| {
            let at = i * VECTOR_LANES;
            Group {
                x: load(&lanes.x, at),
                y: load(&lanes.y, at),
                w: load(&lanes.w, at),
                dbit: load(&lanes.dbit, at),
                trap: load(&lanes.trap, at),
                sx: std::array::from_fn(|level| load(&lanes.stack_x[level], at)),
                sy: std::array::from_fn(|level| load(&lanes.stack_y[level], at)),
                sw: std::array::from_fn(|level| load(&lanes.stack_w[level], at)),
                act: ((lanes.act >> at) as __mmask8) & LANE_MASK,
            }
        });
        let min_trapped = lanes.min_trapped.min(lanes.act.count_ones());
        let mut node_count = 0i32;
        let mut steps = 0;
        let trapped = loop {
            let mut trapped: LaneMask = 0;
            for (i, g) in groups.iter_mut().enumerate() {
                trapped |= (step::<L, ORD>(g, &mut node_count) as LaneMask) << (i * VECTOR_LANES);
            }
            steps += 1;
            if trapped.count_ones() >= min_trapped || steps >= max_steps {
                break trapped;
            }
        };
        for (i, g) in groups.iter().enumerate() {
            let at = i * VECTOR_LANES;
            for level in 0..L {
                store(&mut lanes.stack_x[level], at, g.sx[level]);
                store(&mut lanes.stack_y[level], at, g.sy[level]);
                store(&mut lanes.stack_w[level], at, g.sw[level]);
            }
            store(&mut lanes.x, at, g.x);
            store(&mut lanes.y, at, g.y);
            store(&mut lanes.w, at, g.w);
            store(&mut lanes.dbit, at, g.dbit);
        }
        lanes.node_count = lanes.node_count.wrapping_add(node_count as isize as usize);
        lanes.steps += steps;
        lanes.lane_steps += steps * lanes.act.count_ones() as usize;
        trapped
    }
}
