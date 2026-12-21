#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
#[cfg(target_feature = "avx2")]
use core::arch::x86_64::*;
use std::fs::File;
use std::io::Read;
use std::ops::RangeInclusive;
use std::path::Path;
use std::simd::prelude::*;
use yaml_rust::yaml;

struct EvaluatorConfig {
    masks: Vec<u64>,
    stones_range: RangeInclusive<i8>,
}

struct EvaluatorPattern {
    mask: u64,
    offset: usize,
    pattern_count: usize,
}

impl EvaluatorConfig {
    fn from_file(config_path: &Path) -> Option<EvaluatorConfig> {
        let mut config_file = File::open(config_path).ok()?;
        let mut config_string = String::new();
        config_file.read_to_string(&mut config_string).ok()?;
        let config_objs = yaml::YamlLoader::load_from_str(&config_string).ok()?;
        let config = &config_objs[0];
        let masks = config["masks"]
            .as_vec()?
            .iter()
            .map(|e| u64::from_str_radix(e.as_str().unwrap(), 2).unwrap())
            .collect();
        let stones_range_yaml = &config["stone_counts"];
        let from = stones_range_yaml["from"].as_i64()? as i8;
        let to = stones_range_yaml["to"].as_i64()? as i8;
        let stones_range = from..=to;
        Some(EvaluatorConfig {
            masks,
            stones_range,
        })
    }

    fn pattern_info(&self) -> (Vec<EvaluatorPattern>, usize, usize) {
        let mut patterns = Vec::new();
        let mut offset = 0;
        for &mask in self.masks.iter() {
            let mask_size = popcnt(mask);
            let pattern_count = pow3(mask_size);
            patterns.push(EvaluatorPattern {
                mask,
                offset,
                pattern_count,
            });
            offset += pattern_count;
        }
        (patterns, offset, NON_PATTERN_SCORES)
    }
}

/// 評価関数の config.yaml に書かれたパターンのマスクを読む
pub fn load_pattern_masks(config_path: &Path) -> Option<Vec<u64>> {
    Some(EvaluatorConfig::from_file(config_path)?.masks)
}

struct PatternWeightTable {
    mask: u64,
    weights: Vec<i16>,
}

struct WeightTable {
    pattern_tables: Vec<PatternWeightTable>,
    p_mobility_score: i16,
    o_mobility_score: i16,
    parity_score: i16,
    constant_score: i16,
}

struct FoldedEvaluator {
    config: EvaluatorConfig,
    weights: Vec<WeightTable>,
}

impl FoldedEvaluator {
    fn load_weight(path: &Path, length: usize) -> Option<Vec<i16>> {
        let mut value_file = File::open(path).ok()?;
        let mut buf = vec![0u8; length * 8];
        value_file.read_exact(&mut buf).ok()?;
        let mut v = Vec::with_capacity(length);
        for i in 0usize..length {
            let mut ary: [u8; 8] = Default::default();
            ary.copy_from_slice(&buf[(8 * i)..(8 * (i + 1))]);
            let raw_weight = f64::from_ne_bytes(ary);
            v.push(
                (SCALE as f64 * raw_weight)
                    .max(SCALE as f64 * -64.0)
                    .min(SCALE as f64 * 64.0)
                    .round() as i16,
            );
        }
        Some(v)
    }

    fn smooth_weight(weights: &[Vec<i16>], length: usize, window_size: i8) -> Vec<Vec<i16>> {
        assert_eq!(window_size % 2, 1);
        let half_window = window_size / 2;
        let mut result = vec![vec![0; length]; weights.len()];
        for (i, w) in result.iter_mut().enumerate() {
            for (k, e) in w.iter_mut().enumerate() {
                for d in -half_window..=half_window {
                    let j = i as isize + d as isize;
                    let j = if j < 0 { 0 } else { j as usize };
                    let j = if j >= weights.len() {
                        weights.len() - 1
                    } else {
                        j
                    };
                    *e += weights[j][k];
                }
                *e /= window_size as i16;
            }
        }
        result
    }

    fn load_all_weights(table_path: &Path, config: &EvaluatorConfig, length: usize) -> Vec<Vec<i16>> {
        let mut weights = Vec::new();
        for num in config.stones_range.clone() {
            let path = table_path.join(format!("value{}", num));
            weights.push(Self::load_weight(&path, length).unwrap());
        }
        weights
    }

    fn unpack_weights(weights: &[i16], patterns: &[EvaluatorPattern], non_patterns_offset: usize) -> WeightTable {
        let mut pattern_tables = Vec::new();
        for pattern in patterns {
            pattern_tables.push(PatternWeightTable {
                mask: pattern.mask,
                weights: weights[pattern.offset..(pattern.offset + pattern.pattern_count)].to_vec(),
            });
        }
        let p_mobility_score = weights[non_patterns_offset];
        let o_mobility_score = weights[non_patterns_offset + 1];
        let parity_score = weights[non_patterns_offset + 2];
        let constant_score = weights[non_patterns_offset + 3];
        WeightTable {
            pattern_tables,
            p_mobility_score,
            o_mobility_score,
            parity_score,
            constant_score,
        }
    }

    fn load(path: &Path) -> Option<FoldedEvaluator> {
        let config_path = path.join("config.yaml");
        let config = EvaluatorConfig::from_file(&config_path)?;
        let (patterns, pettern_weights_length, non_patterns_count) = config.pattern_info();
        let packed_weights = Self::load_all_weights(path, &config, pettern_weights_length + non_patterns_count);
        let smoothed_packed_weights = Self::smooth_weight(
            &packed_weights,
            pettern_weights_length + non_patterns_count,
            1,
        );
        let weights = smoothed_packed_weights
            .iter()
            .map(|packed| Self::unpack_weights(packed, &patterns, pettern_weights_length))
            .collect();
        Some(FoldedEvaluator { config, weights })
    }
}

// interprete base-2 number as base-3 number
// base_2_to_3(x) := radix_parse(radix_fmt(x, 2), 3)
const fn base_2_to_3(mut x: usize) -> usize {
    let mut base3 = 0;
    let mut pow3 = 1;
    while x > 0 {
        base3 += (x % 2) * pow3;
        pow3 *= 3;
        x /= 2;
    }
    base3
}

const NON_PATTERN_SCORES: usize = 4;

const BASE_2_TO_3_TABLE_BITS: usize = 13;
const BASE_2_TO_3: [usize; 1 << BASE_2_TO_3_TABLE_BITS] = {
    let mut table = [0usize; 1 << BASE_2_TO_3_TABLE_BITS];
    let mut i = 0;
    while i < table.len() {
        table[i] = base_2_to_3(i);
        i += 1;
    }
    table
};

// x = R^rot M ^ mirror
struct SquareGroup {
    rot: u8,
    mirror: u8,
}

impl SquareGroup {
    #[allow(dead_code)]
    fn compose(&self, rhs: &Self) -> Self {
        let rot = if self.mirror != 0 {
            (4 + self.rot - rhs.rot) % 4
        } else {
            (self.rot + rhs.rot) % 4
        };
        Self {
            rot,
            mirror: (self.mirror + rhs.mirror) % 2,
        }
    }

    fn apply(&self, mut bits: u64) -> u64 {
        if self.mirror != 0 {
            bits = flip_diag(bits);
        }
        for _ in 0..self.rot {
            bits = rot90(bits);
        }
        bits
    }

    fn all_elements() -> Vec<Self> {
        let mut res = Vec::new();
        for rot in 0..4 {
            for mirror in 0..2 {
                res.push(Self { rot, mirror });
            }
        }
        res
    }
}

struct PatternPermutation {
    perms: Vec<(u64, Vec<usize>)>,
}

impl PatternPermutation {
    fn permute_indices_base2(mask: u64) -> PatternPermutation {
        let pattern_size = mask.count_ones();
        let table_size = (1 << pattern_size) as usize;
        PatternPermutation {
            perms: SquareGroup::all_elements()
                .iter()
                .map(|op| {
                    let pattern = op.apply(mask);
                    let permutation = (0..table_size)
                        .map(|pidx| {
                            let bits = (pidx as u64).pdep(mask);
                            op.apply(bits).pext(pattern) as usize
                        })
                        .collect();
                    (pattern, permutation)
                })
                .collect(),
        }
    }

    fn permute_indices(mask: u64) -> PatternPermutation {
        let pattern_size = mask.count_ones();
        PatternPermutation {
            perms: Self::permute_indices_base2(mask)
                .perms
                .iter()
                .map(|(pattern, perm_base2)| {
                    let mut perm_base3 = vec![0; pow3(pattern_size as i8)];
                    for pidx in 0..(1 << pattern_size) {
                        let remain = ((1 << pattern_size) - 1) ^ pidx;
                        let mut oidx = (1 << pattern_size) - 1;
                        while oidx as isize >= 0 {
                            oidx &= remain;
                            let orig_index = BASE_2_TO_3[pidx] + BASE_2_TO_3[oidx] * 2;
                            let t_pidx = perm_base2[pidx];
                            let t_oidx = perm_base2[oidx];
                            let index = BASE_2_TO_3[t_pidx] + BASE_2_TO_3[t_oidx] * 2;
                            perm_base3[index] = orig_index;
                            oidx = oidx.wrapping_sub(1);
                        }
                    }
                    (*pattern, perm_base3)
                })
                .collect(),
        }
    }

    fn expand_weights_by_d4(&self, weights: &[i16]) -> Vec<PatternWeightTable> {
        self.perms
            .iter()
            .map(|(pattern, perm_base3)| {
                let mut permuted_weights = vec![0; perm_base3.len()];
                for (i, &p) in perm_base3.iter().enumerate() {
                    permuted_weights[i] = weights[p];
                }
                PatternWeightTable {
                    mask: *pattern,
                    weights: permuted_weights,
                }
            })
            .collect()
    }

    fn expand_weights_with_compaction(&self, weights: &[i16]) -> Vec<PatternWeightTable> {
        let mut result: Vec<PatternWeightTable> = Vec::new();
        for table in self.expand_weights_by_d4(weights) {
            if let Some(ref_table) = result
                .iter_mut()
                .find(|ref_table| ref_table.mask == table.mask)
            {
                for (w, &e) in ref_table.weights.iter_mut().zip(table.weights.iter()) {
                    *w += e;
                }
            } else {
                result.push(table);
            }
        }
        result
    }
}

// pext の順（mask のビットの昇順）にインデックスを数えた重みテーブル `weights` を、
// `cells` の順（k 番目のマスが 3^k の桁）に数えたものに並べ替える
fn reorder_weights(weights: &[i16], mask: u64, cells: &[u64]) -> Vec<i16> {
    // cells[k] が pext の順で何桁目かを表す 3 のべき
    let pext_pows: Vec<usize> = cells
        .iter()
        .map(|&cell| pow3(popcnt(mask & (cell - 1))))
        .collect();
    let mut result = vec![0; weights.len()];
    let mut digits = vec![0usize; cells.len()];
    let mut pext_index = 0;
    for value in result.iter_mut() {
        *value = weights[pext_index];
        // cells の順のインデックスを1増やし、pext の順のインデックスを合わせて更新する
        for (digit, &pow) in digits.iter_mut().zip(pext_pows.iter()) {
            if *digit < 2 {
                *digit += 1;
                pext_index += pow;
                break;
            }
            *digit = 0;
            pext_index -= 2 * pow;
        }
    }
    result
}

struct Parameters {
    pattern_weights: Vec<i16>,
    // パターンの対称形ごとの、インデックスの各桁に対応するマス（1ビットの u64。k 番目が 3^k の桁）
    cell_orders: Vec<Vec<u64>>,
    offsets: Vec<u32>,
    p_mobility_score: i16,
    o_mobility_score: i16,
    parity_score: i16,
    constant_score: i16,
}

impl Parameters {
    // 盤面上の対称形ごとに重みテーブルを作る。
    // 対称形のインデックスは、元のパターンのマスを対称変換で写した順に数える（cell_orders）。
    // こう数えると、同じパターンの対称形どうしはたいてい同じ重みテーブルになるので、
    // 中身が一致するテーブルは1つにまとめて共有する。テーブルが小さくなり、評価時のキャッシュミスが減る
    fn new(table: &WeightTable) -> Option<Parameters> {
        let mut pattern_weights: Vec<i16> = Vec::new();
        let mut cell_orders = Vec::new();
        let mut offsets = Vec::new();
        for base in table.pattern_tables.iter() {
            let base_cells: Vec<u64> = (0..BOARD_SIZE)
                .filter(|&c| (base.mask >> c) & 1 == 1)
                .map(|c| 1u64 << c)
                .collect();
            let perm = PatternPermutation::permute_indices(base.mask);
            // このパターンについて格納したテーブルの先頭位置
            let mut stored_offsets: Vec<usize> = Vec::new();
            for instance in perm.expand_weights_with_compaction(&base.weights) {
                let op = SquareGroup::all_elements()
                    .into_iter()
                    .find(|op| op.apply(base.mask) == instance.mask)?;
                let cells: Vec<u64> = base_cells.iter().map(|&cell| op.apply(cell)).collect();
                let weights = reorder_weights(&instance.weights, instance.mask, &cells);
                let len = weights.len();
                let offset = match stored_offsets
                    .iter()
                    .copied()
                    .find(|&o| pattern_weights[o..(o + len)] == weights[..])
                {
                    Some(o) => o,
                    None => {
                        let o = pattern_weights.len();
                        pattern_weights.extend(&weights);
                        stored_offsets.push(o);
                        o
                    }
                };
                offsets.push(offset as u32);
                cell_orders.push(cells);
            }
        }
        // padding for vectorization
        let offset = pattern_weights.len();
        pattern_weights.push(0);
        while offsets.len() % 16 != 0 {
            offsets.push(offset as u32);
        }
        Some(Parameters {
            pattern_weights,
            cell_orders,
            offsets,
            p_mobility_score: table.p_mobility_score,
            o_mobility_score: table.o_mobility_score,
            parity_score: table.parity_score,
            constant_score: table.constant_score,
        })
    }

    fn fold_parity(&mut self, stone_count: i8) {
        if stone_count % 2 == 1 {
            self.constant_score += self.parity_score;
        }
        self.parity_score = 0;
    }
}

// not configuable
const INDICES_VECTORIZER_VECTOR_ELEMENTS: usize = 16;

// N: パターンの対称形のインデックスを入れる u16x16 の本数（対称形の数を 16 ずつに切り上げたもの）
pub(crate) struct IndicesVectorizer<const W: usize, const N: usize> {
    indices: Vec<u16>,
}

impl<const W: usize, const N: usize> IndicesVectorizer<W, N> {
    const LEN: usize = N * INDICES_VECTORIZER_VECTOR_ELEMENTS;

    // cell_orders: パターンの対称形ごとの、インデックスの各桁に対応するマス（Parameters::cell_orders）
    pub(crate) fn new(cell_orders: &[Vec<u64>]) -> Self {
        assert!(cell_orders.len() <= Self::LEN);
        let chunk_count = (64 + W - 1) / W;
        let mut indices = Vec::new();
        for chunk_idx in 0..chunk_count {
            let shift = chunk_idx * W;
            for bits in 0..(1u64 << W) {
                let chunk_bits = bits << shift;
                for cells in cell_orders {
                    let mut index = 0;
                    let mut pow = 1;
                    for &cell in cells {
                        if chunk_bits & cell != 0 {
                            index += pow;
                        }
                        pow *= 3;
                    }
                    indices.push(index as u16);
                }
                while indices.len() % Self::LEN != 0 {
                    indices.push(0);
                }
            }
        }
        Self { indices }
    }

    #[inline]
    pub(crate) fn feature_indices(&self, board: Board) -> [u16x16; N] {
        let mut indices = [Simd::splat(0); N];
        let mask: u64 = (1 << W) - 1;
        let chunk_count = (64 + W - 1) / W;
        for chunk_idx in 0..chunk_count {
            let pidx = ((board.player >> (chunk_idx * W)) & mask) as usize;
            let oidx = ((board.opponent >> (chunk_idx * W)) & mask) as usize;
            let offset_base_p = Self::LEN * (pidx + (1 << W) * chunk_idx);
            let offset_base_o = Self::LEN * (oidx + (1 << W) * chunk_idx);
            for (vidx, idx) in indices.iter_mut().enumerate() {
                let vp = Simd::from_slice(unsafe {
                    self.indices
                        .get_unchecked((offset_base_p + 16 * vidx)..(offset_base_p + 16 * (vidx + 1)))
                });
                let vo = Simd::from_slice(unsafe {
                    self.indices
                        .get_unchecked((offset_base_o + 16 * vidx)..(offset_base_o + 16 * (vidx + 1)))
                });
                *idx += vp + vo + vo;
            }
        }
        indices
    }

    // マス `pos` だけに石がある場合の feature_indices の手番側の寄与
    #[inline]
    fn square_indices(&self, pos: usize) -> [u16x16; N] {
        let chunk_idx = pos / W;
        let bits = 1usize << (pos % W);
        let offset_base = Self::LEN * (bits + (1 << W) * chunk_idx);
        let mut indices = [Simd::splat(0); N];
        for (vidx, idx) in indices.iter_mut().enumerate() {
            *idx = Simd::from_slice(unsafe {
                self.indices
                    .get_unchecked((offset_base + 16 * vidx)..(offset_base + 16 * (vidx + 1)))
            });
        }
        indices
    }

    // 子局面のインデックスを、親局面からの差分で求める。
    // インデックスは各マスの寄与の和（手番側の石は1倍、相手の石は2倍）なので、
    // 手番を入れ替えた親局面のインデックス `base`（`feature_indices(board.pass_unchecked())`）に、
    // 置いた石と返した石の寄与（相手の石として2倍、返した石は元の1倍を引いて差し引き1倍）を足せばよい
    #[inline]
    pub(crate) fn child_indices(&self, base: &[u16x16; N], board: Board, child: Board) -> [u16x16; N] {
        let placed = board.empty() & !child.empty();
        let flipped = board.opponent & !child.player;
        let mut vidx = *base;
        let placed_indices = self.square_indices(placed.trailing_zeros() as usize);
        for (idx, &v) in vidx.iter_mut().zip(placed_indices.iter()) {
            *idx += v + v;
        }
        let mut remain = flipped;
        while remain != 0 {
            let pos = remain.trailing_zeros() as usize;
            remain &= remain - 1;
            for (idx, &v) in vidx.iter_mut().zip(self.square_indices(pos).iter()) {
                *idx += v;
            }
        }
        vidx
    }
}

// configuable
pub(crate) const INDICES_VECTORIZER_PACK_SIZE: usize = 8;

pub(crate) fn pow3(x: i8) -> usize {
    if x == 0 {
        1
    } else {
        3 * pow3(x - 1)
    }
}

pub(crate) const SCALE: i16 = 256;
pub(crate) const EVAL_SCORE_MAX: i16 = BOARD_SIZE as i16 * SCALE;
pub(crate) const EVAL_SCORE_MIN: i16 = -EVAL_SCORE_MAX;

pub(crate) fn smooth_val(raw_score: i32) -> i16 {
    let scale32 = SCALE as i32;
    (if raw_score > 63 * scale32 {
        (BOARD_SIZE as i32) * scale32 - scale32 * scale32 / (raw_score - 62 * scale32)
    } else if raw_score < -63 * scale32 {
        -(BOARD_SIZE as i32) * scale32 - scale32 * scale32 / (raw_score + 62 * scale32)
    } else {
        raw_score
    }) as i16
}

// パターンの対称形を u16x16 N 本に入れて評価する評価関数
struct PatternEvaluator<const N: usize> {
    stones_range: RangeInclusive<i8>,
    params: Vec<Parameters>,
    vectorizer: IndicesVectorizer<INDICES_VECTORIZER_PACK_SIZE, N>,
}

impl<const N: usize> PatternEvaluator<N> {
    fn new(stones_range: RangeInclusive<i8>, params: Vec<Parameters>) -> Self {
        let cell_orders = &params.first().unwrap().cell_orders;
        // インデックスの計算は全ステージで共通なので、マスの順も全ステージで同じでなければならない
        assert!(params.iter().all(|param| param.cell_orders == *cell_orders));
        assert!(params
            .iter()
            .all(|param| param.offsets.len() == N * INDICES_VECTORIZER_VECTOR_ELEMENTS));
        let vectorizer = IndicesVectorizer::new(cell_orders);
        Self {
            stones_range,
            params,
            vectorizer,
        }
    }

    // feature "wide_avx512" 用。u16x16 を 32 ビットの 16 要素に広げて、1回の gather で引く
    #[cfg(all(target_feature = "avx512f", feature = "wide_avx512"))]
    #[inline]
    fn lookup_patterns(param: &Parameters, vidx: [u16x16; N]) -> i32 {
        unsafe {
            // 重みは 16 ビットで足し合わせる（wrap する）
            let mut sum = _mm256_setzero_si256();
            for (i, idx) in vidx.iter().enumerate() {
                let offset = _mm512_add_epi32(
                    _mm512_cvtepu16_epi32((*idx).into()),
                    _mm512_loadu_si512(param.offsets.get_unchecked(16 * i) as *const u32 as *const __m512i),
                );
                let weights = _mm512_i32gather_epi32(offset, param.pattern_weights.as_ptr() as *const i32, 2);
                sum = _mm256_add_epi16(sum, _mm512_cvtepi32_epi16(weights));
            }
            u16x16::from(sum).reduce_sum() as i16 as i32
        }
    }

    #[cfg(all(
        target_feature = "avx2",
        not(all(target_feature = "avx512f", feature = "wide_avx512"))
    ))]
    #[inline]
    fn lookup_patterns(param: &Parameters, vidx: [u16x16; N]) -> i32 {
        // u16x16 を 32 ビットの 8 要素ずつ（要素 0-7 と 8-15）に広げる
        #[inline]
        fn unpack_idx(idx: __m256i) -> (__m256i, __m256i) {
            const MM_PERM_ACBD: i32 = 0b11011000;
            unsafe {
                let permed = _mm256_permute4x64_epi64(idx, MM_PERM_ACBD);
                let lo = _mm256_unpacklo_epi16(permed, _mm256_setzero_si256());
                let hi = _mm256_unpackhi_epi16(permed, _mm256_setzero_si256());
                (lo, hi)
            }
        }
        #[inline]
        fn gather_weight(param: &Parameters, idx: __m256i, start: usize) -> __m256i {
            unsafe {
                let offset = _mm256_add_epi32(
                    idx,
                    _mm256_loadu_si256(param.offsets.get_unchecked(start) as *const u32 as *const __m256i),
                );
                _mm256_i32gather_epi32(param.pattern_weights.as_ptr() as *const i32, offset, 2)
            }
        }
        unsafe {
            // 重みは 16 ビットで足し合わせる（wrap する）
            let mut sum = _mm256_setzero_si256();
            for (i, idx) in vidx.iter().enumerate() {
                let (lo, hi) = unpack_idx((*idx).into());
                let w_lo = gather_weight(param, lo, 16 * i);
                let w_hi = gather_weight(param, hi, 16 * i + 8);
                sum = _mm256_add_epi16(
                    sum,
                    _mm256_blend_epi16(w_lo, _mm256_slli_epi32(w_hi, 16), 0b10101010),
                );
            }
            u16x16::from(sum).reduce_sum() as i16 as i32
        }
    }

    #[cfg(not(target_feature = "avx2"))]
    #[inline]
    fn lookup_patterns(param: &Parameters, vidx: [u16x16; N]) -> i32 {
        let mut sum = 0i16;
        for (i, idx_vec) in vidx.iter().enumerate() {
            for (j, idx) in idx_vec.as_array().iter().enumerate() {
                unsafe {
                    let offset = *idx as u32
                        + *param
                            .offsets
                            .get_unchecked(i * INDICES_VECTORIZER_VECTOR_ELEMENTS + j);
                    sum = sum.wrapping_add(*param.pattern_weights.get_unchecked(offset as usize));
                }
            }
        }
        sum as i32
    }

    #[inline]
    fn eval_impl(&self, board: Board, mobility: u64) -> i16 {
        let vidx = self.vectorizer.feature_indices(board);
        smooth_val(self.eval_from_indices(board, mobility, vidx))
    }

    // vidx: board の feature_indices
    #[inline]
    fn eval_from_indices(&self, board: Board, mobility: u64, vidx: [u16x16; N]) -> i32 {
        let rem: usize = popcnt(board.empty()) as usize;
        let stones = (BOARD_SIZE - rem)
            .max(*self.stones_range.start() as usize)
            .min(*self.stones_range.end() as usize);
        let param_index = stones - *self.stones_range.start() as usize;
        let param = unsafe { self.params.get_unchecked(param_index) };

        // non-pattern scores
        let mut score = param.constant_score;
        // Since parity_score s absorbed into constant_score, parity_score can be assumed to be 0
        // here.
        // score += param.parity_score;
        score += param.p_mobility_score * popcnt(mobility) as i16;
        score += param.o_mobility_score * popcnt(board.pass_unchecked().mobility_bits()) as i16;
        let mut score = score as i32;

        // pattern-based scores
        score += Self::lookup_patterns(param, vidx);
        score
    }

    // 子局面のパターンのインデックスを、親局面からの差分で求める（IndicesVectorizer::child_indices）
    #[inline]
    fn eval_children(&self, board: Board, children: &[(Board, u64)], scores: &mut [i16]) {
        let base = self.vectorizer.feature_indices(board.pass_unchecked());
        for (score, &(child, mobility)) in scores.iter_mut().zip(children.iter()) {
            debug_assert_eq!(mobility, child.mobility_bits());
            let vidx = self.vectorizer.child_indices(&base, board, child);
            *score = smooth_val(self.eval_from_indices(child, mobility, vidx));
        }
    }
}

// パターンの対称形の数で、u16x16 の本数を選ぶ
enum PatternEvaluatorKind {
    One(PatternEvaluator<1>),
    Two(PatternEvaluator<2>),
    Three(PatternEvaluator<3>),
}

/// パターンの線形和による評価関数。
/// パターンの対称形が 16 個以下なら u16x16 1本、32 個以下なら 2本、48 個以下なら 3本で評価する
pub struct PatternLinearEvaluator {
    kind: PatternEvaluatorKind,
}

// パターンの数ごとの実装に振り分ける。分岐は毎回同じ向きなので予測が当たる
macro_rules! dispatch {
    ($self:expr, $e:ident => $body:expr) => {
        match &$self.kind {
            PatternEvaluatorKind::One($e) => $body,
            PatternEvaluatorKind::Two($e) => $body,
            PatternEvaluatorKind::Three($e) => $body,
        }
    };
}

impl PatternLinearEvaluator {
    pub fn load(path: &Path) -> Option<Self> {
        let folded = FoldedEvaluator::load(path)?;
        Some(Self::from_folded(&folded))
    }

    fn from_folded(folded: &FoldedEvaluator) -> Self {
        let params: Vec<_> = folded
            .weights
            .iter()
            .enumerate()
            .map(|(i, table)| {
                let mut param = Parameters::new(table).unwrap();
                param.fold_parity(i as i8 + folded.config.stones_range.start());
                param
            })
            .collect();
        let stones_range = folded.config.stones_range.clone();
        let vector_count = params.first().unwrap().offsets.len() / INDICES_VECTORIZER_VECTOR_ELEMENTS;
        let kind = match vector_count {
            1 => PatternEvaluatorKind::One(PatternEvaluator::new(stones_range, params)),
            2 => PatternEvaluatorKind::Two(PatternEvaluator::new(stones_range, params)),
            3 => PatternEvaluatorKind::Three(PatternEvaluator::new(stones_range, params)),
            _ => panic!(
                "too many pattern instances: {}",
                vector_count * INDICES_VECTORIZER_VECTOR_ELEMENTS
            ),
        };
        Self { kind }
    }

    fn score_scale() -> i16 {
        SCALE
    }

    fn score_min() -> i16 {
        EVAL_SCORE_MIN
    }

    fn score_max() -> i16 {
        EVAL_SCORE_MAX
    }
}

impl Evaluator for PatternLinearEvaluator {
    fn eval(&self, board: Board) -> i16 {
        dispatch!(self, e => e.eval_impl(board, board.mobility_bits()))
    }

    fn eval_with_mobility(&self, board: Board, mobility: u64) -> i16 {
        debug_assert_eq!(mobility, board.mobility_bits());
        dispatch!(self, e => e.eval_impl(board, mobility))
    }

    fn eval_children(&self, board: Board, children: &[(Board, u64)], scores: &mut [i16]) {
        dispatch!(self, e => e.eval_children(board, children, scores))
    }

    fn score_scale(&self) -> i16 {
        Self::score_scale()
    }

    fn score_min(&self) -> i16 {
        Self::score_min()
    }

    fn score_max(&self) -> i16 {
        Self::score_max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smooth() {
        for raw in -60000..=60000 {
            let smoothed = smooth_val(raw);
            assert!(smoothed > PatternLinearEvaluator::score_min());
            assert!(smoothed < PatternLinearEvaluator::score_max());
        }
    }
}
