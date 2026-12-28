#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::pattern_eval::{
    smooth_val, IndicesVectorizer, EVAL_SCORE_MAX, EVAL_SCORE_MIN, INDICES_VECTORIZER_PACK_SIZE, SCALE,
};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::simd::prelude::*;

// PatternMLP 評価関数（学習と書き出しは tools/pattern_mlp）。
//
// パターンの対称形ごとに埋め込み表の行（i8 × 32 × R）を引いて足し合わせ（アキュムレータ）、
// 先頭 front 個を [0, QA] に切って（SCReLU ならさらに2乗して）、石数で選んだ小さな全結合層（3層）に入れる。
// アキュムレータは対称形のグループごとに分けられる（盤面の対称変換ごとに1本ずつ、など）。
// その場合は、切ったあとの値をグループについて足したものを全結合層に入れる。
// 行の front 番目からの buckets 個は、全結合層を通さずに出力へ足す線形の項で、
// 石数のバケットの分だけを使う（従来のパターン評価と同じ形。Stockfish の PSQT に相当）。
// アキュムレータと同じ足し算で求まるので、余分な手間がかからない。
//
// チェスの NNUE と違って、アキュムレータは差分更新せず毎回足し直す。1手で変わるパターンが
// 多く、手番が替わるとすべてのインデックスが変わる（手番側から見た盤面を入力にしている）ので、
// 差分のほうが行の読み書きが多くなる。インデックスだけ親局面からの差分で求める。
//
// 計算はすべて整数で、SIMD の有無や幅によらず同じ値になる。

/// アキュムレータと全結合層の出力の 1.0 に当たる値
const QA: i32 = 256;
/// 埋め込み表の行は i8 で、アキュムレータの分は QA の 1/4 の刻み（1.0 が 64）。足したあとこれだけ左シフトする
const ROW_SHIFT: i16 = 2;
/// 行の線形の項は 1/16 石単位。評価値（1/256 石単位）にするときの倍率
const PSQT_SCALE: i32 = 16;
/// 石数・着手可能数を全結合層に入れるときの倍率
const STONES_OFFSET: i32 = 36;
const STONES_SCALE: i32 = 8;
const MOBILITY_SCALE: i32 = 16;
/// 全結合層に足す入力の数の上限（石数、両者の着手可能数、石数の偶奇）
const MAX_EXTRAS: usize = 4;
/// 全結合層の幅の上限（i32x16 の本数）
const MAX_HIDDEN_VECS: usize = 2;
/// 対称形のインデックスを入れる u16x16 の本数の上限
const MAX_INDEX_VECS: usize = 6;

#[derive(Deserialize)]
struct PatternMlpInstance {
    cells: Vec<usize>,
    offset: usize,
}

fn default_stages() -> usize {
    1
}

fn default_extras() -> usize {
    3
}

#[derive(Deserialize)]
struct PatternMlpConfig {
    format: u32,
    front: usize,
    hidden: [usize; 2],
    buckets: usize,
    row_width: usize,
    // 全結合層3つの出力を戻すシフト量（重みは 2 のこの乗数だけ倍にしてある）
    weight_shifts: [i32; 3],
    // "crelu": [0, QA] に切る。"screlu": 切った値を2乗する
    activation: String,
    // 表1枚の行数
    rows: usize,
    // 表を石数で分けた枚数（12〜60 石を等分。行は 1枚目の全部、2枚目の全部…の順）
    #[serde(default = "default_stages")]
    stages: usize,
    // 全結合層に足す入力の数。3: 石数と両者の着手可能数。4: それに石数の偶奇（奇数なら 1.0）
    #[serde(default = "default_extras")]
    extras: usize,
    // 手番側だけ打てない局面は、パスしたあとの局面を評価して符号を反転する
    #[serde(default)]
    pass_flip: bool,
    // アキュムレータごとの対称形の数（instances はこの順に並んでいる）
    groups: Vec<usize>,
    instances: Vec<PatternMlpInstance>,
}

// 石数のバケットごとの全結合層。
// 重みは入力2つ分ずつの組で持つ: 組 i の i16x32 の (2o, 2o+1) 番目が、出力 o の
// 入力 2i・2i+1 への重み。入力の組を全レーンに置いて掛けて隣どうし足す（vpmaddwd）と、
// 出力 16 個分の和が i32x16 で求まる。出力が 16 個を超える分は次の i16x32 に置く
struct Layers {
    w1: Vec<i16x32>,
    // 石数・着手可能数への重み（出力の幅の分の i32x16 が3組）
    // 無い入力の分は 0
    w1_extra: [[i32x16; MAX_HIDDEN_VECS]; MAX_EXTRAS],
    b1: [i32x16; MAX_HIDDEN_VECS],
    w2: Vec<i16x32>,
    b2: [i32x16; MAX_HIDDEN_VECS],
    w3: [i32x16; MAX_HIDDEN_VECS],
    b3: i32,
}

struct Reader<R: Read>(R);

impl<R: Read> Reader<R> {
    fn i16s(&mut self, count: usize) -> Option<Vec<i16>> {
        let mut buf = vec![0u8; count * 2];
        self.0.read_exact(&mut buf).ok()?;
        Some(
            buf.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect(),
        )
    }

    fn i32s(&mut self, count: usize) -> Option<Vec<i32>> {
        let mut buf = vec![0u8; count * 4];
        self.0.read_exact(&mut buf).ok()?;
        Some(
            buf.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }
}

fn pad_vecs(values: &[i32]) -> [i32x16; MAX_HIDDEN_VECS] {
    let mut padded = [0i32; 16 * MAX_HIDDEN_VECS];
    padded[..values.len()].copy_from_slice(values);
    std::array::from_fn(|i| i32x16::from_slice(&padded[16 * i..]))
}

// 行ごとに並んだ重み（outputs × inputs）のうち先頭 used 個の入力の分を、入力2つずつの組
// （i16x32 が vecs 本）に並べ替える。組の数は pairs（足りない分の重みは 0）
fn to_pairs(weights: &[i16], outputs: usize, inputs: usize, used: usize, pairs: usize, vecs: usize) -> Vec<i16x32> {
    let mut result = Vec::with_capacity(pairs * vecs);
    for pair in 0..pairs {
        let mut lanes = [0i16; 32 * MAX_HIDDEN_VECS];
        for o in 0..outputs {
            for k in 0..2 {
                let i = 2 * pair + k;
                if i < used {
                    lanes[2 * o + k] = weights[o * inputs + i];
                }
            }
        }
        for v in 0..vecs {
            result.push(i16x32::from_slice(&lanes[32 * v..]));
        }
    }
    result
}

// 重みの i16x32 に、入力の組（下位 16 ビットが偶数番目、上位が奇数番目の入力）を掛けて、
// 隣どうしを足す
#[cfg(target_feature = "avx512bw")]
#[inline(always)]
fn madd_pair(weights: i16x32, pair: i32) -> i32x16 {
    use core::arch::x86_64::*;
    unsafe { _mm512_madd_epi16(weights.into(), _mm512_set1_epi32(pair)).into() }
}

#[cfg(all(target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline(always)]
fn madd_pair(weights: i16x32, pair: i32) -> i32x16 {
    use core::arch::x86_64::*;
    unsafe {
        let w: [__m256i; 2] = std::mem::transmute(weights);
        let x = _mm256_set1_epi32(pair);
        std::mem::transmute([_mm256_madd_epi16(w[0], x), _mm256_madd_epi16(w[1], x)])
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn madd_pair(weights: i16x32, pair: i32) -> i32x16 {
    let even = pair as i16 as i32;
    let odd = pair >> 16;
    let w = weights.as_array();
    i32x16::from_array(std::array::from_fn(|o| {
        w[2 * o] as i32 * even + w[2 * o + 1] as i32 * odd
    }))
}

// [0, QA] に切った値 c の (c × c) >> 8（SCReLU。結果も [0, QA]）。
// c << 7 と c << 1 の積の上位 16 ビットとして求める（c << 7 は 32768 以下で u16 に収まる）
#[cfg(target_feature = "avx512bw")]
#[inline(always)]
fn square_clipped(c: i16x32) -> i16x32 {
    use core::arch::x86_64::*;
    unsafe {
        let c: __m512i = c.into();
        _mm512_mulhi_epu16(_mm512_slli_epi16(c, 7), _mm512_slli_epi16(c, 1)).into()
    }
}

#[cfg(all(target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline(always)]
fn square_clipped(c: i16x32) -> i16x32 {
    use core::arch::x86_64::*;
    unsafe {
        let c: [__m256i; 2] = std::mem::transmute(c);
        std::mem::transmute(c.map(|c| _mm256_mulhi_epu16(_mm256_slli_epi16(c, 7), _mm256_slli_epi16(c, 1))))
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn square_clipped(c: i16x32) -> i16x32 {
    let c = c.cast::<i32>();
    ((c * c) >> 8).cast::<i16>()
}

// 全結合層1つ分。`sum` に入力の組と重みの積を足して、[0, QA] に切る。
// V: 出力の幅の i32x16 の本数。和はレジスタに置いたまま、2本の列に分けて足す
#[inline(always)]
fn dense<const V: usize>(weights: &[i16x32], mut sum: [i32x16; V], pairs: &[i32], shift: i32) -> [i32x16; V] {
    let mut odd = [i32x16::splat(0); V];
    let (weight_chunks, _) = weights.as_chunks::<V>();
    let mut i = 0;
    while i + 1 < pairs.len() {
        for v in 0..V {
            sum[v] += madd_pair(weight_chunks[i][v], pairs[i]);
            odd[v] += madd_pair(weight_chunks[i + 1][v], pairs[i + 1]);
        }
        i += 2;
    }
    if i < pairs.len() {
        for v in 0..V {
            sum[v] += madd_pair(weight_chunks[i][v], pairs[i]);
        }
    }
    let round = i32x16::splat(1 << (shift - 1));
    std::array::from_fn(|v| {
        ((sum[v] + odd[v] + round) >> i32x16::splat(shift)).simd_clamp(i32x16::splat(0), i32x16::splat(QA))
    })
}

// 埋め込み表。2MB 境界に揃えて確保し、透過的ヒュージページを使うようカーネルに頼む（Linux のみ）。
// 表は数 MB あって1回の評価で数十行を引くので、4KB ページだと1次の TLB に収まらない。
// THP が madvise モード（Ubuntu の既定）のシステムでは、頼まないとヒュージページにならない
struct RowTable {
    ptr: *mut i8x32,
    len: usize,
    layout: std::alloc::Layout,
}

unsafe impl Send for RowTable {}
unsafe impl Sync for RowTable {}

impl RowTable {
    const HUGE_PAGE: usize = 2 << 20;

    fn new(rows: &[i8x32], huge_pages: bool) -> Self {
        let size = std::mem::size_of_val(rows)
            .max(1)
            .next_multiple_of(Self::HUGE_PAGE);
        let layout = std::alloc::Layout::from_size_align(size, Self::HUGE_PAGE).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut i8x32;
        assert!(!ptr.is_null());
        // ページに触る前に頼む。失敗しても通常のページのまま動くので、戻り値は見ない
        #[cfg(target_os = "linux")]
        if huge_pages {
            unsafe {
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_HUGEPAGE);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = huge_pages;
        unsafe {
            std::ptr::write_bytes(ptr as *mut u8, 0, size);
            std::ptr::copy_nonoverlapping(rows.as_ptr(), ptr, rows.len());
        }
        Self {
            ptr,
            len: rows.len(),
            layout,
        }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const i8x32 {
        self.ptr
    }
}

impl Drop for RowTable {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr as *mut u8, self.layout) }
    }
}

// N: パターンの対称形のインデックスを入れる u16x16 の本数、R: 表の行の i8x32 の本数
struct PatternMlpImpl<const N: usize, const R: usize> {
    vectorizer: IndicesVectorizer<INDICES_VECTORIZER_PACK_SIZE, N>,
    // 対称形ごとの、表の先頭の行。詰め物の対称形は、中身が 0 の行（表の最後）を指す
    offsets: Vec<u32>,
    // アキュムレータごとの対称形の範囲
    groups: Vec<(usize, usize)>,
    // 全グループの対称形の数が同じならその数、違えば 0
    group_len: usize,
    rows: RowTable,
    // 表の枚数と、1枚の行数（詰め物の行を含む）
    stages: usize,
    stage_rows: u32,
    pass_flip: bool,
    bias: [i16x32; R],
    front: usize,
    buckets: usize,
    hidden_vecs: [usize; 2],
    weight_shifts: [i32; 3],
    screlu: bool,
    layers: Vec<Layers>,
}

impl<const N: usize, const R: usize> PatternMlpImpl<N, R> {
    fn load(config: &PatternMlpConfig, path: &Path) -> Option<Self> {
        assert_eq!(config.row_width, 32 * R);
        assert!(config.instances.len() <= 16 * N);
        assert!(config.front + config.buckets <= config.row_width);
        let hidden = config.hidden;
        let hidden_vecs = hidden.map(|h| h.div_ceil(16));
        assert!(hidden_vecs.iter().all(|&v| v <= MAX_HIDDEN_VECS));
        let mut reader = Reader(BufReader::new(File::open(path.join("weights.bin")).ok()?));
        assert!(config.stages >= 1);
        let mut raw_rows = vec![0u8; config.stages * config.rows * config.row_width];
        reader.0.read_exact(&mut raw_rows).ok()?;
        let mut rows: Vec<i8x32> = Vec::with_capacity(config.stages * (config.rows + 1) * R);
        for stage in raw_rows.chunks_exact(config.rows * config.row_width) {
            rows.extend(
                stage
                    .chunks_exact(32)
                    .map(|c| u8x32::from_slice(c).cast::<i8>()),
            );
            // 詰め物の対称形が指す行（表ごとに、最後に置く）
            rows.extend(std::iter::repeat_n(i8x32::splat(0), R));
        }
        let mut bias_values = reader.i16s(config.front)?;
        bias_values.resize(32 * R, 0);
        let bias = std::array::from_fn(|i| i16x32::from_slice(&bias_values[32 * i..]));
        assert!((3..=MAX_EXTRAS).contains(&config.extras));
        let inputs = config.front + config.extras;
        let mut layers = Vec::new();
        for _ in 0..config.buckets {
            let raw_w1 = reader.i16s(hidden[0] * inputs)?;
            let w1 = to_pairs(
                &raw_w1,
                hidden[0],
                inputs,
                config.front,
                config.front.div_ceil(2),
                hidden_vecs[0],
            );
            let w1_extra = std::array::from_fn(|k| {
                let column: Vec<i32> = (0..hidden[0])
                    .map(|o| {
                        if k < config.extras {
                            raw_w1[o * inputs + config.front + k] as i32
                        } else {
                            0
                        }
                    })
                    .collect();
                pad_vecs(&column)
            });
            let b1 = pad_vecs(&reader.i32s(hidden[0])?);
            let w2 = to_pairs(
                &reader.i16s(hidden[1] * hidden[0])?,
                hidden[1],
                hidden[0],
                hidden[0],
                8 * hidden_vecs[0],
                hidden_vecs[1],
            );
            let b2 = pad_vecs(&reader.i32s(hidden[1])?);
            let w3: Vec<i32> = reader
                .i16s(hidden[1])?
                .into_iter()
                .map(|w| w as i32)
                .collect();
            let b3 = reader.i32s(1)?[0];
            layers.push(Layers {
                w1,
                w1_extra,
                b1,
                w2,
                b2,
                w3: pad_vecs(&w3),
                b3,
            });
        }
        let cell_orders: Vec<Vec<u64>> = config
            .instances
            .iter()
            .map(|instance| instance.cells.iter().map(|&c| 1u64 << c).collect())
            .collect();
        let mut offsets: Vec<u32> = config
            .instances
            .iter()
            .map(|instance| instance.offset as u32)
            .collect();
        offsets.resize(16 * N, config.rows as u32);
        assert_eq!(config.groups.iter().sum::<usize>(), config.instances.len());
        let mut groups = Vec::new();
        let mut start = 0;
        for &count in config.groups.iter() {
            groups.push((start, start + count));
            start += count;
        }
        let group_len = if config.groups.iter().all(|&g| g == config.groups[0]) {
            config.groups[0]
        } else {
            0
        };
        // 比較用: ISSEN_PATTERN_MLP_NO_THP を設定すると、ヒュージページを頼まない
        let huge_pages = std::env::var_os("ISSEN_PATTERN_MLP_NO_THP").is_none();
        let rows = RowTable::new(&rows, huge_pages);
        debug_assert!(rows.len > 0);
        Some(Self {
            groups,
            group_len,
            vectorizer: IndicesVectorizer::new(&cell_orders),
            offsets,
            rows,
            bias,
            front: config.front,
            buckets: config.buckets,
            stages: config.stages,
            stage_rows: config.rows as u32 + 1,
            pass_flip: config.pass_flip,
            hidden_vecs,
            weight_shifts: config.weight_shifts,
            screlu: match config.activation.as_str() {
                "crelu" => false,
                "screlu" => true,
                other => panic!("unknown activation: {other}"),
            },
            layers,
        })
    }

    // グループ1つ分の、対称形 range の行の和。rows は行の位置
    #[inline(always)]
    fn add_rows(&self, rows: &[u32; 16 * MAX_INDEX_VECS], range: std::ops::Range<usize>) -> [i16x32; R] {
        let mut sum = [i16x32::splat(0); R];
        for i in range {
            // rows[i] は表の先頭からのバイト数
            let row = unsafe { self.rows.as_ptr().byte_add(*rows.get_unchecked(i) as usize) };
            for (r, a) in sum.iter_mut().enumerate() {
                *a += unsafe { *row.add(r) }.cast::<i16>();
            }
        }
        sum
    }

    // グループ1つ分の行の和 sum を、活性化を通して clipped に、そのまま raw に足す
    #[inline(always)]
    fn add_group(&self, sum: &[i16x32; R], clipped: &mut [i16x32; R], raw: &mut [i16x32; R]) {
        let zero = i16x32::splat(0);
        let one = i16x32::splat(QA as i16);
        for r in 0..R {
            let acc = (sum[r] << i16x32::splat(ROW_SHIFT)) + self.bias[r];
            let c = acc.simd_clamp(zero, one);
            clipped[r] += if self.screlu { square_clipped(c) } else { c };
            raw[r] += sum[r];
        }
    }

    // 全グループのアキュムレータを求めて、活性化を通したものの和と、行の和（線形の項のレーンを読む）を返す。
    // P: グループあたりの対称形の数（全グループで同じ場合）
    #[inline(always)]
    fn accumulate<const P: usize>(&self, indices: &[u32; 16 * MAX_INDEX_VECS]) -> ([i16x32; R], [i16x32; R]) {
        let mut clipped = [i16x32::splat(0); R];
        let mut raw = [i16x32::splat(0); R];
        for g in 0..self.groups.len() {
            let sum = self.add_rows(indices, g * P..(g + 1) * P);
            self.add_group(&sum, &mut clipped, &mut raw);
        }
        (clipped, raw)
    }

    #[inline(never)]
    fn accumulate_any(&self, indices: &[u32; 16 * MAX_INDEX_VECS]) -> ([i16x32; R], [i16x32; R]) {
        let mut clipped = [i16x32::splat(0); R];
        let mut raw = [i16x32::splat(0); R];
        for &(start, end) in self.groups.iter() {
            let sum = self.add_rows(indices, start..end);
            self.add_group(&sum, &mut clipped, &mut raw);
        }
        (clipped, raw)
    }

    // vidx: board の feature_indices。smooth_val を通す前の値（1/256 石単位）を返す
    #[inline]
    fn eval_from_indices(&self, board: Board, mobility: u64, vidx: [u16x16; N]) -> i32 {
        let stones = popcnt(board.player | board.opponent) as i32;
        // 石数で選んだ表の先頭の行
        let stage = (((stones - 12).max(0) as usize) * self.stages / 49).min(self.stages - 1);
        let stage_start = u32x16::splat(stage as u32 * self.stage_rows);
        // 行の位置（表の先頭からのバイト数）をまとめて求めておく
        let mut indices = [0u32; 16 * MAX_INDEX_VECS];
        for ((idx, offsets), rows) in vidx
            .iter()
            .zip(self.offsets.as_chunks::<16>().0.iter())
            .zip(indices.as_chunks_mut::<16>().0.iter_mut())
        {
            *rows = ((idx.cast::<u32>() + u32x16::from_array(*offsets) + stage_start) * u32x16::splat(32 * R as u32))
                .to_array();
        }
        // グループの大きさが決まっているものは、その大きさで展開したループを使う
        let (clipped, raw) = match self.group_len {
            10 => self.accumulate::<10>(&indices),
            11 => self.accumulate::<11>(&indices),
            46 => self.accumulate::<46>(&indices),
            _ => self.accumulate_any(&indices),
        };
        let bucket = (((stones - 12).max(0) as usize) * self.buckets / 49).min(self.buckets - 1);
        let layers = unsafe { self.layers.get_unchecked(bucket) };
        // 石数・着手可能数の分は、アキュムレータを待たずに先に足しておく
        let extra = [
            (stones - STONES_OFFSET) * STONES_SCALE,
            popcnt(mobility) as i32 * MOBILITY_SCALE,
            popcnt(board.pass_unchecked().mobility_bits()) as i32 * MOBILITY_SCALE,
            (stones & 1) * QA,
        ];
        let mut sum1 = layers.b1;
        for (w, &x) in layers.w1_extra.iter().zip(extra.iter()) {
            for (s, &w) in sum1.iter_mut().zip(w.iter()) {
                *s += w * i32x16::splat(x);
            }
        }
        // アキュムレータの隣り合う2レーンを i32 1つとして読む（線形の項のレーンの重みは 0）
        let pairs1: [[i32; 16]; R] = clipped.map(|a| unsafe { std::mem::transmute::<i16x32, [i32; 16]>(a) });
        let pairs1 = &pairs1.as_flattened()[..self.front.div_ceil(2)];
        let shifts = self.weight_shifts;
        let out = if self.hidden_vecs == [1, 1] {
            let h1 = dense::<1>(&layers.w1, [sum1[0]], pairs1, shifts[0]);
            let pairs2: [i32; 8] = unsafe { std::mem::transmute(h1[0].cast::<i16>()) };
            let h2 = dense::<1>(&layers.w2, [layers.b2[0]], &pairs2, shifts[1]);
            (h2[0] * layers.w3[0]).reduce_sum()
        } else {
            let h1 = dense::<MAX_HIDDEN_VECS>(&layers.w1, sum1, pairs1, shifts[0]);
            let pairs2: [[i32; 8]; MAX_HIDDEN_VECS] =
                h1.map(|h| unsafe { std::mem::transmute::<i16x16, [i32; 8]>(h.cast::<i16>()) });
            let pairs2 = &pairs2.as_flattened()[..8 * self.hidden_vecs[0]];
            let h2 = if self.hidden_vecs[1] == 1 {
                [
                    dense::<1>(&layers.w2, [layers.b2[0]], pairs2, shifts[1])[0],
                    i32x16::splat(0),
                ]
            } else {
                dense::<MAX_HIDDEN_VECS>(&layers.w2, layers.b2, pairs2, shifts[1])
            };
            (h2[0] * layers.w3[0]).reduce_sum() + (h2[1] * layers.w3[1]).reduce_sum()
        } + layers.b3
            + (1 << (shifts[2] - 1));
        let psqt_lane = self.front + bucket;
        let psqt = raw[psqt_lane / 32].as_array()[psqt_lane % 32] as i32;
        (out >> shifts[2]) + PSQT_SCALE * psqt
    }

    #[inline]
    fn eval_impl(&self, board: Board, mobility: u64) -> i16 {
        if self.pass_flip && mobility == 0 {
            if let Some(score) = self.eval_passed(board) {
                return score;
            }
        }
        let vidx = self.vectorizer.feature_indices(board);
        smooth_val(self.eval_from_indices(board, mobility, vidx))
    }

    // 手番側が打てない局面 board の、パスしたあとの局面から見た評価値の符号を反転したもの。
    // 相手も打てなければ None
    #[cold]
    fn eval_passed(&self, board: Board) -> Option<i16> {
        let passed = board.pass_unchecked();
        let mobility = passed.mobility_bits();
        if mobility == 0 {
            return None;
        }
        let vidx = self.vectorizer.feature_indices(passed);
        Some(-smooth_val(self.eval_from_indices(passed, mobility, vidx)))
    }

    #[inline]
    fn eval_children(&self, board: Board, children: &[(Board, u64)], scores: &mut [i16]) {
        let base = self.vectorizer.feature_indices(board.pass_unchecked());
        for (score, &(child, mobility)) in scores.iter_mut().zip(children.iter()) {
            debug_assert_eq!(mobility, child.mobility_bits());
            if self.pass_flip && mobility == 0 {
                if let Some(passed) = self.eval_passed(child) {
                    *score = passed;
                    continue;
                }
            }
            let vidx = self.vectorizer.child_indices(&base, board, child);
            *score = smooth_val(self.eval_from_indices(child, mobility, vidx));
        }
    }
}

// 対称形の数と行の幅で実装を選ぶ
enum PatternMlpKind {
    N3R1(PatternMlpImpl<3, 1>),
    N3R2(PatternMlpImpl<3, 2>),
    N4R1(PatternMlpImpl<4, 1>),
    N4R2(PatternMlpImpl<4, 2>),
    N5R1(PatternMlpImpl<5, 1>),
    N5R2(PatternMlpImpl<5, 2>),
    N5R4(PatternMlpImpl<5, 4>),
    N6R1(PatternMlpImpl<6, 1>),
    N6R2(PatternMlpImpl<6, 2>),
}

macro_rules! dispatch {
    ($self:expr, $e:ident => $body:expr) => {
        match &$self.kind {
            PatternMlpKind::N3R1($e) => $body,
            PatternMlpKind::N3R2($e) => $body,
            PatternMlpKind::N4R1($e) => $body,
            PatternMlpKind::N4R2($e) => $body,
            PatternMlpKind::N5R1($e) => $body,
            PatternMlpKind::N5R2($e) => $body,
            PatternMlpKind::N5R4($e) => $body,
            PatternMlpKind::N6R1($e) => $body,
            PatternMlpKind::N6R2($e) => $body,
        }
    };
}

/// PatternMLP 評価関数。`tools/pattern_mlp/export.py` が書き出したディレクトリから読む
pub struct PatternMlpEvaluator {
    kind: PatternMlpKind,
}

impl PatternMlpEvaluator {
    pub fn load(path: &Path) -> Option<Self> {
        let file = File::open(path.join("pattern_mlp.json")).ok()?;
        let config: PatternMlpConfig = serde_json::from_reader(BufReader::new(file)).ok()?;
        assert_eq!(config.format, 2);
        let kind = match (config.instances.len().div_ceil(16), config.row_width / 32) {
            (0..=3, 1) => PatternMlpKind::N3R1(PatternMlpImpl::load(&config, path)?),
            (0..=3, 2) => PatternMlpKind::N3R2(PatternMlpImpl::load(&config, path)?),
            (4, 1) => PatternMlpKind::N4R1(PatternMlpImpl::load(&config, path)?),
            (4, 2) => PatternMlpKind::N4R2(PatternMlpImpl::load(&config, path)?),
            (5, 1) => PatternMlpKind::N5R1(PatternMlpImpl::load(&config, path)?),
            (5, 2) => PatternMlpKind::N5R2(PatternMlpImpl::load(&config, path)?),
            (5, 4) => PatternMlpKind::N5R4(PatternMlpImpl::load(&config, path)?),
            (6, 1) => PatternMlpKind::N6R1(PatternMlpImpl::load(&config, path)?),
            (6, 2) => PatternMlpKind::N6R2(PatternMlpImpl::load(&config, path)?),
            (n, r) => panic!("unsupported PatternMLP shape: {n} index vectors, {r} row vectors"),
        };
        Some(Self { kind })
    }
}

impl Evaluator for PatternMlpEvaluator {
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
        SCALE
    }

    fn score_min(&self) -> i16 {
        EVAL_SCORE_MIN
    }

    fn score_max(&self) -> i16 {
        EVAL_SCORE_MAX
    }
}
