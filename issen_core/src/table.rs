#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::hand::*;
use crossbeam_utils::CachePadded;
use parking_lot::Mutex;
use std::sync::atomic::{fence, AtomicU64, Ordering};

pub trait CacheElement: Clone + Default {
    fn has_key(&self, board: Board) -> bool;
    fn get_key(&self) -> Board;
    fn generation(&self) -> u32;
    /// 同じ局面のエントリ `that` の内容を取り込む
    fn merge(&mut self, that: &Self);
}

#[derive(Clone)]
pub struct EvalCache {
    pub board: Board,
    pub lower: i16,
    pub upper: i16,
    pub generation: u32,
    pub depth: i32,
    pub best: PackedHand,
}

impl Default for EvalCache {
    fn default() -> Self {
        Self {
            board: Board {
                player: 0,
                opponent: 0,
            },
            lower: 0,
            upper: 0,
            generation: 0,
            depth: 0,
            best: PackedHand::none(),
        }
    }
}

impl CacheElement for EvalCache {
    fn has_key(&self, board: Board) -> bool {
        self.board == board
    }

    fn get_key(&self) -> Board {
        self.board
    }

    fn generation(&self) -> u32 {
        self.generation
    }

    fn merge(&mut self, that: &Self) {
        if that.depth >= self.depth {
            if that.depth == self.depth {
                let lower = self.lower.max(that.lower);
                let upper = self.upper.min(that.upper);
                *self = that.clone();
                self.lower = lower;
                self.upper = upper;
            } else {
                *self = that.clone();
            }
        }
    }
}

#[derive(Clone)]
pub struct ResCache {
    pub board: Board,
    pub lower: i8,
    pub upper: i8,
    pub generation: u32,
    pub best: PackedHand,
}

impl Default for ResCache {
    fn default() -> Self {
        Self {
            board: Board {
                player: 0,
                opponent: 0,
            },
            lower: 0,
            upper: 0,
            generation: 0,
            best: PackedHand::none(),
        }
    }
}

impl CacheElement for ResCache {
    fn has_key(&self, board: Board) -> bool {
        self.board == board
    }

    fn get_key(&self) -> Board {
        self.board
    }

    fn generation(&self) -> u32 {
        self.generation
    }

    fn merge(&mut self, that: &Self) {
        let lower = self.lower.max(that.lower);
        let upper = self.upper.min(that.upper);
        // 最善手は、下界を決めた側のものを残す（下界が同じなら、手を持っているほう。どちらも持っていれば元のまま）。
        // あとから書いた側を無条件に採ると、低い下界しか示していない手で、正しい最善手を上書きしてしまう
        let keep_best = !self.best.unpack().is_none()
            && (self.lower > that.lower || self.lower == that.lower || that.best.unpack().is_none());
        let best = if keep_best { self.best } else { that.best };
        *self = that.clone();
        self.lower = lower;
        self.upper = upper;
        self.best = best;
    }
}

/// 1つのクラスタに入れるエントリ数。クラスタは 128 バイトに揃える。
pub const RES_CACHE_SLOTS: usize = 5; // 24 バイト × 5
pub const EVAL_CACHE_SLOTS: usize = 4; // 32 バイト × 4

/// 同じインデックスに対応する N 個のエントリ（N-way セットアソシアティブ）
#[derive(Clone)]
#[repr(C, align(128))]
struct Cluster<T: CacheElement, const N: usize> {
    slots: [T; N],
}

impl<T: CacheElement, const N: usize> Default for Cluster<T, N> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| T::default()),
        }
    }
}

const EMPTY_KEY: Board = Board {
    player: 0,
    opponent: 0,
};

/// 置き換えるときの優先度。小さいほど先に追い出す（空きスロット → 古い世代 → 空きマスが少ない局面）。
fn eviction_key<T: CacheElement>(elem: &T) -> (bool, u32, i8) {
    let board = elem.get_key();
    if board == EMPTY_KEY {
        (false, 0, 0)
    } else {
        (true, elem.generation(), popcnt(board.empty()))
    }
}

impl<T: CacheElement, const N: usize> Cluster<T, N> {
    fn get(&self, board: Board) -> Option<T> {
        self.slots.iter().find(|elem| elem.has_key(board)).cloned()
    }

    fn update(&mut self, new_elem: &T) {
        let board = new_elem.get_key();
        if let Some(elem) = self.slots.iter_mut().find(|elem| elem.has_key(board)) {
            elem.merge(new_elem);
            return;
        }
        let victim = self
            .slots
            .iter_mut()
            .min_by_key(|elem| eviction_key(*elem))
            .unwrap();
        let (occupied, generation, empties) = eviction_key(victim);
        // 全スロットが同じ世代の、より空きマスの多い局面で埋まっているときは入れない
        if !occupied || new_elem.generation() > generation || popcnt(board.empty()) >= empties {
            *victim = new_elem.clone();
        }
    }
}

/// 置換表の場所を決める局面のハッシュ（乗算と xor だけで計算する）
#[inline]
pub fn board_hash(board: Board) -> u64 {
    let player = board.player.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let opponent = board.opponent.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    (player ^ opponent.rotate_left(31)).wrapping_mul(0xff51_afd7_ed55_8ccd)
}

#[derive(Clone)]
pub struct CacheArray<T: CacheElement, const N: usize> {
    clusters: Vec<Cluster<T, N>>,
    cycle: u64,
}

impl<T: CacheElement, const N: usize> CacheArray<T, N> {
    /// `size` はエントリ数。N 個ずつクラスタにまとめる。
    pub fn new(size: usize) -> CacheArray<T, N> {
        let clusters = size.div_ceil(N).max(1);
        CacheArray {
            clusters: (0..clusters).map(|_| Cluster::default()).collect(),
            cycle: clusters as u64,
        }
    }

    // hash を [0, cycle) に写す（剰余の代わりに上位ビットを使う）
    #[inline]
    fn index(&self, hash: u64) -> usize {
        ((hash as u128 * self.cycle as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn get(&self, board: Board, hash: u64) -> Option<T> {
        self.clusters[self.index(hash)].get(board)
    }

    #[inline(always)]
    pub fn update(&mut self, new_elem: &T, hash: u64) {
        let index = self.index(hash);
        self.clusters[index].update(new_elem);
    }
}

pub struct CacheTable<T: CacheElement, const N: usize> {
    arrays: Vec<CachePadded<Mutex<CacheArray<T, N>>>>,
    buckets: u64,
}

impl<T: CacheElement, const N: usize> CacheTable<T, N> {
    /// `capacity_per_bucket` はバケットあたりのエントリ数
    pub fn new(buckets: usize, capacity_per_bucket: usize) -> CacheTable<T, N> {
        let mut vec = Vec::new();
        for _ in 0..buckets {
            vec.push(Mutex::new(CacheArray::<T, N>::new(capacity_per_bucket)).into());
        }
        CacheTable::<T, N> {
            arrays: vec,
            buckets: buckets as u64,
        }
    }

    // バケットはハッシュの上位ビットで選び、バケット内の位置には上下を入れ替えたハッシュを使う
    #[inline]
    fn locate(&self, board: Board) -> (usize, u64) {
        let hash = board_hash(board);
        let bucket_id = ((hash as u128 * self.buckets as u128) >> 64) as usize;
        (bucket_id, hash.rotate_left(32))
    }

    pub fn get(&self, board: Board) -> Option<T> {
        let (bucket_id, bucket_hash) = self.locate(board);
        self.arrays[bucket_id].lock().get(board, bucket_hash)
    }

    pub fn update(&self, cache: T) {
        let (bucket_id, bucket_hash) = self.locate(cache.get_key());
        self.arrays[bucket_id].lock().update(&cache, bucket_hash);
    }
}

pub type EvalCacheTable = CacheTable<EvalCache, EVAL_CACHE_SLOTS>;

impl ResCache {
    // 局面以外の値を u64 1つに詰める
    fn pack_data(&self) -> u64 {
        (self.lower as u8 as u64)
            | (self.upper as u8 as u64) << 8
            | (self.best.to_bits() as u64) << 16
            | (self.generation as u64) << 32
    }

    fn unpack(board: Board, data: u64) -> ResCache {
        ResCache {
            board,
            lower: data as u8 as i8,
            upper: (data >> 8) as u8 as i8,
            generation: (data >> 32) as u32,
            best: PackedHand::from_bits((data >> 16) as u8),
        }
    }
}

/// 共有置換表の 1 クラスタ（128 バイト）。エントリは u64 3つ（局面の2つとデータ）で、
/// 余った 8 バイトに版番号を置く（seqlock）。版番号は書き込み中だけ奇数になる
#[repr(C, align(128))]
struct AtomicResCluster {
    words: [AtomicU64; 3 * RES_CACHE_SLOTS],
    sequence: AtomicU64,
}

impl AtomicResCluster {
    #[inline]
    fn load(&self, slot: usize) -> ResCache {
        let player = self.words[3 * slot].load(Ordering::Relaxed);
        let opponent = self.words[3 * slot + 1].load(Ordering::Relaxed);
        let data = self.words[3 * slot + 2].load(Ordering::Relaxed);
        ResCache::unpack(Board { player, opponent }, data)
    }

    #[inline]
    fn store(&self, slot: usize, elem: &ResCache) {
        self.words[3 * slot].store(elem.board.player, Ordering::Relaxed);
        self.words[3 * slot + 1].store(elem.board.opponent, Ordering::Relaxed);
        self.words[3 * slot + 2].store(elem.pack_data(), Ordering::Relaxed);
    }

    /// 全スロットを読む。書き込み中だったり、読んでいる間に書き換えられたりしたら None
    #[inline]
    fn snapshot(&self) -> Option<[ResCache; RES_CACHE_SLOTS]> {
        let before = self.sequence.load(Ordering::Acquire);
        if before & 1 != 0 {
            return None;
        }
        let elems = std::array::from_fn(|slot| self.load(slot));
        fence(Ordering::Acquire);
        if self.sequence.load(Ordering::Relaxed) != before {
            return None;
        }
        Some(elems)
    }

    /// 書き込みの権利を取る。他のスレッドが書き込み中なら待たずに諦めて None
    #[inline]
    fn try_lock(&self) -> Option<u64> {
        let current = self.sequence.load(Ordering::Relaxed);
        if current & 1 != 0 {
            return None;
        }
        self.sequence
            .compare_exchange(current, current + 1, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        fence(Ordering::Release);
        Some(current)
    }

    #[inline]
    fn unlock(&self, locked: u64) {
        self.sequence.store(locked + 2, Ordering::Release);
    }
}

/// 共有の完全読みの置換表。読み出しはロックを取らない（seqlock）。
/// 読み出しは、書き込み中のクラスタや、読んでいる間に書き換えられたクラスタを見つからなかったものとして扱う。
/// 書き込みは、同じクラスタを他のスレッドが書き込み中なら諦める。
/// どちらも置換表の情報が減るだけで、書きかけの内容を読むことはないので、探索の結果は変わらない
pub struct ResCacheTable {
    clusters: Vec<AtomicResCluster>,
}

/// `vec` が確保している領域（容量の分）に、透過的ヒュージページを使うようカーネルに頼む（Linux のみ）。
/// 置換表は数百 MB をランダムに参照するので、4KB ページだと TLB ミスが多い。
/// THP が madvise モード（Ubuntu の既定）のシステムでは、頼まないとヒュージページにならない
fn advise_huge_pages<T>(vec: &Vec<T>) {
    #[cfg(target_os = "linux")]
    {
        const HUGE_PAGE: usize = 2 << 20;
        let start = vec.as_ptr() as usize;
        let end = start + vec.capacity() * std::mem::size_of::<T>();
        // ページ境界に揃っている内側だけを対象にする
        let aligned_start = start.next_multiple_of(4096);
        let aligned_end = end & !4095;
        if aligned_end > aligned_start && aligned_end - aligned_start >= HUGE_PAGE {
            // 失敗しても通常のページのまま動くので、戻り値は見ない
            unsafe {
                libc::madvise(
                    aligned_start as *mut libc::c_void,
                    aligned_end - aligned_start,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = vec;
}

impl ResCacheTable {
    /// エントリ数は `buckets` × `capacity_per_bucket`（バケットは分けない。設定の互換のための引数）
    pub fn new(buckets: usize, capacity_per_bucket: usize) -> ResCacheTable {
        let clusters = (buckets * capacity_per_bucket)
            .div_ceil(RES_CACHE_SLOTS)
            .max(1);
        // 領域に触る前にヒュージページを頼んでおく（初期化の書き込みで、最初からヒュージページが割り当てられる）
        let mut table = Vec::with_capacity(clusters);
        advise_huge_pages(&table);
        table.extend((0..clusters).map(|_| AtomicResCluster {
            words: std::array::from_fn(|_| AtomicU64::new(0)),
            sequence: AtomicU64::new(0),
        }));
        ResCacheTable { clusters: table }
    }

    #[inline]
    fn cluster(&self, board: Board) -> &AtomicResCluster {
        let hash = board_hash(board);
        // hash を [0, clusters) に写す（剰余の代わりに上位ビットを使う）
        let index = ((hash as u128 * self.clusters.len() as u128) >> 64) as usize;
        unsafe { self.clusters.get_unchecked(index) }
    }

    /// board のクラスタをキャッシュに読み込み始める。少しあとで get する局面に使う
    #[inline]
    pub fn prefetch(&self, board: Board) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let ptr = self.cluster(board) as *const AtomicResCluster as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(ptr);
            _mm_prefetch::<_MM_HINT_T0>(ptr.add(64));
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = board;
    }

    pub fn get(&self, board: Board) -> Option<ResCache> {
        self.cluster(board)
            .snapshot()?
            .into_iter()
            .find(|elem| elem.has_key(board))
    }

    pub fn update(&self, new_elem: ResCache) {
        self.update_impl(new_elem, true);
    }

    /// 同じ局面のエントリがあっても、世代が違えば上下界を引き継がずに置き換える
    /// （世代ごとに上下界の意味が違う表で使う。最善手は、新しいエントリに無ければ引き継ぐ）
    pub fn update_generation(&self, new_elem: ResCache) {
        self.update_impl(new_elem, false);
    }

    #[inline]
    fn update_impl(&self, new_elem: ResCache, merge_generations: bool) {
        let board = new_elem.board;
        let cluster = self.cluster(board);
        let Some(locked) = cluster.try_lock() else {
            return;
        };
        let elems: [ResCache; RES_CACHE_SLOTS] = std::array::from_fn(|slot| cluster.load(slot));
        if let Some(slot) = elems.iter().position(|elem| elem.has_key(board)) {
            let mut merged = elems[slot].clone();
            if merge_generations || merged.generation == new_elem.generation {
                merged.merge(&new_elem);
            } else {
                let old_best = merged.best;
                merged = new_elem.clone();
                if merged.best.unpack().is_none() {
                    merged.best = old_best;
                }
            }
            cluster.store(slot, &merged);
        } else {
            // 置き換え方は Cluster::update と同じ
            let (victim, elem) = elems
                .iter()
                .enumerate()
                .min_by_key(|(_, elem)| eviction_key(*elem))
                .unwrap();
            let (occupied, generation, empties) = eviction_key(elem);
            if !occupied || new_elem.generation() > generation || popcnt(board.empty()) >= empties {
                cluster.store(victim, &new_elem);
            }
        }
        cluster.unlock(locked);
    }
}

/// スレッドごとの完全読みの置換表
pub type LocalResCache = CacheArray<ResCache, RES_CACHE_SLOTS>;

pub fn make_record(
    generation: u32,
    board: Board,
    mut res: i8,
    best: Option<Hand>,
    (alpha, beta): (i8, i8),
    range: (i8, i8),
) -> ResCache {
    res = res.clamp(range.0, range.1);
    let updated_range = if res <= alpha {
        (range.0, res)
    } else if res >= beta {
        (res, range.1)
    } else {
        (res, res)
    };
    ResCache {
        board,
        lower: updated_range.0,
        upper: updated_range.1,
        generation,
        best: best.into(),
    }
}

pub fn update_table(
    res_cache: &ResCacheTable,
    cache_generation: u32,
    board: Board,
    res: i8,
    best: Option<Hand>,
    (alpha, beta): (i8, i8),
    range: (i8, i8),
) {
    let record = make_record(cache_generation, board, res, best, (alpha, beta), range);
    res_cache.update(record);
}
