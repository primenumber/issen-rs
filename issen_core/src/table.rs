#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::hand::*;
use crc64::Crc64;
use crossbeam_utils::CachePadded;
use parking_lot::Mutex;
use std::io::Write;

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
        *self = that.clone();
        self.lower = lower;
        self.upper = upper;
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

    pub fn get(&self, board: Board, hash: u64) -> Option<T> {
        let index = (hash % self.cycle) as usize;
        self.clusters[index].get(board)
    }

    pub fn update(&mut self, new_elem: &T, hash: u64) {
        let index = (hash % self.cycle) as usize;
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

    pub fn get(&self, board: Board) -> Option<T> {
        let mut crc64 = Crc64::new();
        crc64.write(&board.player.to_le_bytes()).unwrap();
        crc64.write(&board.opponent.to_le_bytes()).unwrap();
        let hash = crc64.get();
        let bucket_id = (hash % self.buckets) as usize;
        let bucket_hash = hash / self.buckets;
        self.arrays[bucket_id].lock().get(board, bucket_hash)
    }

    pub fn update(&self, cache: T) {
        let mut crc64 = Crc64::new();
        let board = cache.get_key();
        crc64.write(&board.player.to_le_bytes()).unwrap();
        crc64.write(&board.opponent.to_le_bytes()).unwrap();
        let hash = crc64.get();
        let bucket_id = (hash % self.buckets) as usize;
        let bucket_hash = hash / self.buckets;
        self.arrays[bucket_id].lock().update(&cache, bucket_hash);
    }
}

pub type EvalCacheTable = CacheTable<EvalCache, EVAL_CACHE_SLOTS>;
pub type ResCacheTable = CacheTable<ResCache, RES_CACHE_SLOTS>;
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
