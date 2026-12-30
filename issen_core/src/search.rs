#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::last_cache::*;
use crate::midgame::*;
use crate::pool::WorkerPool;
use crate::table::*;
use crate::think::*;
use crate::ybwc::*;
use anyhow::Result;
use arrayvec::ArrayVec;
use crc64::Crc64;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::cmp::{max, min};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

#[derive(Debug, Serialize, Deserialize)]
pub struct SolveRequest {
    pub board: String,
    pub alpha: i8,
    pub beta: i8,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SolveResponse {
    pub result: i8,
    pub node_count: usize,
    pub st_cut_count: usize,
}

/// 並列探索のアルゴリズム
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParallelAlgorithm {
    /// Simplified ABDADA（`midgame.rs`）。全スレッドがルートから同じ探索を行い、置換表を介して協調する
    Abdada,
    /// Young Brothers Wait Concept（`ybwc.rs`）。長男の探索が終わった局面の残りの手を、空いているスレッドに配る
    Ybwc,
}

/// 探索のパラメータ。空きマス数の閾値の意味は各フィールドのコメントを参照。
/// 設定ファイル（`SolverConfig`）から読むときは、書かれていないフィールドに `Default` の値を使う。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchParams {
    /// 並列探索のアルゴリズム
    pub parallel_algorithm: ParallelAlgorithm,
    /// YBWC: 全部の手を探索する見込みの局面（ALL ノード）を、長男の結果を待たずに分割する
    pub ybwc_split_all: bool,
    /// YBWC: 仕事が無いスレッドが、まだ閉じている分割点（`ybwc_cut_wait`・`ybwc_all_wait` 待ち）の手を先読みする
    pub ybwc_help_closed: bool,
    /// YBWC: カットされる見込みの局面（CUT ノード）は、長男のあと弟がこの数だけ失敗するまで、
    /// ほかに手伝える分割点が無いスレッドにしか手を配らない。
    /// 既定の値（`ybwc_cut_wait` 2、`ybwc_all_wait` 1）は 64 スレッド以下で最良。
    /// 96 スレッド以上では、どちらも 0 にしたほうが速い（192 スレッドで約 8%。64 スレッドでは約 3% 遅い）
    pub ybwc_cut_wait: usize,
    /// YBWC: 長男を待たずに分割した局面は、手がこの数だけ失敗するまで、
    /// ほかに手伝える分割点が無いスレッドにしか手を配らない
    pub ybwc_all_wait: usize,
    /// YBWC: PV の局面で、前のパス（事前パス）が求めた値を見積もりにして、
    /// 弟の手を長男と並行に探索する（事前パスの中では、前のパスの値が無ければ評価値を見積もりにする）
    pub ybwc_pv_split: bool,
    /// move ordering で評価値が最善手より大きく劣る手を探索しない（完全読みではなくなる）
    pub reduce: bool,
    /// この深さ以上では並列探索をやめて逐次探索に移る
    pub parallel_depth_limit: i8,
    /// 空きマスがこれより少ない局面は逐次探索（solve_inner）に移る
    pub parallel_empties_limit: i8,
    /// 空きマスがこれ以上の局面は、評価値で手を並べ替える
    pub eval_ordering_limit: i8,
    /// 空きマスがこれ以上で eval_ordering_limit より少ない局面は、fastest-first の代わりに、
    /// 子局面の評価値（ordering_evaluator）と相手の weighted mobility を足したもので手を並べ替える
    pub eval_mobility_ordering_limit: i8,
    /// 空きマスがこれ以上の局面は、共有置換表を使う
    pub res_cache_limit: i8,
    /// 空きマスがこれ以上の局面は、スレッドごとの置換表を使う
    pub local_res_cache_limit: i8,
    /// 空きマスがこれ以上の局面は、安定石による枝刈りを試す
    pub stability_cut_limit: i8,
    /// 空きマスがこれ以上の局面は、fastest-first で手を並べ替える
    pub ffs_ordering_limit: i8,
    /// 空きマスがこれ以上の局面は、マスの種類による静的な順序で手を並べる
    pub static_ordering_limit: i8,
    /// 完全読みの前に行う選択的探索（事前パス）のマージン（石数）。書いた順に1回ずつ事前パスを行う。空なら行わない。
    /// 事前パスでは、評価値で手を並べ替える局面（空きマスが `eval_ordering_limit` 以上）の null window 探索で、
    /// 並べ替えに使った浅い探索の値が窓からこの石数以上離れていたら、探索せずにその側の結果を返す。
    /// 事前パスの結果は最善手だけを別の置換表（`SolveObj::hint_cache`）に残し、
    /// 後のパスと完全読みで最初に試す手に使う。事前パスは `parallel_algorithm` によらず YBWC で探索する。
    /// 小さいマージンのパスは安く、空きマスの多い局面の手を当てる。最後の大きいマージンのパスは
    /// 完全読みの 1〜3 割のノードを使うが、浅いパスが PV の手を間違えた問題（FFO #57 など）で効く。
    /// 既定の [2, 5, 10] は PatternMLP に合わせた値。評価値が粗いパターン評価では [4, 8, 16] が良い
    /// （`configs/pattern-linear.toml`）
    pub selective_margins: Vec<i8>,
    /// ルートの空きマスがこれ以上のときだけ事前パスを行う
    pub selective_min_empties: i8,
    /// 事前パスで、空きマスがこれ未満の局面を逐次探索で解く（完全読みの `parallel_empties_limit` に当たる）。
    /// 事前パスは木が細く、直列につながった部分が時間を決めるので、逐次に解く単位を小さくして待ちを減らす。
    /// 逐次探索に入ると打ち切り（マージン）が効かなくなるので、値を変えると事前パスの結果も少し変わる
    pub selective_parallel_empties_limit: i8,
    /// 最初のこの回数の事前パス（ただし最後のパスは除く）では、空きマスが `eval_ordering_limit` 未満の局面を
    /// 完全読みせずに、評価値をその局面の値にする（中盤探索と同じ）。
    /// ふつうの事前パスは、打ち切られなかった末端（1 つ数千ノード）を順に完全読みするので、最初のパスでは
    /// 直列につながった部分が長く、スレッドが余る。評価値にすると最初のパスは数分の 1 の時間で終わり、
    /// 次のパスへのヒントとしては足りる（2 回目もそうすると、3 回目のパスが膨らむ）
    pub selective_eval_passes: usize,
    /// 末端を評価値にする事前パスを手伝うスレッド数の上限（ルートのスレッドを含む）。0 なら制限しない。
    /// このパスは並べ替えの評価値探索が直列につながっていて、仕事は数スレッド分しか無い。
    /// 全スレッドで手伝うと、起こす手間と SMT の相方の分だけ遅くなる（32 スレッドで、8 にすると 4 割短い）
    pub selective_eval_pass_threads: usize,
    /// 評価値が窓からこの石数以上離れた局面では、並べ替えの手間を省く。上に離れていれば最初の手で
    /// たいていカットでき、下に離れていれば全部の手を探索するので順序が効かない。127 なら省かない。
    /// - 完全読みの、評価値探索で並べる局面（浅いほうから順に深くする）: ある深さの値が離れていたら、
    ///   それより深い探索をしない。窓に近い局面は、事前パスが探索して最善手を hint_cache に残していることが多い。
    ///   事前パスでは、深い探索の値を打ち切りの見積もりに使うので、この値によらず最後まで探索する
    /// - 逐次探索の、子局面の評価値と着手可能数で並べる局面（空きマス `eval_mobility_ordering_limit` 以上）:
    ///   親が求めたこの局面の評価値が離れていたら、着手可能数だけで並べる
    ///
    /// 評価 1 回が重い PatternMLP では、6（既定）にすると 25 石空きで 4〜8%、FFO #40-59 で約 11% 速い（ノードは 6〜20% 増える）。
    /// パターン評価では、評価が安いので、ノードが増える分だけ遅くなる（`configs/pattern-linear.toml` は 127）
    pub ordering_far: i8,
    /// 事前パスを行ったとき、完全読みのルートの窓を事前パスの値の周りに絞る（`aspiration_window`）。
    /// 外れたら、残りの側を探索し直す。事前パスが悪い手を最善手と同点に見積もって先頭に残しても、
    /// その手の正確な値を求めずに済む（FFO #57 はどちらの手が残るかが実行ごとに変わり、完全読みが約 1G か約 11G ノードになっていた）
    pub aspiration: bool,
    /// 探索スレッド数が使える CPU の数と同じとき、スレッドを1つずつ別々の CPU へ固定する（Linux のみ）。
    /// ほかのプロセスで CPU が埋まっているマシンでは、固定しないとスレッドが同じ CPU に偏って遅くなる
    /// （nice 19 のプロセスで全 CPU が埋まった 7950X3D で、25 石空きの局面が 2〜4 割）。
    /// スレッド数が CPU の数より少ないときは、どの CPU を使うかをスケジューラに任せる
    pub pin_threads: bool,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            parallel_algorithm: ParallelAlgorithm::Ybwc,
            ybwc_split_all: true,
            ybwc_help_closed: true,
            ybwc_cut_wait: 2,
            ybwc_all_wait: 1,
            ybwc_pv_split: true,
            reduce: false,
            parallel_depth_limit: 16,
            parallel_empties_limit: 15,
            eval_ordering_limit: 15,
            eval_mobility_ordering_limit: 13,
            res_cache_limit: 13,
            local_res_cache_limit: 10,
            stability_cut_limit: 7,
            ffs_ordering_limit: 6,
            static_ordering_limit: 5,
            selective_margins: vec![2, 5, 10],
            selective_min_empties: 24,
            selective_parallel_empties_limit: 14,
            selective_eval_passes: 1,
            selective_eval_pass_threads: 8,
            ordering_far: 6,
            aspiration: true,
            pin_threads: true,
        }
    }
}

pub struct SolveObj<Eval: Evaluator> {
    pub res_cache: Arc<ResCacheTable>,
    pub eval_cache: Arc<EvalCacheTable>,
    pub local_res_cache: LocalResCache,
    pub evaluator: Arc<Eval>,
    // move ordering の評価値探索（深さ 1 以上）の末端で使う評価関数。
    // パターンを減らした軽い評価関数を指定すると速くなる。指定しなければ evaluator と同じもの。
    // 深さ 0（子局面の評価値そのもの）で手を並べるときは、精度のよい evaluator を使う。
    // move ordering の評価値探索は eval_cache を使うので、evaluator と違う評価関数にするときは、
    // 同じ eval_cache を evaluator での探索と共有しないこと（置換表に違う評価関数の値が混ざる）
    pub ordering_evaluator: Arc<Eval>,
    pub last_cache: Arc<LastCache>,
    pub params: SearchParams,
    pub cache_generation: u32,
    pub local_cache_generation: u32,
    // 事前パス（選択的探索）の置換表。事前パスの結果は正確ではないので res_cache とは分けておき、
    // 完全読みでは最善手だけを、最初に試す手として使う
    pub hint_cache: Arc<ResCacheTable>,
    // 事前パスの探索中なら、そのマージン（評価値の単位）。完全読みでは None
    pub selective: Option<i32>,
    // 並列探索が終わったことを知らせる印（YBWC が探索のあいだだけ設定する）。
    // 逐次探索（solve_inner）は、置換表を使う局面に入るたびにこれを見て、立っていたら打ち切る
    pub(crate) stop: Option<Arc<AtomicBool>>,
    // 打ち切ったら true。このとき solve_inner の戻り値には意味が無い
    pub(crate) stopped: bool,
    // 逐次探索を途中で打ち切るかを調べる関数とその引数（YBWC が、祖先の分割点のカットを伝えるのに使う）
    pub(crate) abort_probe: Option<(usize, fn(usize) -> bool)>,
    // 事前パスごとに変える番号。hint_cache の上下界は、同じ番号のパスが書いたものだけを使う
    pub hint_generation: u32,
    // 事前パスで、空きマスが eval_ordering_limit 未満の局面の値を評価値で代える（SearchParams::selective_eval_passes）。
    // このときの値は正確でないので、res_cache にもスレッドごとの置換表にも書かない
    pub(crate) eval_leaf: bool,
    // 逐次探索で、親が子局面を探索する直前に入れる、その子局面の評価値（子局面の手番から見た値。無ければ i16::MIN）。
    // 子局面は、これが窓から遠ければ評価値による並べ替えを省く（SearchParams::ordering_far）
    pub(crate) node_eval: i16,
    // 並べ替えの結果の置換表
    pub ordering_cache: Arc<OrderingCache>,
    // move ordering 用の評価値探索器。スレッドごとに1つ持ち、使い回す。
    // 子局面ごとに作ると evaluator と eval_cache の Arc を clone することになり、
    // 全スレッドが同じ参照カウントのキャッシュラインに書き込んで、スレッド数が多いときに NPS が落ちる。
    ordering_searcher: Searcher<Eval>,
    /// 並列探索の部分で、この時刻を過ぎたら探索を打ち切る（`simplified_abdada_checked` が None を返す）
    pub deadline: Option<Instant>,
    // 並列探索のスレッドと、スレッドごとのコンテキスト（この SolveObj の clone）。
    // 探索のたびに作ると、スレッドごとの置換表の確保と初期化で数十ミリ秒かかるので、使い回す
    pool: Option<WorkerPool<SolveObj<Eval>>>,
}

fn make_ordering_searcher<Eval: Evaluator>(
    evaluator: &Arc<Eval>,
    eval_cache: &Arc<EvalCacheTable>,
    cache_generation: u32,
) -> Searcher<Eval> {
    Searcher {
        evaluator: evaluator.clone(),
        cache: eval_cache.clone(),
        timer: None,
        node_count: 0,
        cache_generation,
        // 完全読みの move ordering は、以前と同じ探索（と master の reduce_shallow）で行う
        params: MidgameParams::legacy(),
        history: Default::default(),
        reduce_shallow: true,
        parallel: None,
    }
}

impl<Eval: Evaluator> Clone for SolveObj<Eval> {
    fn clone(&self) -> Self {
        SolveObj::<Eval> {
            res_cache: self.res_cache.clone(),
            eval_cache: self.eval_cache.clone(),
            local_res_cache: self.local_res_cache.clone(),
            evaluator: self.evaluator.clone(),
            ordering_evaluator: self.ordering_evaluator.clone(),
            last_cache: self.last_cache.clone(),
            params: self.params.clone(),
            cache_generation: self.cache_generation.clone(),
            local_cache_generation: self.local_cache_generation.clone(),
            hint_cache: self.hint_cache.clone(),
            selective: self.selective,
            stop: None,
            stopped: false,
            abort_probe: None,
            hint_generation: self.hint_generation,
            eval_leaf: self.eval_leaf,
            node_eval: i16::MIN,
            ordering_cache: self.ordering_cache.clone(),
            ordering_searcher: self.ordering_searcher.clone(),
            deadline: self.deadline,
            pool: None,
        }
    }
}

fn sync_arc<T>(dst: &mut Arc<T>, src: &Arc<T>) {
    if !Arc::ptr_eq(dst, src) {
        *dst = src.clone();
    }
}

// 前の探索で使ったコンテキスト worker の設定と共有の表を、master に合わせる。
// スレッドごとの置換表の中身は残す（局面の値の上下界なので、別の探索でもそのまま使える）
fn sync_worker<Eval: Evaluator>(worker: &mut SolveObj<Eval>, master: &SolveObj<Eval>) {
    sync_arc(&mut worker.res_cache, &master.res_cache);
    sync_arc(&mut worker.eval_cache, &master.eval_cache);
    sync_arc(&mut worker.evaluator, &master.evaluator);
    sync_arc(&mut worker.ordering_evaluator, &master.ordering_evaluator);
    sync_arc(&mut worker.last_cache, &master.last_cache);
    sync_arc(&mut worker.hint_cache, &master.hint_cache);
    sync_arc(&mut worker.ordering_cache, &master.ordering_cache);
    worker.params.clone_from(&master.params);
    worker.cache_generation = master.cache_generation;
    worker.selective = master.selective;
    worker.hint_generation = master.hint_generation;
    worker.eval_leaf = master.eval_leaf;
    worker.deadline = master.deadline;
}

impl<Eval: Evaluator> SolveObj<Eval> {
    pub fn new(
        res_cache: Arc<ResCacheTable>,
        eval_cache: Arc<EvalCacheTable>,
        evaluator: Arc<Eval>,
        params: SearchParams,
        cache_generation: u32,
    ) -> SolveObj<Eval> {
        let ordering_searcher = make_ordering_searcher(&evaluator, &eval_cache, cache_generation);
        SolveObj {
            res_cache,
            eval_cache,
            local_res_cache: LocalResCache::new(65536),
            ordering_evaluator: evaluator.clone(),
            evaluator,
            last_cache: Arc::new(LastCache::new()),
            params,
            cache_generation,
            local_cache_generation: 0,
            hint_cache: Arc::new(ResCacheTable::new(1, 1 << 20)),
            selective: None,
            stop: None,
            stopped: false,
            abort_probe: None,
            hint_generation: 0,
            eval_leaf: false,
            node_eval: i16::MIN,
            ordering_cache: Arc::new(OrderingCache::new(ORDERING_CACHE_SIZE)),
            ordering_searcher,
            deadline: None,
            pool: None,
        }
    }

    /// 探索を打ち切るべきなら true を返す
    #[inline]
    pub(crate) fn check_stop(&mut self) -> bool {
        if let Some(stop) = &self.stop
            && stop.load(Ordering::Relaxed)
        {
            self.stopped = true;
        }
        if let Some((arg, probe)) = self.abort_probe
            && probe(arg)
        {
            self.stopped = true;
        }
        self.stopped
    }

    /// 並列探索のスレッド num_threads 本のそれぞれで f(スレッド番号, スレッドのコンテキスト) を実行し、
    /// 結果を番号順に返す。番号 0 は呼び出したスレッドで、この SolveObj をコンテキストとして実行する。
    /// ほかのスレッドとそのコンテキスト（この SolveObj の clone）は、前の探索のものを使い回す
    pub(crate) fn run_workers<R: Send>(
        &mut self,
        num_threads: usize,
        f: impl Fn(usize, &mut SolveObj<Eval>) -> R + Sync,
    ) -> Vec<R> {
        if num_threads == 1 {
            return vec![f(0, self)];
        }
        let pin = self.params.pin_threads && num_threads == num_cpus::get();
        let mut pool = match self.pool.take() {
            Some(mut pool) if pool.len() == num_threads && pool.is_pinned() == pin => {
                pool.for_each_context(|worker| sync_worker(worker, self));
                pool
            }
            _ => WorkerPool::new((1..num_threads).map(|_| self.clone()).collect(), pin),
        };
        let results = pool.run(self, f);
        self.pool = Some(pool);
        results
    }
}

pub enum CutType {
    NoCut,
    MoreThanBeta(i8),
    LessThanAlpha(i8),
}

#[derive(Clone, Copy)]
pub struct SolveStat {
    pub node_count: usize,
    pub st_cut_count: usize,
}

impl SolveStat {
    pub fn one() -> SolveStat {
        SolveStat {
            node_count: 1,
            st_cut_count: 0,
        }
    }
    pub fn one_stcut() -> SolveStat {
        SolveStat {
            node_count: 1,
            st_cut_count: 1,
        }
    }
    pub fn zero() -> SolveStat {
        SolveStat {
            node_count: 0,
            st_cut_count: 0,
        }
    }
    pub fn merge(&mut self, that: SolveStat) {
        self.node_count += that.node_count;
        self.st_cut_count += that.st_cut_count;
    }
}

#[derive(Clone)]
pub struct SubSolver {
    pub client: Arc<Client>,
    pub sem: Arc<Semaphore>,
    pub workers: Arc<Vec<String>>,
}

impl SubSolver {
    pub fn new(worker_urls: &[String]) -> SubSolver {
        SubSolver {
            client: Arc::new(Client::new()),
            sem: Arc::new(Semaphore::new(128)),
            workers: Arc::new(worker_urls.to_vec()),
        }
    }

    #[allow(dead_code)]
    pub async fn solve_remote(&self, board: Board, (alpha, beta): (i8, i8)) -> Result<(i8, SolveStat)> {
        let data = SolveRequest {
            board: board.to_base81(),
            alpha,
            beta,
        };
        let mut hasher = Crc64::new();
        hasher.write(&board.player.to_le_bytes())?;
        hasher.write(&board.opponent.to_le_bytes())?;
        let data_json = serde_json::json!(data);
        let worker_id = hasher.get() as usize % self.workers.len();
        let url = &self.workers[worker_id];
        let permit = self.sem.acquire().await?;
        let resp = self.client.post(url).json(&data_json).send().await?;
        let res = resp.json::<SolveResponse>().await?;
        drop(permit);
        let stat = SolveStat {
            node_count: res.node_count,
            st_cut_count: res.st_cut_count,
        };
        Ok((res.result, stat))
    }
}

#[derive(PartialEq, Debug)]
pub enum CacheLookupResult {
    Cut(i8),
    NoCut(i8, i8, Option<Hand>),
}

pub fn make_lookup_result(res_cache: Option<ResCache>, (alpha, beta): (&mut i8, &mut i8)) -> CacheLookupResult {
    let (lower, upper, old_best) = match res_cache {
        Some(cache) => (cache.lower, cache.upper, cache.best.unpack()),
        None => (-(BOARD_SIZE as i8), BOARD_SIZE as i8, None),
    };
    let old_alpha = *alpha;
    *alpha = max(lower, *alpha);
    *beta = min(upper, *beta);
    if *alpha >= *beta {
        if old_alpha >= upper {
            CacheLookupResult::Cut(upper)
        } else {
            CacheLookupResult::Cut(lower)
        }
    } else {
        CacheLookupResult::NoCut(lower, upper, old_best)
    }
}

pub fn lookup_table<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (&mut i8, &mut i8),
) -> CacheLookupResult {
    let res_cache = solve_obj.res_cache.get(board);
    make_lookup_result(res_cache, (alpha, beta))
}

/// 評価値で手を並べ替える局面（空きマスが多い局面）の置換表を引く。
/// 事前パスでは hint_cache を使う。完全読みでは res_cache を使い、最善手が無ければ hint_cache のものを返す
pub fn lookup_upper<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (&mut i8, &mut i8),
) -> CacheLookupResult {
    if solve_obj.selective.is_some() {
        return match solve_obj.hint_cache.get(board) {
            // ほかのパス（マージンが違う）の上下界は使わず、最善手だけを使う
            Some(cache) if cache.generation != solve_obj.hint_generation => {
                CacheLookupResult::NoCut(-(BOARD_SIZE as i8), BOARD_SIZE as i8, cache.best.unpack())
            }
            cache => make_lookup_result(cache, (alpha, beta)),
        };
    }
    match lookup_table(solve_obj, board, (alpha, beta)) {
        CacheLookupResult::NoCut(lower, upper, None) => {
            let hint = solve_obj
                .hint_cache
                .get(board)
                .and_then(|cache| cache.best.unpack());
            CacheLookupResult::NoCut(lower, upper, hint)
        }
        result => result,
    }
}

/// 前のパス（事前パス）が求めた局面の値。値が1つに決まっていたときだけ返す
pub fn hint_value<Eval: Evaluator>(solve_obj: &SolveObj<Eval>, board: Board) -> Option<i8> {
    let cache = solve_obj.hint_cache.get(board)?;
    let same_pass = solve_obj.selective.is_some() && cache.generation == solve_obj.hint_generation;
    (!same_pass && cache.lower == cache.upper).then_some(cache.lower)
}

/// lookup_upper で引いた局面の結果を書く。range は lookup_upper が返した上下界
pub fn update_upper<Eval: Evaluator>(
    solve_obj: &SolveObj<Eval>,
    board: Board,
    res: i8,
    best: Option<Hand>,
    (alpha, beta): (i8, i8),
    range: (i8, i8),
) {
    // fail-low のときの best は、どの手もカットできなかった中で上界がいちばん高かった手にすぎない。
    // 次にこの局面を探索するとき最初に試す手としては当てにならないので、残さない
    let best = if res > alpha { best } else { None };
    if solve_obj.selective.is_some() {
        let record = make_record(
            solve_obj.hint_generation,
            board,
            res,
            best,
            (alpha, beta),
            range,
        );
        solve_obj.hint_cache.update_generation(record);
    } else {
        update_table(
            &solve_obj.res_cache,
            solve_obj.cache_generation,
            board,
            res,
            best,
            (alpha, beta),
            range,
        );
    }
}

/// 事前パスで、局面の評価値探索の値 estimate（手番側から見た値）が null window (alpha, alpha + 1) から
/// マージン以上離れていたら、探索せずに返す結果。窓の端ではなく、同じ評価値で打ち切れる限界の値を返す（fail-soft）。
/// PV の局面で見積もりの窓を使って先に探索した結果が、見積もりが外れても置換表の上下界として使える
pub fn selective_cut<Eval: Evaluator>(
    solve_obj: &SolveObj<Eval>,
    estimate: i16,
    (alpha, beta): (i8, i8),
) -> Option<i8> {
    let margin = solve_obj.selective?;
    if beta as i16 - alpha as i16 != 1 {
        return None;
    }
    let scale = solve_obj.evaluator.score_scale() as i32;
    let estimate = estimate as i32;
    let limit = BOARD_SIZE as i32;
    if estimate >= beta as i32 * scale + margin {
        // 同じ評価値なら、窓がここまで高くても打ち切る。その限界の値を下界として返す（fail-soft）。
        // 見積もりの窓で先に探索した結果が、あとで窓がずれても置換表の上下界として使える
        Some(
            (estimate - margin)
                .div_euclid(scale)
                .clamp(beta as i32, limit) as i8,
        )
    } else if estimate <= alpha as i32 * scale - margin {
        Some((-(-(estimate + margin)).div_euclid(scale)).clamp(-limit, alpha as i32) as i8)
    } else {
        None
    }
}

/// Enhanced transposition cutoff: 子局面の置換表の上界だけで beta カットできるなら、その結果と手を返す。
/// 手の並べ替え（評価値探索）より前に呼んで、並べ替えごと省く。
/// 事前パスでは、完全読みの上界に加えて、同じパスが hint_cache に書いた上界も使う
pub fn etc_cut<Eval: Evaluator>(solve_obj: &SolveObj<Eval>, board: Board, beta: i8) -> Option<(i8, Hand)> {
    // 子局面のクラスタは別々の場所にあるので、先に全部読み込み始めてから順に引く
    let nexts: ArrayVec<(Board, Hand), MAX_NEXT_COUNT> = board.next_iter().collect();
    for &(next, _) in nexts.iter() {
        solve_obj.res_cache.prefetch(next);
    }
    for (next, pos) in nexts {
        if let Some(cache) = solve_obj.res_cache.get(next)
            && -cache.upper >= beta
        {
            return Some((-cache.upper, pos));
        }
        if solve_obj.selective.is_some()
            && let Some(cache) = solve_obj.hint_cache.get(next)
            && cache.generation == solve_obj.hint_generation
            && -cache.upper >= beta
        {
            return Some((-cache.upper, pos));
        }
    }
    None
}

/// 空きマス数ごとの、安定石によるカットを試す alpha の下限（Edax の NWS_STABILITY_THRESHOLD）。
/// 相手の安定石による上界が alpha 以下になるには、相手の安定石がそれなりに多くなければならず、
/// alpha が低いうちはまず起こらないので、安定石を計算しない
const STABILITY_THRESHOLD: [i8; 65] = {
    let mut t = [64i8; 65];
    let head = [
        99, 99, 99, 99, 6, 8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 48, 50, 50,
        52, 52, 54, 54, 56, 56, 58, 58, 60, 60, 62, 62,
    ];
    let mut i = 0;
    while i < head.len() {
        t[i] = head[i];
        i += 1;
    }
    t
};

#[inline(always)]
pub fn stability_cut(board: Board, (alpha, beta): (i8, i8)) -> CutType {
    let threshold = STABILITY_THRESHOLD[popcnt(board.empty()) as usize];
    let want_op = alpha >= threshold;
    let want_me = beta <= -threshold;
    if !want_op && !want_me {
        return CutType::NoCut;
    }
    let (bits_me, bits_op) = board.stable_partial_select(want_me, want_op);
    let lower = 2 * popcnt(bits_me) - BOARD_SIZE as i8;
    let upper = (BOARD_SIZE as i8) - 2 * popcnt(bits_op);
    if want_op && upper <= alpha {
        CutType::LessThanAlpha(upper)
    } else if want_me && lower >= beta {
        CutType::MoreThanBeta(lower)
    } else {
        CutType::NoCut
    }
}

/// 手の並べ替えの探索で、最善の手からこれ以上（石）悪い手の値は正確に求めない
const ORDERING_WINDOW: i32 = 4;

fn calc_max_depth(rem: i8) -> i8 {
    let mut th_depth = 9;
    if rem <= 27 {
        th_depth += (30 - rem) / 3;
    }
    let mut max_depth = 0;
    if rem >= th_depth {
        max_depth = (rem - 14) / 3;
        if rem >= 27 {
            max_depth += 1;
        }
        max_depth = max_depth.max(0).min(6);
    }
    max_depth
}

/// move_ordering_impl が返す手の最大数
pub const MAX_NEXT_COUNT: usize = 32;

// 置換表の最善手 old_best を先頭に移す（ほかの手の順序は変えない）
fn move_to_front(result: &mut [(Hand, Board)], old_best: Option<Hand>) {
    if let Some(h) = old_best
        && let Some(i) = result.iter().position(|&(hand, _)| hand == h)
    {
        result[..=i].rotate_right(1);
    }
}

/// 手を、よさそうな順に並べて返す。old_best（置換表の最善手）があれば先頭にする。
/// window は探索の窓（石数）。
/// 2つ目の戻り値は、並べ替えに使った評価値探索による局面の値（手番側から見た評価値。打てる手が無ければ None）。
/// 完全読みで浅い探索のところで止めたときは、その深さの値
pub fn move_ordering_impl<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    old_best: Option<Hand>,
    window: (i8, i8),
) -> (ArrayVec<(Hand, Board), MAX_NEXT_COUNT>, Option<i16>) {
    // 並べ替えは局面だけで決まる。前のパスなどで並べ替えた局面なら、評価値探索をやり直さない
    if let Some((mut result, estimate)) = solve_obj.ordering_cache.get(board) {
        move_to_front(&mut result, old_best);
        return (result, Some(estimate));
    }
    // 子局面とその着手可能位置
    let mut children = ArrayVec::<(Board, u64), MAX_NEXT_COUNT>::new();
    let mut hands = ArrayVec::<Hand, MAX_NEXT_COUNT>::new();
    for (next, pos) in board.next_iter() {
        children.push((next, next.mobility_bits()));
        hands.push(pos);
    }

    let rem = popcnt(board.empty());
    let max_depth = calc_max_depth(rem);
    let min_depth = (max_depth - 3).max(0);
    // ordering_evaluator と eval_cache は pub なので、差し替えられていたら作り直す（ptr_eq は参照カウントに触れない）
    if !Arc::ptr_eq(
        &solve_obj.ordering_searcher.evaluator,
        &solve_obj.ordering_evaluator,
    ) || !Arc::ptr_eq(&solve_obj.ordering_searcher.cache, &solve_obj.eval_cache)
    {
        solve_obj.ordering_searcher = make_ordering_searcher(
            &solve_obj.ordering_evaluator,
            &solve_obj.eval_cache,
            solve_obj.cache_generation,
        );
    }
    solve_obj.ordering_searcher.cache_generation = solve_obj.cache_generation;
    let score_min = solve_obj.evaluator.score_min();
    let score_max = solve_obj.evaluator.score_max();
    let score_scale = solve_obj.evaluator.score_scale();
    // 相手の着手可能数が多い手を後回しにする加点
    let mut bonus = [0i16; MAX_NEXT_COUNT];
    for (b, &(_, mobility)) in bonus.iter_mut().zip(children.iter()) {
        let mobility_score = popcnt(mobility) as i16;
        // 1手あたりの石数。空きマスが少ない局面ほど重くする。
        // 以前はこの 4 分の 1 だった（full-25 の先頭200問の1スレッドで、4 倍にすると時間 −11%（パターン評価は −9%））
        let stones = if rem < 18 {
            4
        } else if rem < 22 {
            2
        } else {
            1
        };
        *b = mobility_score * score_scale * stones;
    }
    // 現在の手の順序（children の添字）。反復のたびにその深さの探索結果で並べ替える
    let mut order: ArrayVec<u8, MAX_NEXT_COUNT> = (0..children.len() as u8).collect();
    let mut scores = [0i16; MAX_NEXT_COUNT];
    // 並べ替えのキー: 上位がスコア、下位 8 ビットが order での位置。
    // 位置が一意なので、同じスコアの手は前の順序のまま並ぶ（安定ソートと同じ順序になる）
    let mut keys = ArrayVec::<i32, MAX_NEXT_COUNT>::new();
    // 最後の深さまで探索した（途中で止めた結果は、ordering_cache に入れない）
    let mut complete = true;
    for think_depth in min_depth..=max_depth {
        if think_depth == 0 {
            // 深さ 0 の探索は評価値そのもの。親局面からの差分でまとめて評価する
            solve_obj.ordering_searcher.node_count += children.len();
            solve_obj
                .evaluator
                .eval_children(board, &children, &mut scores[..children.len()]);
        } else {
            // 置換表の状態が変わるので、探索は前の反復で並べた順に行う
            // 最善の手より ORDERING_WINDOW 石以上悪いと分かれば十分なので、そこで窓を切る
            // （悪い手は反証が1つ見つかったところで打ち切られる）
            let mut best = score_max;
            for &i in order.iter() {
                let beta = if best < score_max {
                    (best as i32 + ORDERING_WINDOW * score_scale as i32).min(score_max as i32) as i16
                } else {
                    score_max
                };
                let score = solve_obj
                    .ordering_searcher
                    .think(
                        children[i as usize].0,
                        score_min,
                        beta,
                        false,
                        think_depth as i32 * DEPTH_SCALE,
                    )
                    .unwrap()
                    .0;
                scores[i as usize] = score;
                best = best.min(score);
            }
        }
        keys.clear();
        for (rank, &i) in order.iter().enumerate() {
            let score = scores[i as usize] + bonus[i as usize];
            keys.push(((score as i32) << 8) | rank as i32);
        }
        keys.sort_unstable();
        let prev_order = order.clone();
        for (o, &key) in order.iter_mut().zip(keys.iter()) {
            *o = prev_order[(key & 0xff) as usize];
        }
        // 完全読みでは、この深さの評価値が窓から離れていたら、深い探索で並べ直さない。
        // 上に離れていれば今の先頭の手でたいていカットでき、下に離れていれば全部の手を探索するので順序が効かない。
        // 窓に近い局面は、事前パスが探索して最善手を hint_cache に残していることが多い。
        // 事前パスでは、深い探索の値を打ち切りの見積もりに使うので、最後まで探索する
        if solve_obj.selective.is_none()
            && think_depth < max_depth
            && let Some(&worst) = scores[..children.len()].iter().min()
        {
            let estimate = -(worst as i32);
            let scale = score_scale as i32;
            let far = solve_obj.params.ordering_far as i32;
            if estimate >= (window.1 as i32 + far) * scale || estimate <= (window.0 as i32 - far) * scale {
                complete = false;
                break;
            }
        }
    }
    let mut result: ArrayVec<(Hand, Board), MAX_NEXT_COUNT> = order
        .iter()
        .map(|&i| (hands[i as usize], children[i as usize].0))
        .collect();
    if !keys.is_empty() && solve_obj.params.reduce {
        // 最善の手より評価値が大きく劣る手を探索しない
        let threshold = (keys[0] >> 8) + 16 * score_scale as i32;
        let count = keys
            .iter()
            .take_while(|&&key| (key >> 8) < threshold)
            .count();
        result.truncate(count);
    }
    let estimate = scores[..children.len()].iter().min().map(|&score| -score);
    if let Some(estimate) = estimate
        && complete
    {
        solve_obj.ordering_cache.put(board, &result, estimate);
    }
    move_to_front(&mut result, old_best);
    (result, estimate)
}

pub fn solve<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    _worker_urls: &[String],
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (i8, Option<Hand>, SolveStat) {
    solve_parallel(solve_obj, board, (alpha, beta), passed, depth, num_threads)
}

/// 1つの局面を1回探索する手段。事前パスと完全読みを重ねる手順（solve_sequence）が使う
pub(crate) trait RootSearch<Eval: Evaluator> {
    fn solve_obj(&mut self) -> &mut SolveObj<Eval>;
    /// 探索する。exact は完全読み（事前パスでない）かどうか
    fn search(
        &mut self,
        board: Board,
        window: (i8, i8),
        passed: bool,
        depth: i8,
        exact: bool,
    ) -> (i8, Option<Hand>, SolveStat);
}

// 探索のたびに全スレッドを動かして、1つの局面を探索する
struct Standalone<'a, Eval: Evaluator> {
    solve_obj: &'a mut SolveObj<Eval>,
    num_threads: Option<usize>,
}

impl<Eval: Evaluator> RootSearch<Eval> for Standalone<'_, Eval> {
    fn solve_obj(&mut self) -> &mut SolveObj<Eval> {
        self.solve_obj
    }

    fn search(
        &mut self,
        board: Board,
        window: (i8, i8),
        passed: bool,
        depth: i8,
        exact: bool,
    ) -> (i8, Option<Hand>, SolveStat) {
        // 事前パスは parallel_algorithm によらず YBWC で探索する
        if exact && self.solve_obj.params.parallel_algorithm == ParallelAlgorithm::Abdada {
            simplified_abdada(
                self.solve_obj,
                board,
                window,
                passed,
                depth,
                self.num_threads,
            )
        } else {
            ybwc(
                self.solve_obj,
                board,
                window,
                passed,
                depth,
                self.num_threads,
            )
        }
    }
}

// 事前パスの番号。まとめ解きでは複数の局面の事前パスが同じ hint_cache を同時に使うので、プロセス全体で一意にする
static HINT_GENERATION: AtomicU32 = AtomicU32::new(0);

// 完全読みの前に、選択的探索（事前パス）で hint_cache に最善手を入れておく。
// 戻り値は事前パスの統計と、最後のパスが求めたルートの値（事前パスを行わなければ None）
// 2 回目以降の事前パスで、ルートの窓を前のパスの値の周りに絞る幅（石数）
const PRE_PASS_ASPIRATION_WIDTH: i8 = 2;

fn selective_pre_passes<Eval: Evaluator>(
    searcher: &mut impl RootSearch<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
) -> (SolveStat, Option<i8>) {
    let mut stat = SolveStat::zero();
    let mut value = None;
    if popcnt(board.empty()) < searcher.solve_obj().params.selective_min_empties {
        return (stat, value);
    }
    let margins = searcher.solve_obj().params.selective_margins.clone();
    for (index, &margin) in margins.iter().enumerate() {
        let solve_obj = searcher.solve_obj();
        // 最後のパスは、完全読みの最初の手を決めるので、末端まで読む
        solve_obj.eval_leaf = index < solve_obj.params.selective_eval_passes && index + 1 < margins.len();
        solve_obj.selective = Some(margin as i32 * solve_obj.evaluator.score_scale() as i32);
        solve_obj.hint_generation = HINT_GENERATION
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        // 2 回目以降は、前のパスの値の周りに窓を絞る（外れたら元の窓で探索し直す）。
        // 窓が広いと、PV の局面が増えて、打ち切りの効かない探索が増える
        let mut window = (alpha, beta);
        if searcher.solve_obj().params.aspiration
            && let Some(v) = value
        {
            window = (
                max(alpha, v.saturating_sub(PRE_PASS_ASPIRATION_WIDTH)),
                min(beta, v.saturating_add(PRE_PASS_ASPIRATION_WIDTH)),
            );
        }
        let (mut res, _, pass_stat) = searcher.search(board, window, passed, depth, false);
        stat.merge(pass_stat);
        if window != (alpha, beta) && (res <= window.0 || res >= window.1) {
            let (res2, _, pass_stat) = searcher.search(board, (alpha, beta), passed, depth, false);
            stat.merge(pass_stat);
            res = res2;
        }
        value = Some(res);
    }
    searcher.solve_obj().eval_leaf = false;
    searcher.solve_obj().selective = None;
    (stat, value)
}

// 見積もり estimate の周りに絞った、完全読みのルートの窓（両端は含まない）。
// 最終スコアは必ず偶数なので、estimate が奇数のときに ±1 の窓を使うと必ず外れる。そこで ±2 にして、両隣の偶数を窓に入れる
fn aspiration_window(estimate: i8) -> (i8, i8) {
    let width = if estimate % 2 == 0 { 1 } else { 2 };
    (estimate - width, estimate + width)
}

// 見積もり estimate の周りの窓で完全読みをして、外れたら残りの側を探索し直す
fn solve_aspiration<Eval: Evaluator>(
    searcher: &mut impl RootSearch<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    estimate: i8,
) -> (i8, Option<Hand>, SolveStat) {
    let (low, high) = aspiration_window(estimate);
    if low <= alpha || beta <= high {
        return searcher.search(board, (alpha, beta), passed, depth, true);
    }
    let (res, best, mut stat) = searcher.search(board, (low, high), passed, depth, true);
    // 窓の中か、呼び出し側の窓の外だと分かったら、探索し直さなくてよい
    if (low < res && res < high) || res <= alpha || beta <= res {
        return (res, best, stat);
    }
    // res は、下に外れたら値の上界、上に外れたら下界。res そのものが値のこともあるので、窓に含める
    let window = if res <= low {
        (alpha, res + 1)
    } else {
        (res - 1, beta)
    };
    let (res2, best2, stat2) = searcher.search(board, window, passed, depth, true);
    stat.merge(stat2);
    // 上に外れて値が変わらなければ、1回目の手がその値以上だと証明できている。
    // 2回目は、置換表の下界で窓が狭まって、どの手も alpha を超えないまま終わることがある
    let best = if res >= high && res2 == res {
        best.or(best2)
    } else {
        best2
    };
    (res2, best, stat)
}

// 事前パスを重ねてから完全読みをする
fn solve_sequence<Eval: Evaluator>(
    searcher: &mut impl RootSearch<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
) -> (i8, Option<Hand>, SolveStat) {
    let (pre_stat, estimate) = selective_pre_passes(searcher, board, (alpha, beta), passed, depth);
    let (res, best, mut stat) = match estimate {
        Some(estimate) if searcher.solve_obj().params.aspiration => {
            solve_aspiration(searcher, board, (alpha, beta), passed, depth, estimate)
        }
        _ => searcher.search(board, (alpha, beta), passed, depth, true),
    };
    stat.merge(pre_stat);
    (res, best, stat)
}

fn solve_parallel<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (i8, Option<Hand>, SolveStat) {
    if solve_obj.params.parallel_algorithm == ParallelAlgorithm::Ybwc {
        // 事前パスから完全読みまでを、スレッドを1回動かすあいだに続けて行う。
        // 探索のたびに全スレッドを起こして止めると、そのたびに起こす時間と止まるのを待つ時間がかかる
        return ybwc_batch(solve_obj, num_threads, 1, |_, searcher| {
            solve_sequence(searcher, board, (alpha, beta), passed, depth)
        })
        .pop()
        .unwrap();
    }
    let mut searcher = Standalone {
        solve_obj,
        num_threads,
    };
    solve_sequence(&mut searcher, board, (alpha, beta), passed, depth)
}

/// solve_batch が返す、局面1つの結果
pub struct BatchResult {
    pub score: i8,
    pub best: Option<Hand>,
    pub stat: SolveStat,
    /// この局面を解き始めてから解き終わるまでの時間（ほかの局面と並行に解くので、合計は全体の時間にならない）
    pub elapsed: Duration,
}

/// 局面をまとめて完全読みする。結果は boards と同じ順。
/// 各スレッドがまだ始まっていない局面を1つずつ受け持ち、局面が尽きたら、解き終わっていない局面を手伝う（YBWC）。
/// 1つの局面を全スレッドで探索する（solve を順に呼ぶ）より、先走りの探索と待ち時間が少ない分だけ速い。
/// parallel_algorithm によらず YBWC を使う
pub fn solve_batch<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    boards: &[Board],
    num_threads: Option<usize>,
) -> Vec<BatchResult> {
    // 置換表の世代は局面ごとに変える（無関係な局面の古いエントリを追い出せるように）
    let base_generation = solve_obj.cache_generation;
    solve_obj.cache_generation = base_generation.wrapping_add(boards.len() as u32);
    let last_generation = solve_obj.cache_generation;
    let results = ybwc_batch(solve_obj, num_threads, boards.len(), |index, searcher| {
        let start = Instant::now();
        searcher.solve_obj().cache_generation = base_generation.wrapping_add(index as u32 + 1);
        let (score, best, stat) = solve_sequence(
            searcher,
            boards[index],
            (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
            false,
            0,
        );
        BatchResult {
            score,
            best,
            stat,
            elapsed: start.elapsed(),
        }
    });
    solve_obj.cache_generation = last_generation;
    results
}

// num_threads: number of searching threads, use number of cpus when None
pub fn solve_with_move<Eval: Evaluator>(
    board: Board,
    solve_obj: &mut SolveObj<Eval>,
    _sub_solver: &Arc<SubSolver>,
    num_threads: Option<usize>,
) -> Hand {
    if let Some(best) = solve_parallel(
        solve_obj,
        board,
        (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
        false,
        0,
        num_threads,
    )
    .1
    {
        return best;
    }
    let mut best_pos = None;
    let mut result = -65;
    for pos in board.mobility() {
        let next = board.play(pos).unwrap();
        let res = -solve_parallel(
            solve_obj,
            next,
            (-(BOARD_SIZE as i8), -result),
            false,
            0,
            num_threads,
        )
        .0;
        if res > result {
            result = res;
            best_pos = Some(pos);
        }
    }
    if let Some(pos) = best_pos {
        Hand::Play(pos)
    } else {
        Hand::Pass
    }
}

/// 中盤探索で選んだ手を、締め切りまでの勝敗読み（勝ち・引き分け・負けだけを読む完全読み）で確かめる。
/// `best` は中盤探索の最善手。最善手、残りの手を評価値の良い順に、勝敗読みして、勝敗が最も良いと分かった手を返す（同じなら前の手）。
/// 勝ちと分かった手があればすぐに返す。締め切りを過ぎたら、それまでに分かった最も良い手を返す
/// （先頭の手が読み切れなかったときは先頭の手）。返り値は選んだ手と、読み切れた手の数
pub fn verify_move_with_wld<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    best: Hand,
    deadline: Instant,
    num_threads: Option<usize>,
) -> (Hand, usize) {
    let mut solved = 0;
    let mut others: Vec<(i16, Hand)> = board
        .next_iter()
        .filter(|&(_, hand)| hand != best)
        .map(|(next, hand)| (solve_obj.evaluator.eval(next), hand))
        .collect();
    others.sort_by_key(|&(score, _)| score);
    let moves = std::iter::once(best).chain(others.into_iter().map(|(_, hand)| hand));
    let mut best_hand = best;
    // 最善手の勝敗（1: 勝ち、0: 引き分け、-1: 負け、None: 不明）
    let mut best_class: Option<i8> = None;
    solve_obj.deadline = Some(deadline);
    for hand in moves {
        let Some(next) = board.play_hand(hand) else {
            continue;
        };
        // 勝ち・引き分け・負けを区別できる窓で、子局面を読む
        let (res, _) = simplified_abdada_checked(solve_obj, next, (-1, 1), false, 0, num_threads);
        let Some((child, _)) = res else {
            break;
        };
        solved += 1;
        let class = (-child).signum();
        if best_class.is_none_or(|c| class > c) {
            best_hand = hand;
            best_class = Some(class);
        }
        if best_class == Some(1) {
            break;
        }
    }
    solve_obj.deadline = None;
    (best_hand, solved)
}

// 並べ替えの置換表に入れる手の数の上限（これより手が多い局面は入れない）
const ORDERING_CACHE_MOVES: usize = 26;
// 並べ替えの置換表のエントリ数（1 エントリ 48 バイト）。4 倍にしても 4 分の 1 にしても時間は変わらない
const ORDERING_CACHE_SIZE: usize = 1 << 16;

#[derive(Clone, Copy)]
struct OrderingEntry {
    board: Board,
    estimate: i16,
    len: u8,
    hands: [u8; ORDERING_CACHE_MOVES],
}

/// 並べ替えの結果（手の順序と局面の評価値）の置換表。並べ替えは局面だけで決まるので、
/// 事前パスと完全読みで同じ局面に来たとき、評価値探索をやり直さずに済む。
/// 的中するのは並べ替えの 1 割弱だが、ルートに近い（評価値探索が深くて高い）局面が多い。
/// スレッドで共有する。1 エントリずつ排他し、同じ場所に来た局面は常に上書きする
pub struct OrderingCache {
    entries: Box<[parking_lot::Mutex<OrderingEntry>]>,
}

impl OrderingCache {
    pub fn new(size: usize) -> Self {
        let empty = OrderingEntry {
            board: Board {
                player: !0,
                opponent: !0,
            },
            estimate: 0,
            len: 0,
            hands: [0; ORDERING_CACHE_MOVES],
        };
        Self {
            entries: (0..size).map(|_| parking_lot::Mutex::new(empty)).collect(),
        }
    }

    fn index(&self, board: Board) -> usize {
        let mut x = board.player.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ board.opponent;
        x ^= x >> 32;
        x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        x ^= x >> 32;
        x as usize % self.entries.len()
    }

    fn get(&self, board: Board) -> Option<(ArrayVec<(Hand, Board), MAX_NEXT_COUNT>, i16)> {
        let entry = *self.entries[self.index(board)].lock();
        if entry.board != board {
            return None;
        }
        let mut result = ArrayVec::new();
        for &pos in &entry.hands[..entry.len as usize] {
            result.push((Hand::Play(pos as usize), board.play(pos as usize)?));
        }
        Some((result, entry.estimate))
    }

    fn put(&self, board: Board, result: &[(Hand, Board)], estimate: i16) {
        if result.len() > ORDERING_CACHE_MOVES {
            return;
        }
        let mut hands = [0; ORDERING_CACHE_MOVES];
        for (slot, &(hand, _)) in hands.iter_mut().zip(result) {
            let Hand::Play(pos) = hand else {
                return;
            };
            *slot = pos as u8;
        }
        *self.entries[self.index(board)].lock() = OrderingEntry {
            board,
            estimate,
            len: result.len() as u8,
            hands,
        };
    }
}
