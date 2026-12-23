// 中盤探索の YBWC（Young Brothers Wait Concept）による並列化。
//
// 完全読みの YBWC（ybwc.rs）と同じ仕組みで、長男を読み終えた局面の残りの手を分割点（SplitPoint）として
// 公開し、仕事の無いスレッドがそこから手を取って読む。違いは次のとおり。
// - スレッドは組（Team）に分かれ、分割点は組の中だけで共有する。組が複数あるときは、それぞれの組が
//   lazy SMP のワーカーとして反復深化を行い、組の間では置換表だけを共有する（ハイブリッド）。
// - ルートに近い分割点の代わりに、残り深さの大きい分割点から手伝う。
// - 時間切れでも探索を打ち切る。打ち切られた手がある分割点は failed にして、持ち主も None を返す。
//
// 分割するかどうかは think_impl と search_root が決め、手ごとの読む深さは逐次探索と同じ late_move で決める。
use super::*;
use crossbeam_utils::CachePadded;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::thread::Thread;

pub(super) const MAX_MOVES: usize = 32;

// 打ち切りの印を確かめる最小の深さ（手数）。これより浅い部分木はすぐ終わるので最後まで読む
const ABORT_CHECK_MIN_DEPTH: i32 = 5;

/// 組の中で仕事が無かった時間の合計（ナノ秒、全スレッドの和）。計測用で、`midgame-speed` が表示する
pub static MIDGAME_IDLE_NANOS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub(super) struct SplitMove {
    pub(super) board: Board,
    pub(super) eval_score: i16,
}

#[derive(Clone, Copy)]
pub(super) enum SplitKind {
    // ルート。どの手も浅くせずに読む
    Root,
    Inner { pv_node: bool, cut_node: bool },
}

/// 分割する局面の探索の途中経過
#[derive(Clone, Copy)]
pub(super) struct SplitArgs {
    pub(super) kind: SplitKind,
    pub(super) alpha: i16,
    pub(super) beta: i16,
    pub(super) depth: i32,
    // ここまでに読んだ手の値（長男を読む前なら評価値の下限）
    pub(super) res: i16,
    // 配る最初の手の添字。1 なら長男は読み終えている。0 なら長男も配る（null window の局面だけ）
    pub(super) start: usize,
    // 分割点の手がこの数だけ（カットせずに）終わるまでは、ほかに仕事が無いスレッドだけが手伝う
    pub(super) wait: usize,
}

pub(super) struct SplitResult {
    pub(super) res: i16,
    // 最善手の添字
    pub(super) best: usize,
    // false なら、時間切れか祖先のカットで打ち切られた（res と best は、そこまでに分かった分）
    pub(super) complete: bool,
    // 読み終えた手の値（長男の分は無い）
    pub(super) scores: [Option<i16>; MAX_MOVES],
}

#[derive(Clone, Copy)]
enum MoveResult {
    Searched(i16),
    // 読まずに枝刈りした手の値（α 以下）。最善手にはしない
    Pruned(i16),
    Skipped,
}

struct SplitState {
    // まだ配っていない手（添字のビット集合）
    remaining: u32,
    alpha: i16,
    res: i16,
    best: usize,
    // この分割点の手を読んでいるスレッドの数（持ち主を含む）
    running: usize,
    // カットせずに終わった手の数
    done: usize,
    // もう手を読む必要が無い（カットされたか、打ち切られた）
    cut: bool,
    // 打ち切られた手がある
    failed: bool,
    // 持ち主の置き場の avail に数えられているか
    counted: bool,
    scores: [Option<i16>; MAX_MOVES],
}

pub(super) struct SplitPoint {
    parent: Option<Arc<SplitPoint>>,
    moves: ArrayVec<SplitMove, MAX_MOVES>,
    args: SplitArgs,
    owner: usize,
    // state.cut の写し。ロックを取らずに読む
    cut: AtomicBool,
    // 配る手がもう無いことの目印
    exhausted: AtomicBool,
    open: AtomicBool,
    state: Mutex<SplitState>,
}

impl SplitPoint {
    fn take_move(&self, team: &Team) -> Option<(usize, i16)> {
        let mut st = self.state.lock();
        if st.cut || st.remaining == 0 {
            return None;
        }
        let index = st.remaining.trailing_zeros() as usize;
        st.remaining &= st.remaining - 1;
        if st.remaining == 0 {
            self.close(team, &mut st);
        }
        st.running += 1;
        Some((index, st.alpha))
    }

    // 配る手が無くなった
    fn close(&self, team: &Team, st: &mut SplitState) {
        self.exhausted.store(true, Ordering::Relaxed);
        if st.counted {
            st.counted = false;
            team.slots[self.owner].avail.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn set_cut(&self, team: &Team, st: &mut SplitState) {
        st.cut = true;
        self.cut.store(true, Ordering::Relaxed);
        self.close(team, st);
    }

    fn is_under(self: &Arc<Self>, ancestor: &Arc<SplitPoint>) -> bool {
        let mut cur = self;
        loop {
            if Arc::ptr_eq(cur, ancestor) {
                return true;
            }
            match &cur.parent {
                Some(p) => cur = p,
                None => return false,
            }
        }
    }
}

// この分割点か祖先がカットされているか
fn any_cut(mut sp: Option<&Arc<SplitPoint>>) -> bool {
    while let Some(s) = sp {
        if s.cut.load(Ordering::Relaxed) {
            return true;
        }
        sp = s.parent.as_ref();
    }
    false
}

// スレッドごとの、公開している分割点の置き場。分割点は入れ子になるので、スタックとして使う
struct Slot {
    // 配る手が残っている分割点の数。0 なら、ロックを取らずに読み飛ばす
    avail: AtomicUsize,
    splits: Mutex<Vec<Arc<SplitPoint>>>,
}

/// 分割点を共有するスレッドの組
pub(super) struct Team {
    slots: Vec<CachePadded<Slot>>,
    threads: Vec<OnceLock<Thread>>,
    // 寝ている（寝ようとしている）スレッドの番号と、その数の写し。
    // 自分の分割点の終わりを待っている持ち主は、その分割点も入れる（その下の手しか手伝えない）
    parked: Mutex<Vec<(usize, Option<Arc<SplitPoint>>)>>,
    nparked: AtomicUsize,
    // 分割点の公開と、持ち主を起こす出来事のたびに増える
    epoch: AtomicUsize,
    // 組の番号 0 のスレッドが反復深化を終えた
    finished: AtomicBool,
    // 全部の組に共通の、探索を終える合図
    stop: Arc<AtomicBool>,
}

impl Team {
    pub(super) fn new(size: usize, stop: Arc<AtomicBool>) -> Arc<Team> {
        Arc::new(Team {
            slots: (0..size)
                .map(|_| {
                    CachePadded::new(Slot {
                        avail: AtomicUsize::new(0),
                        splits: Mutex::new(Vec::new()),
                    })
                })
                .collect(),
            threads: (0..size).map(|_| OnceLock::new()).collect(),
            parked: Mutex::new(Vec::new()),
            nparked: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            stop,
        })
    }

    fn unpark(&self, id: usize) {
        if let Some(t) = self.threads[id].get() {
            t.unpark();
        }
    }

    // 分割点 sp の手が配れるようになったので、手伝えるスレッドを多くても count 個だけ起こす。
    // 全員を起こすと、部分木が小さいときに、起こす手間のほうが探索より高くつく。
    // 起きたスレッドがほかの手を取ることもあるが、残った手は持ち主が自分で読む
    fn notify(&self, sp: &Arc<SplitPoint>, count: usize) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.nparked.load(Ordering::SeqCst) == 0 {
            return;
        }
        let mut wake = ArrayVec::<usize, MAX_MOVES>::new();
        {
            let mut parked = self.parked.lock();
            let mut i = parked.len();
            while i > 0 && wake.len() < count.min(MAX_MOVES) {
                i -= 1;
                if parked[i].1.as_ref().is_none_or(|under| sp.is_under(under)) {
                    wake.push(parked.swap_remove(i).0);
                }
            }
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
        for id in wake {
            self.unpark(id);
        }
    }

    /// 組の番号 0 のスレッドが探索を終えたときに呼ぶ
    pub(super) fn finish(&self) {
        self.finished.store(true, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        for id in 0..self.threads.len() {
            self.unpark(id);
        }
    }

    // epoch が変わるまで眠って待つ。epoch は、待つ条件を確かめる前に読んだ値。理由なく戻ることもある
    fn wait(&self, me: usize, epoch: usize, under: Option<&Arc<SplitPoint>>) {
        {
            let mut parked = self.parked.lock();
            parked.push((me, under.cloned()));
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
        // notify は epoch を増やしてから nparked を見るので、ここで変わっていなければ必ず起こしてもらえる
        if self.epoch.load(Ordering::SeqCst) == epoch && !self.finished.load(Ordering::SeqCst) {
            thread::park();
        }
        let mut parked = self.parked.lock();
        if let Some(i) = parked.iter().position(|p| p.0 == me) {
            parked.swap_remove(i);
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
    }

    fn register(&self, me: usize, sp: &Arc<SplitPoint>) {
        let slot = &self.slots[me];
        slot.splits.lock().push(sp.clone());
        let count = {
            let mut st = sp.state.lock();
            if !st.cut && st.remaining != 0 {
                st.counted = true;
                slot.avail.fetch_add(1, Ordering::Relaxed);
            }
            st.remaining.count_ones() as usize
        };
        // 1つは持ち主が自分で読む
        self.notify(sp, count.saturating_sub(1));
    }

    fn unregister(&self, me: usize, sp: &Arc<SplitPoint>) {
        let top = self.slots[me].splits.lock().pop();
        debug_assert!(top.is_some_and(|top| Arc::ptr_eq(&top, sp)));
    }

    // 公開されている分割点から手を1つ取る。under を指定したら、その分割点の下にあるものに限る
    fn find_work(&self, under: Option<&Arc<SplitPoint>>) -> Option<(Arc<SplitPoint>, usize, i16)> {
        loop {
            // 残り深さの大きい分割点ほど部分木が大きく、やりとりが少なくて済む
            let mut chosen: Option<Arc<SplitPoint>> = None;
            let mut chosen_key = (false, i32::MIN);
            for slot in self.slots.iter() {
                if slot.avail.load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let splits = slot.splits.lock();
                for sp in splits.iter() {
                    if sp.exhausted.load(Ordering::Relaxed) {
                        continue;
                    }
                    let key = (sp.open.load(Ordering::Relaxed), sp.args.depth);
                    if chosen.is_some() && key <= chosen_key {
                        continue;
                    }
                    if under.is_some_and(|u| !sp.is_under(u)) {
                        continue;
                    }
                    chosen_key = key;
                    chosen = Some(sp.clone());
                }
            }
            let sp = chosen?;
            if let Some((index, alpha)) = sp.take_move(self) {
                return Some((sp, index, alpha));
            }
        }
    }
}

/// 並列探索に参加しているスレッドの、組の中での立場
#[derive(Clone)]
pub struct ParallelContext {
    pub(super) team: Arc<Team>,
    pub(super) id: usize,
    // 今読んでいる手の分割点
    pub(super) current: Option<Arc<SplitPoint>>,
    // この深さまで読み終えたら、全部のスレッドの探索を終える
    pub(super) target_depth: Option<i32>,
}

impl ParallelContext {
    pub(super) fn can_split(&self) -> bool {
        self.team.slots.len() > 1
    }

    // 読んでいる手の結果がもう要らないか
    pub(super) fn aborted(&self, depth: i32) -> bool {
        depth >= ABORT_CHECK_MIN_DEPTH * DEPTH_SCALE
            && (self.team.stop.load(Ordering::Relaxed)
                || self.team.finished.load(Ordering::Relaxed)
                || any_cut(self.current.as_ref()))
    }

    /// target_depth まで読み終えていたら、全部の組に終わりを知らせて true を返す
    pub(super) fn reached_target(&self, depth: i32) -> bool {
        let reached = self.target_depth.is_some_and(|target| depth >= target);
        if reached {
            self.team.stop.store(true, Ordering::Relaxed);
        }
        reached
    }
}

impl<Eval: Evaluator> Searcher<Eval> {
    /// 残りの手が `moves` 個の、深さ `depth` の局面を分割するか
    pub(super) fn should_split(&self, moves: usize, depth: i32) -> bool {
        self.parallel.as_ref().is_some_and(|p| p.can_split())
            && moves >= 2
            && depth >= self.params.split_min_depth.max(4) * DEPTH_SCALE
    }

    // 分割点の手を1つ読む。打ち切られたら None
    fn search_split_move(&mut self, sp: &SplitPoint, index: usize, alpha: i16) -> Option<MoveResult> {
        let SplitArgs {
            kind, beta, depth, ..
        } = sp.args;
        let m = &sp.moves[index];
        let (next_depth, child_cut) = match kind {
            SplitKind::Root => (depth - DEPTH_SCALE, false),
            // 長男。null window の局面だけなので、子局面は親と逆の種類になる
            SplitKind::Inner { cut_node, .. } if index == 0 => (depth - DEPTH_SCALE, !cut_node),
            SplitKind::Inner { pv_node, cut_node } => {
                match self.late_move(index, m.eval_score, alpha, depth, pv_node, cut_node) {
                    LateMove::Stop => return Some(MoveResult::Skipped),
                    LateMove::Prune(v) => return Some(MoveResult::Pruned(v)),
                    LateMove::Search(next_depth) => (next_depth, pv_node || !cut_node),
                }
            }
        };
        let mut v = -self
            .think_node(m.board, -alpha - 1, -alpha, false, next_depth, child_cut)?
            .0;
        if v > alpha && v < beta {
            // α を上げると分かったので、正確な値を求める前にほかのスレッドへ知らせる
            let lower = {
                let mut st = sp.state.lock();
                if v > st.res {
                    st.res = v;
                    st.best = index;
                }
                st.alpha = st.alpha.max(v);
                st.alpha
            };
            if lower < beta {
                v = v.max(
                    -self
                        .think_node(m.board, -beta, -lower, false, depth - DEPTH_SCALE, false)?
                        .0,
                );
            }
        }
        Some(MoveResult::Searched(v))
    }

    // 分割点から取った手を読んで、結果を分割点に反映する。打ち切られたら false
    fn run_split_move(&mut self, sp: &Arc<SplitPoint>, index: usize, alpha: i16) -> bool {
        let previous = {
            let p = self.parallel.as_mut().unwrap();
            p.current.replace(sp.clone())
        };
        let result = self.search_split_move(sp, index, alpha);
        let p = self.parallel.as_mut().unwrap();
        p.current = previous;
        let team = &p.team;
        let mut opened = 0;
        let wake_owner = {
            let mut st = sp.state.lock();
            st.running -= 1;
            if !st.cut {
                match result {
                    None => {
                        st.failed = true;
                        sp.set_cut(team, &mut st);
                    }
                    Some(value) => {
                        match value {
                            MoveResult::Searched(v) => {
                                st.scores[index] = Some(v);
                                if v > st.res {
                                    st.res = v;
                                    st.best = index;
                                }
                                st.alpha = st.alpha.max(v);
                            }
                            MoveResult::Pruned(v) => st.res = st.res.max(v),
                            MoveResult::Skipped => (),
                        }
                        if st.res >= sp.args.beta {
                            sp.set_cut(team, &mut st);
                        } else {
                            st.done += 1;
                            if st.done >= sp.args.wait && !sp.open.load(Ordering::Relaxed) {
                                sp.open.store(true, Ordering::Relaxed);
                                opened = st.remaining.count_ones() as usize;
                            }
                        }
                    }
                }
            }
            st.cut || (st.running == 0 && st.remaining == 0)
        };
        if opened > 0 {
            team.notify(sp, opened);
        }
        if wake_owner && sp.owner != p.id {
            team.epoch.fetch_add(1, Ordering::SeqCst);
            team.unpark(sp.owner);
        }
        result.is_some()
    }

    /// 局面の手のうち args.start 番目以降を、組のスレッドで分担して読む
    pub(super) fn search_split(&mut self, moves: ArrayVec<SplitMove, MAX_MOVES>, args: SplitArgs) -> SplitResult {
        let p = self.parallel.as_ref().unwrap();
        let team = p.team.clone();
        let me = p.id;
        let parent = p.current.clone();
        let remaining = ((1u64 << moves.len()) - 1) as u32 & !((1u32 << args.start) - 1);
        let sp = Arc::new(SplitPoint {
            parent,
            moves,
            args,
            owner: me,
            cut: AtomicBool::new(false),
            exhausted: AtomicBool::new(false),
            open: AtomicBool::new(args.wait == 0),
            state: Mutex::new(SplitState {
                remaining,
                alpha: args.alpha,
                res: args.res,
                best: 0,
                running: 0,
                done: 0,
                cut: false,
                failed: false,
                counted: false,
                scores: [None; MAX_MOVES],
            }),
        });
        team.register(me, &sp);
        while let Some((index, alpha)) = sp.take_move(&team) {
            if !self.run_split_move(&sp, index, alpha) {
                break;
            }
        }
        // 手伝っているスレッドが終わるまで、この分割点の下の仕事を手伝う
        loop {
            let epoch = team.epoch.load(Ordering::SeqCst);
            {
                let st = sp.state.lock();
                if st.cut || (st.running == 0 && st.remaining == 0) {
                    break;
                }
            }
            let idle_start = Instant::now();
            let work = team.find_work(Some(&sp));
            if work.is_none() {
                team.wait(me, epoch, Some(&sp));
            }
            MIDGAME_IDLE_NANOS.fetch_add(idle_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Some((sp, index, alpha)) = work {
                self.run_split_move(&sp, index, alpha);
            }
        }
        team.unregister(me, &sp);
        let st = sp.state.lock();
        SplitResult {
            res: st.res,
            best: st.best,
            complete: !st.failed,
            scores: st.scores,
        }
    }

    /// 組の番号 1 以上のスレッドの仕事。番号 0 のスレッドが探索を終えるまで、分割点の手を読む
    pub(super) fn help_team(&mut self) {
        let p = self.parallel.as_ref().unwrap();
        let team = p.team.clone();
        let me = p.id;
        while !team.finished.load(Ordering::SeqCst) {
            let epoch = team.epoch.load(Ordering::SeqCst);
            let idle_start = Instant::now();
            let work = team.find_work(None);
            if work.is_none() {
                team.wait(me, epoch, None);
            }
            MIDGAME_IDLE_NANOS.fetch_add(idle_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Some((sp, index, alpha)) = work {
                self.run_split_move(&sp, index, alpha);
            }
        }
    }

    /// 組に入る。どのスレッドも、探索や手伝いを始める前に自分で呼ぶ
    pub(super) fn join_team(&mut self, team: Arc<Team>, id: usize, target_depth: Option<i32>) {
        let _ = team.threads[id].set(thread::current());
        self.parallel = Some(ParallelContext {
            team,
            id,
            current: None,
            target_depth,
        });
    }
}
