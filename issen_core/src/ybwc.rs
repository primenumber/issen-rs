#[cfg(test)]
mod test;
use crate::bits::*;
use crate::board::*;
use crate::endgame::*;
use crate::eval::*;
use crate::hand::*;
use crate::search::*;
use arrayvec::ArrayVec;
use crossbeam_utils::CachePadded;
use parking_lot::{Mutex, MutexGuard};
use std::cmp::max;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

// Young Brothers Wait Concept による並列探索。
// 局面の長男（最初の手）を探索し終えたら、残りの手を分割点（SplitPoint）として公開し、
// 仕事の無いスレッドがそこから手を1つずつ取って探索する。
// 分割点の持ち主は、残りの手が無くなったら、手伝っているスレッドが終わるまで
// 自分の分割点の下にある分割点だけを手伝う（helpful master）。
// カットが見つかったら分割点に印を付け、その下を探索しているスレッドは
// 並列部分の局面に入るときに祖先の印を見て打ち切る（逐次探索 solve_inner の途中では打ち切らない）。
//
// 待つときに眠ると、起きてから CPU を取り戻すまでの遅れが大きい（ほかのプロセスが動いているマシンでは
// 数ミリ秒）ので、ロックはスピンで取り、仕事を待つときもしばらくスピンしてから眠る。

// 探索木の中での局面の種類の予想（Knuth の分類）
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NodeType {
    Pv,
    // どれかの手でカットされる見込み
    Cut,
    // 全部の手を探索する見込み
    All,
}

impl NodeType {
    fn eldest_child(self) -> NodeType {
        match self {
            NodeType::Pv => NodeType::Pv,
            NodeType::Cut => NodeType::All,
            NodeType::All => NodeType::Cut,
        }
    }
}

struct SplitState {
    // まだ配っていない手（moves の添字のビット集合）。添字の小さい手から配る
    remaining: u32,
    alpha: i8,
    res: i8,
    best: Option<Hand>,
    // この分割点の手を探索中のスレッド数（持ち主を含む）
    running: usize,
    cut: bool,
    // 持ち主の置き場の avail に数えられているか
    counted: bool,
    // カットせずに終わった手の数（分割の前に探索した長男は数えない）
    done: usize,
    // 長男と並行に見積もりの窓で探索して、見積もりを上回った手。長男の結果が出てから探索し直す
    redo: u32,
    // 置き場から取り下げた。このあと手を戻してはいけない
    dead: bool,
}

struct SplitPoint {
    parent: Option<Arc<SplitPoint>>,
    moves: ArrayVec<(Hand, Board), MAX_NEXT_COUNT>,
    beta: i8,
    depth: i8,
    // 持ち主のスレッド番号
    owner: usize,
    // 分割点の手がこの数だけ（カットせずに）終わったら開く
    wait: usize,
    // state.cut の写し。ロックを取らずに読む
    cut: AtomicBool,
    // 配る手がもう無い（手が尽きたか、カットされた）ことの目印。ロックを取らずに読む
    exhausted: AtomicBool,
    // 閉じている（false の）分割点の手は、ほかに手伝える分割点が無いスレッドだけが取る。
    // カットされそうな局面の弟を先走って探索すると、無駄になりやすいため
    open: AtomicBool,
    // 長男を探索中で、弟の手を値の見積もりの窓で先に探索している（PV の局面だけ）。
    // 書き換えは state のロックを持って行う
    speculative: AtomicBool,
    state: Mutex<SplitState>,
}

impl SplitPoint {
    // 次の手を取る。戻り値は手の添字と、その時点の alpha
    fn take_move(&self, shared: &Shared) -> Option<(usize, i8)> {
        let mut st = lock_spin(&self.state);
        if st.cut || st.remaining == 0 {
            return None;
        }
        let index = st.remaining.trailing_zeros() as usize;
        st.remaining &= !(1u32 << index);
        if st.remaining == 0 {
            self.exhausted.store(true, Ordering::Relaxed);
            self.uncount(shared, &mut st);
        }
        st.running += 1;
        Some((index, st.alpha))
    }

    // 配る手が無くなったので、持ち主の置き場の avail から外す
    fn uncount(&self, shared: &Shared, st: &mut SplitState) {
        if st.counted {
            st.counted = false;
            shared.slots[self.owner]
                .avail
                .fetch_sub(1, Ordering::Relaxed);
        }
    }

    // 手 bits を、配る手に戻す。戻したら true（呼んだ側がロックを放してから notify する）
    fn requeue(&self, shared: &Shared, st: &mut SplitState, bits: u32) -> bool {
        if bits == 0 || st.cut || st.dead {
            return false;
        }
        st.remaining |= bits;
        self.exhausted.store(false, Ordering::Relaxed);
        if !st.counted {
            st.counted = true;
            shared.slots[self.owner]
                .avail
                .fetch_add(1, Ordering::Relaxed);
        }
        true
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

// ロックが空くまでスピンして待つ。ロックを持つ時間はごく短いので、寝て待つより速い
fn lock_spin<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    loop {
        if let Some(guard) = mutex.try_lock() {
            return guard;
        }
        std::hint::spin_loop();
    }
}

// スレッドごとの、公開している分割点の置き場。分割点は入れ子になるので、スタックとして使う
struct Slot {
    // splits のうち、配る手が残っている分割点の数。0 なら、手を探すスレッドはロックを取らずに読み飛ばす
    // （手を探すスレッドが置き場のロックに触ると、持ち主の公開・取り下げとキャッシュラインを取り合う）
    avail: AtomicUsize,
    splits: Mutex<Vec<Arc<SplitPoint>>>,
}

struct Shared {
    slots: Vec<CachePadded<Slot>>,
    // 寝ている（寝ようとしている）スレッドの番号と、その数の写し
    parked: Mutex<Vec<usize>>,
    nparked: AtomicUsize,
    finished: Arc<AtomicBool>,
    // 分割点の公開と、持ち主を起こす出来事のたびに増える。待っているスレッドが見る
    epoch: AtomicUsize,
    threads: Vec<OnceLock<Thread>>,
    spin: Duration,
    split_all: bool,
    // 閉じている分割点を、開いているものが無いときに手伝う
    help_closed: bool,
    cut_wait: usize,
    all_wait: usize,
}

impl Shared {
    fn unpark(&self, id: usize) {
        if let Some(t) = self.threads[id].get() {
            t.unpark();
        }
    }

    // 待っているスレッドに、状況が変わったことを知らせる
    fn notify(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.nparked.load(Ordering::SeqCst) > 0 {
            let parked = {
                let mut parked = lock_spin(&self.parked);
                self.nparked.store(0, Ordering::SeqCst);
                std::mem::take(&mut *parked)
            };
            for id in parked {
                self.unpark(id);
            }
        }
    }

    // 分割点を公開する
    fn register(&self, me: usize, sp: &Arc<SplitPoint>) {
        {
            let slot = &self.slots[me];
            let mut splits = lock_spin(&slot.splits);
            splits.push(sp.clone());
            let mut st = lock_spin(&sp.state);
            if !st.cut && st.remaining != 0 {
                st.counted = true;
                slot.avail.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.notify();
    }

    fn unregister(&self, me: usize, sp: &Arc<SplitPoint>) {
        let slot = &self.slots[me];
        let mut splits = lock_spin(&slot.splits);
        let top = splits.pop();
        debug_assert!(top.is_some_and(|top| Arc::ptr_eq(&top, sp)));
        let mut st = lock_spin(&sp.state);
        st.dead = true;
        sp.uncount(self, &mut st);
    }

    // 公開されている分割点から手を1つ取る。under を指定したら、その分割点の下にあるものに限る
    fn find_work(&self, under: Option<&Arc<SplitPoint>>) -> Option<(Arc<SplitPoint>, usize, i8)> {
        for _ in 0..4 {
            // ルートに近い分割点ほど部分木が大きく、やりとりが少なくて済む
            let mut chosen: Option<Arc<SplitPoint>> = None;
            let mut chosen_key = (true, i8::MAX);
            for slot in self.slots.iter() {
                if slot.avail.load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let Some(splits) = slot.splits.try_lock() else {
                    continue;
                };
                for sp in splits.iter() {
                    if sp.exhausted.load(Ordering::Relaxed) {
                        continue;
                    }
                    // 閉じている分割点は、開いているものが無いときだけ手伝う
                    let closed = !sp.open.load(Ordering::Relaxed);
                    if closed && !self.help_closed {
                        continue;
                    }
                    let key = (closed, sp.depth);
                    if key >= chosen_key {
                        continue;
                    }
                    if let Some(u) = under
                        && !sp.is_under(u)
                    {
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
        None
    }

    // epoch が変わる（分割点が公開される、手伝いが終わる、など）まで待つ。
    // epoch は、呼び出し側が待つ条件を確かめる前に読んだ値
    fn wait(&self, me: usize, epoch: usize) {
        let start = Instant::now();
        // しばらくはスピンして待つ。寝ると、起きるまでの遅れが大きい
        let mut changed = false;
        loop {
            if self.epoch.load(Ordering::Relaxed) != epoch || self.finished.load(Ordering::Relaxed) {
                changed = true;
                break;
            }
            if start.elapsed() >= self.spin {
                break;
            }
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
        if !changed {
            {
                let mut parked = lock_spin(&self.parked);
                parked.push(me);
                self.nparked.store(parked.len(), Ordering::SeqCst);
            }
            // notify は epoch を増やしてから nparked を見るので、ここで変わっていなければ必ず起こしてもらえる
            if self.epoch.load(Ordering::SeqCst) == epoch && !self.finished.load(Ordering::SeqCst) {
                thread::park();
            }
            let mut parked = lock_spin(&self.parked);
            if let Some(i) = parked.iter().position(|&id| id == me) {
                parked.swap_remove(i);
                self.nparked.store(parked.len(), Ordering::SeqCst);
            }
        }
    }
}

/// 仕事が無かった時間（手を探していた時間と待っていた時間）の合計（ナノ秒、全スレッドの和）と、待った回数。
/// 計測用で、`ffobench` が表示する
pub static WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
pub static WAIT_COUNT: AtomicU64 = AtomicU64::new(0);

struct YBWCContext<'a, Eval: Evaluator> {
    solve_obj: &'a mut SolveObj<Eval>,
    shared: Arc<Shared>,
    id: usize,
    stats: SolveStat,
    wait_nanos: u64,
    wait_count: u64,
}

// 探索が終わったか、祖先の分割点でカットが見つかっていたら true
fn aborted<Eval: Evaluator>(ctx: &YBWCContext<'_, Eval>, mut sp: Option<&Arc<SplitPoint>>) -> bool {
    if ctx.shared.finished.load(Ordering::Relaxed) {
        return true;
    }
    while let Some(s) = sp {
        if s.cut.load(Ordering::Relaxed) {
            return true;
        }
        sp = s.parent.as_ref();
    }
    false
}

// SolveObj::abort_probe 用。arg は &Arc<SplitPoint> のアドレス。その分割点か祖先がカットされていたら true
fn split_point_cut(arg: usize) -> bool {
    let mut sp = Some(unsafe { &*(arg as *const Arc<SplitPoint>) });
    while let Some(s) = sp {
        if s.cut.load(Ordering::Relaxed) {
            return true;
        }
        sp = s.parent.as_ref();
    }
    false
}

// 分割点から取った手を探索して、結果を分割点に反映する。打ち切られたら false
fn run_move<Eval: Evaluator>(ctx: &mut YBWCContext<'_, Eval>, sp: &Arc<SplitPoint>, index: usize, alpha: i8) -> bool {
    let (pos, next) = sp.moves[index];
    let beta = sp.beta;
    let result = (|| {
        let (cres, _) = ybwc_intro(
            ctx,
            Some(sp),
            next,
            (-alpha - 1, -alpha),
            false,
            sp.depth + 1,
            NodeType::Cut,
        )?;
        let mut tmp = -cres;
        if alpha < tmp && tmp < beta && sp.speculative.load(Ordering::Relaxed) {
            // 見積もりを上回った。長男の結果（本当の alpha）が出てから探索し直す
            return Some((tmp, true));
        }
        if alpha < tmp && tmp < beta {
            // ほかのスレッドが alpha を上げていたら、その値から探索し直す
            let lower = max(tmp, lock_spin(&sp.state).alpha);
            if lower < beta {
                let (cres, _) = ybwc_intro(
                    ctx,
                    Some(sp),
                    next,
                    (-beta, -lower),
                    false,
                    sp.depth + 1,
                    NodeType::Pv,
                )?;
                tmp = -cres;
            }
        }
        Some((tmp, false))
    })();
    let mut opened = false;
    let wake_owner = {
        let mut st = lock_spin(&sp.state);
        st.running -= 1;
        if let Some((_, true)) = result {
            // 長男がもう終わっていたら、すぐ配り直す
            if sp.speculative.load(Ordering::Relaxed) {
                st.redo |= 1 << index;
            } else {
                opened = sp.requeue(&ctx.shared, &mut st, 1 << index);
            }
        } else if let Some((tmp, _)) = result
            && !st.cut
        {
            if tmp > st.res {
                st.res = tmp;
                st.best = Some(pos);
                st.alpha = max(st.alpha, tmp);
            }
            if tmp >= beta {
                st.cut = true;
                sp.cut.store(true, Ordering::Relaxed);
                sp.exhausted.store(true, Ordering::Relaxed);
                sp.uncount(&ctx.shared, &mut st);
            } else {
                st.done += 1;
                if st.done >= sp.wait && !sp.open.load(Ordering::Relaxed) {
                    sp.open.store(true, Ordering::Relaxed);
                    opened = true;
                }
            }
        }
        st.cut || (st.running == 0 && st.remaining == 0)
    };
    if opened {
        ctx.shared.notify();
    }
    if wake_owner && sp.owner != ctx.id {
        ctx.shared.epoch.fetch_add(1, Ordering::SeqCst);
        ctx.shared.unpark(sp.owner);
    }
    result.is_some()
}

fn ybwc_body<Eval: Evaluator>(
    ctx: &mut YBWCContext<'_, Eval>,
    parent: Option<&Arc<SplitPoint>>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    node_type: NodeType,
    old_best: Option<Hand>,
    // PV の局面の値の見積もり（前のパスの結果。事前パスでは、無ければ中で評価値から作る）。
    // あれば、弟の手をこの値の窓で長男と並行に探索する
    pv_estimate: Option<i8>,
) -> Option<(i8, Option<Hand>)> {
    if let Some((res, pos)) = etc_cut(&ctx.solve_obj, board, beta) {
        return Some((res, Some(pos)));
    }
    let (v, estimate) = move_ordering_impl(&mut ctx.solve_obj, board, old_best);
    if let Some(estimate) = estimate
        && let Some(res) = selective_cut(&ctx.solve_obj, estimate, (alpha, beta))
    {
        return Some((res, Some(v[0].0)));
    }
    // 事前パスで前のパスの値が無い局面（最初のパスなど）は、並べ替えで得た評価値を見積もりにする。
    // 事前パスの null window 探索は評価値が窓から離れていればすぐ打ち切られるので、見積もりが外れても安い
    let pv_estimate = match (pv_estimate, estimate) {
        (None, Some(estimate))
            if node_type == NodeType::Pv && ctx.solve_obj.params.ybwc_pv_split && ctx.solve_obj.selective.is_some() =>
        {
            let scale = ctx.solve_obj.evaluator.score_scale() as i32;
            Some((estimate as i32).div_euclid(scale).clamp(-63, 63) as i8)
        }
        (pv_estimate, _) => pv_estimate,
    };
    if v.is_empty() {
        if passed {
            return Some((board.score(), Some(Hand::Pass)));
        }
        let (child_res, _) = ybwc_intro(
            ctx,
            parent,
            board.pass_unchecked(),
            (-beta, -alpha),
            true,
            depth,
            node_type.eldest_child(),
        )?;
        return Some((-child_res, Some(Hand::Pass)));
    }
    let owner = ctx.id;
    let new_split = |moves: ArrayVec<(Hand, Board), MAX_NEXT_COUNT>,
                     start: usize,
                     alpha: i8,
                     res: i8,
                     best: Option<Hand>,
                     wait: usize,
                     speculative: bool| {
        let len = moves.len();
        Arc::new(SplitPoint {
            parent: parent.cloned(),
            moves,
            beta,
            depth,
            owner,
            cut: AtomicBool::new(false),
            exhausted: AtomicBool::new(false),
            wait,
            open: AtomicBool::new(wait == 0),
            speculative: AtomicBool::new(speculative),
            state: Mutex::new(SplitState {
                remaining: ((1u64 << len) - 1) as u32 & !((1u32 << start) - 1),
                alpha,
                res,
                best,
                running: 0,
                cut: false,
                counted: false,
                done: 0,
                redo: 0,
                dead: false,
            }),
        })
    };
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    let mut start = 0;
    let mut v = v;
    let mut split: Option<Arc<SplitPoint>> = None;
    if let Some(estimate) = pv_estimate
        && node_type == NodeType::Pv
        && alpha < estimate
        && estimate < beta
        && v.len() >= 2
    {
        // PV の局面: 長男を待つあいだ仕事が無いスレッドのために、弟の手を見積もりの窓 (estimate, estimate + 1) で
        // 先に配る。長男の値が見積もり以上なら、見積もり以下と分かった弟はそのまま使える。
        // 見積もりを上回った弟は、長男の値が出てから探索し直す
        let (pos, next) = v[0];
        let sp = new_split(v.clone(), 1, estimate, res, None, 0, true);
        ctx.shared.register(ctx.id, &sp);
        let eldest = ybwc_intro(
            ctx,
            Some(&sp),
            next,
            (-beta, -alpha),
            false,
            depth + 1,
            NodeType::Pv,
        );
        let mut requeued = false;
        let keep = {
            let mut st = lock_spin(&sp.state);
            sp.speculative.store(false, Ordering::Relaxed);
            match eldest {
                // 弟がカットした（長男の探索はそれで打ち切られた）か、祖先で打ち切られた
                None => true,
                Some((cres, _)) if st.cut || -cres >= estimate => {
                    let eldest_res = -cres;
                    if !st.cut {
                        // ここまでに終わった弟は、見積もり以下と分かっただけ（その値は上界）なので、
                        // 値が並んでも最善手は長男にする
                        if eldest_res >= st.res {
                            st.res = eldest_res;
                            st.best = Some(pos);
                        }
                        st.alpha = max(st.alpha, eldest_res);
                        if eldest_res >= beta {
                            st.cut = true;
                            sp.cut.store(true, Ordering::Relaxed);
                            sp.exhausted.store(true, Ordering::Relaxed);
                            sp.uncount(&ctx.shared, &mut st);
                        } else {
                            let redo = std::mem::take(&mut st.redo);
                            requeued = sp.requeue(&ctx.shared, &mut st, redo);
                        }
                    }
                    true
                }
                Some((cres, _)) => {
                    // 見積もりが高すぎた。見積もりの窓での結果は使えないので、この分割点は捨てて、
                    // 長男の値からふつうに分割し直す（弟の探索結果は置換表に残っている）
                    st.cut = true;
                    sp.cut.store(true, Ordering::Relaxed);
                    sp.exhausted.store(true, Ordering::Relaxed);
                    res = -cres;
                    best = Some(pos);
                    start = 1;
                    false
                }
            }
        };
        if requeued {
            ctx.shared.notify();
        }
        if keep {
            split = Some(sp);
        } else {
            ctx.shared.unregister(ctx.id, &sp);
        }
    } else if !(ctx.shared.split_all && node_type == NodeType::All && beta as i16 - alpha as i16 == 1) {
        // 全部の手を探索する見込みの局面は、長男の結果を待たずに分割する。それ以外は長男を自分で探索する
        let (pos, next) = v[0];
        let (cres, _) = ybwc_intro(
            ctx,
            parent,
            next,
            (-beta, -alpha),
            false,
            depth + 1,
            node_type.eldest_child(),
        )?;
        res = -cres;
        if res >= beta || v.len() == 1 {
            return Some((res, Some(pos)));
        }
        best = Some(pos);
        start = 1;
    }
    let sp = match split {
        Some(sp) => sp,
        None => {
            let wait = if start == 0 {
                ctx.shared.all_wait
            } else if node_type == NodeType::Cut {
                ctx.shared.cut_wait
            } else {
                0
            };
            let sp = new_split(
                std::mem::take(&mut v),
                start,
                max(alpha, res),
                res,
                best,
                wait,
                false,
            );
            // 公開は自分の置き場に積むだけで軽いので、仕事を待っているスレッドがいなくても公開しておく
            // （待っているスレッドがいるときだけ公開すると、公開が遅れて待ち時間が増える）
            ctx.shared.register(ctx.id, &sp);
            sp
        }
    };
    loop {
        let Some((index, a)) = sp.take_move(&ctx.shared) else {
            break;
        };
        if !run_move(ctx, &sp, index, a) {
            break;
        }
    }
    // 手伝っているスレッドが終わるまで、この分割点の下の仕事を手伝う
    loop {
        let epoch = ctx.shared.epoch.load(Ordering::SeqCst);
        {
            let st = lock_spin(&sp.state);
            if st.cut || (st.running == 0 && st.remaining == 0) {
                break;
            }
        }
        if aborted(ctx, parent) {
            break;
        }
        let idle_start = Instant::now();
        let work = ctx.shared.find_work(Some(&sp));
        if work.is_none() {
            ctx.shared.wait(ctx.id, epoch);
            ctx.wait_count += 1;
        }
        ctx.wait_nanos += idle_start.elapsed().as_nanos() as u64;
        if let Some((sp2, index, a)) = work {
            run_move(ctx, &sp2, index, a);
        }
    }
    ctx.shared.unregister(ctx.id, &sp);
    if aborted(ctx, parent) {
        return None;
    }
    let st = lock_spin(&sp.state);
    Some((st.res, st.best))
}

fn ybwc_intro<Eval: Evaluator>(
    ctx: &mut YBWCContext<'_, Eval>,
    parent: Option<&Arc<SplitPoint>>,
    board: Board,
    (mut alpha, mut beta): (i8, i8),
    passed: bool,
    depth: i8,
    node_type: NodeType,
) -> Option<(i8, Option<Hand>)> {
    let rem = popcnt(board.empty());
    if depth >= ctx.solve_obj.params.parallel_depth_limit || rem < ctx.solve_obj.params.parallel_empties_limit {
        // 逐次探索の途中でも、祖先の分割点がカットされたら打ち切る。
        // parent はこの呼び出しのあいだ生きているので、アドレスで渡す
        ctx.solve_obj.abort_probe = parent.map(|parent| {
            (
                parent as *const Arc<SplitPoint> as usize,
                split_point_cut as fn(usize) -> bool,
            )
        });
        let (res, stat) = solve_inner(&mut ctx.solve_obj, board, (alpha, beta), passed);
        ctx.solve_obj.abort_probe = None;
        ctx.stats.merge(stat);
        ctx.solve_obj.local_cache_generation += 1;
        if ctx.solve_obj.stopped {
            // 探索全体が終わったのなら、次に check_stop が立て直す
            ctx.solve_obj.stopped = false;
            return None;
        }
        return Some((res, None));
    }
    if aborted(ctx, parent) {
        return None;
    }
    ctx.stats.merge(SolveStat::one());
    match stability_cut(board, (alpha, beta)) {
        CutType::NoCut => (),
        CutType::MoreThanBeta(v) => return Some((v, None)),
        CutType::LessThanAlpha(v) => return Some((v, None)),
    }
    let (lower, upper, old_best) = match lookup_upper(&mut ctx.solve_obj, board, (&mut alpha, &mut beta)) {
        CacheLookupResult::Cut(v) => return Some((v, None)),
        CacheLookupResult::NoCut(l, u, b) => (l, u, b),
    };
    let pv_estimate =
        if node_type == NodeType::Pv && ctx.solve_obj.params.ybwc_pv_split {
            hint_value(&ctx.solve_obj, board)
        } else {
            None
        };
    let (res, best) = ybwc_body(
        ctx,
        parent,
        board,
        (alpha, beta),
        passed,
        depth,
        node_type,
        old_best,
        pv_estimate,
    )?;
    if rem >= ctx.solve_obj.params.res_cache_limit {
        update_upper(
            &ctx.solve_obj,
            board,
            res,
            best,
            (alpha, beta),
            (lower, upper),
        );
    }
    Some((res, best))
}

fn helper_loop<Eval: Evaluator>(ctx: &mut YBWCContext<'_, Eval>) {
    while !ctx.shared.finished.load(Ordering::SeqCst) {
        let epoch = ctx.shared.epoch.load(Ordering::SeqCst);
        let idle_start = Instant::now();
        let found = ctx.shared.find_work(None);
        if found.is_none() {
            ctx.shared.wait(ctx.id, epoch);
            ctx.wait_count += 1;
        }
        ctx.wait_nanos += idle_start.elapsed().as_nanos() as u64;
        if let Some((sp, index, alpha)) = found {
            let mut work = Some((index, alpha));
            while let Some((index, alpha)) = work {
                if !run_move(ctx, &sp, index, alpha) {
                    break;
                }
                work = sp.take_move(&ctx.shared);
            }
        }
    }
}

pub fn ybwc<Eval: Evaluator>(
    solve_obj: &mut SolveObj<Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    num_threads: Option<usize>,
) -> (i8, Option<Hand>, SolveStat) {
    let num_threads = num_threads.unwrap_or(num_cpus::get());
    let shared = Arc::new(Shared {
        slots: (0..num_threads)
            .map(|_| {
                CachePadded::new(Slot {
                    avail: AtomicUsize::new(0),
                    splits: Mutex::new(Vec::new()),
                })
            })
            .collect(),
        parked: Mutex::new(Vec::new()),
        nparked: AtomicUsize::new(0),
        finished: Arc::new(AtomicBool::new(false)),
        epoch: AtomicUsize::new(0),
        threads: (0..num_threads).map(|_| OnceLock::new()).collect(),
        spin: Duration::from_micros(solve_obj.params.ybwc_spin_us),
        split_all: solve_obj.params.ybwc_split_all,
        help_closed: solve_obj.params.ybwc_help_closed,
        cut_wait: solve_obj.params.ybwc_cut_wait,
        all_wait: solve_obj.params.ybwc_all_wait,
    });
    let results = solve_obj.run_workers(num_threads, |id, solve_obj| {
        shared.threads[id].set(thread::current()).unwrap();
        // 探索が終わったら、ほかのスレッドが逐次探索の途中でも打ち切れるようにする
        // （ルートを探索するスレッド 0 は、自分が終わるまで finished を立てないので打ち切られない）
        solve_obj.stop = Some(shared.finished.clone());
        solve_obj.stopped = false;
        let mut ctx = YBWCContext {
            solve_obj,
            shared: shared.clone(),
            id,
            stats: SolveStat::zero(),
            wait_nanos: 0,
            wait_count: 0,
        };
        let res = if id == 0 {
            let node_type = if beta as i16 - alpha as i16 > 1 {
                NodeType::Pv
            } else {
                NodeType::Cut
            };
            let res = ybwc_intro(
                &mut ctx,
                None,
                board,
                (alpha, beta),
                passed,
                depth,
                node_type,
            );
            ctx.shared.finished.store(true, Ordering::SeqCst);
            ctx.shared.epoch.fetch_add(1, Ordering::SeqCst);
            for i in 0..ctx.shared.threads.len() {
                ctx.shared.unpark(i);
            }
            res
        } else {
            helper_loop(&mut ctx);
            None
        };
        WAIT_NANOS.fetch_add(ctx.wait_nanos, Ordering::Relaxed);
        WAIT_COUNT.fetch_add(ctx.wait_count, Ordering::Relaxed);
        ctx.solve_obj.stop = None;
        ctx.solve_obj.stopped = false;
        (res, ctx.stats)
    });
    let mut stat = SolveStat::zero();
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    for (tres, tstat) in results {
        stat.merge(tstat);
        if let Some((tscore, tbest)) = tres {
            res = tscore;
            best = tbest;
        }
    }
    (res, best, stat)
}
