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
use parking_lot::Mutex;
use std::cmp::max;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};
use std::time::Instant;

// Young Brothers Wait Concept による並列探索。
// 局面の長男（最初の手）を探索し終えたら、残りの手を分割点（SplitPoint）として公開し、
// 仕事の無いスレッドがそこから手を1つずつ取って探索する。
// 分割点の持ち主は、残りの手が無くなったら、手伝っているスレッドが終わるまで
// 自分の分割点の下にある分割点だけを手伝う（helpful master）。
// カットが見つかったら分割点に印を付け、その下を探索しているスレッドは
// 並列部分の局面に入るときに祖先の印を見て打ち切る（逐次探索 solve_inner の途中では打ち切らない）。
//
// 仕事が無いスレッドは、スピンせずに眠って、分割点の公開などで起こしてもらう。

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
    // null window を上回った手を、窓を開いて探索し直しているスレッドがいる
    pv_busy: bool,
    // pv_busy のあいだに null window を上回った手。開いた窓の探索が終わってから、新しい alpha で配り直す
    deferred: u32,
    // ほかのスレッドが同じ局面を探索中だったので後回しにした手（remaining の部分集合）
    busy: u32,
    // 一度後回しにした手。次に取ったスレッドは、まだ探索中でもそのまま探索する
    was_busy: u32,
}

// 1回のルート探索（ある局面の、事前パス1回か完全読み1回）の情報。
// まとめ解き（ybwc_batch）では、手伝うスレッドがルートの違う分割点を渡り歩くので、
// 手を取るたびに、その分割点のルートの設定に合わせる（enter_root）
struct RootCtx {
    // ルートごとに違う番号（1 から）
    id: u64,
    // このルートの探索が終わった。下を探索しているスレッドは打ち切る
    finished: Arc<AtomicBool>,
    selective: Option<i32>,
    hint_generation: u32,
    cache_generation: u32,
    eval_leaf: bool,
    // このルートを手伝ってよいのは、番号を helper_stride で割った余りが helper_phase のスレッドだけ
    // （SearchParams::selective_eval_pass_threads。スレッドは番号順に CPU へ固定されるので、
    // 等間隔に選べば別々のコアに散らばる）
    helper_stride: usize,
    helper_phase: usize,
    // 手伝ったスレッドが足し込む統計
    node_count: AtomicU64,
    st_cut_count: AtomicU64,
}

static NEXT_ROOT_ID: AtomicU64 = AtomicU64::new(1);

struct SplitPoint {
    // この分割点が属するルート。親をたどった先頭の分割点が root_keep で生かしているので、
    // 分割点が生きているあいだは参照できる（分割点ごとに Arc を clone すると、全スレッドが同じ参照カウントに書き込む）
    root: *const RootCtx,
    _root_keep: Option<Arc<RootCtx>>,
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

unsafe impl Send for SplitPoint {}
unsafe impl Sync for SplitPoint {}

impl SplitPoint {
    fn may_help(&self, id: usize) -> bool {
        let root = self.root();
        id % root.helper_stride == root.helper_phase
    }

    fn root(&self) -> &RootCtx {
        unsafe { &*self.root }
    }

    // 次の手を取る。戻り値は手の添字と、その時点の alpha
    fn take_move(&self, shared: &Shared) -> Option<(usize, i8)> {
        let mut st = self.state.lock();
        if st.cut || st.remaining == 0 {
            return None;
        }
        // ほかのスレッドが探索中の局面になる手は、ほかの手が無くなってから配る
        let fresh = st.remaining & !st.busy;
        let index = if fresh != 0 { fresh } else { st.remaining }.trailing_zeros() as usize;
        st.remaining &= !(1u32 << index);
        st.busy &= !(1u32 << index);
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

    // アドレスが ancestor の分割点が、この分割点か、その親をたどった先にあるか
    fn is_under_ptr(self: &Arc<Self>, ancestor: usize) -> bool {
        let mut cur = self;
        loop {
            if Arc::as_ptr(cur) as usize == ancestor {
                return true;
            }
            match &cur.parent {
                Some(p) => cur = p,
                None => return false,
            }
        }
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
    // 寝ている（寝ようとしている）スレッドの (番号, 待っている分割点のアドレス。仕事が無いだけなら 0)
    parked: Mutex<Vec<(usize, usize)>>,
    nparked: AtomicUsize,
    // 全部の探索が終わった。手伝うスレッドはループを抜ける
    finished: AtomicBool,
    // 分割点の公開と、持ち主を起こす出来事のたびに増える。待っているスレッドが見る
    epoch: AtomicUsize,
    threads: Vec<OnceLock<Thread>>,
    // 探索中の局面の印（局面と窓のハッシュ。0 は空き）。同じ局面を同時に探索しないように、手を配るときに見る。
    // 衝突したら上書きするだけなので、見落としはあるが、探索の結果には影響しない
    searching: Box<[AtomicU64]>,
    split_all: bool,
    // 閉じている分割点を、開いているものが無いときに手伝う
    help_closed: bool,
    cut_wait: usize,
    all_wait: usize,
}

const SEARCHING_SIZE: usize = 1 << 13;

// 64 ビットをよく混ぜる（MurmurHash3 の仕上げ）
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

// 探索中の局面の印。局面と窓（と選択的探索のマージン）から作る。違う局面が同じ値になると、
// 探索していない手を後回しにしてしまうので、しっかり混ぜる（乗算と xor だけでは、
// 石が数個違うだけの祖先の局面と衝突することがあった）
fn searching_key(root: &RootCtx, board: Board, alpha: i8) -> u64 {
    let window = (alpha as u8 as u64) | (root.selective.map_or(0, |margin| margin as u32 as u64 + 1) << 8);
    mix64(board.player ^ mix64(board.opponent ^ mix64(window))) | 1
}

impl Shared {
    fn is_searching(&self, root: &RootCtx, board: Board, alpha: i8) -> bool {
        let key = searching_key(root, board, alpha);
        self.searching[(key >> 40) as usize % SEARCHING_SIZE].load(Ordering::Relaxed) == key
    }

    fn begin_searching(&self, root: &RootCtx, board: Board, alpha: i8) -> u64 {
        let key = searching_key(root, board, alpha);
        self.searching[(key >> 40) as usize % SEARCHING_SIZE].store(key, Ordering::Relaxed);
        key
    }

    fn end_searching(&self, key: u64) {
        let _ = self.searching[(key >> 40) as usize % SEARCHING_SIZE].compare_exchange(
            key,
            0,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    fn unpark(&self, id: usize) {
        if let Some(t) = self.threads[id].get() {
            t.unpark();
        }
    }

    // 分割点 sp に配る手ができたことを、それを取れるスレッドに知らせる。
    // 起こすのは、手の数までの、仕事が無いスレッドと、sp を下に持つ分割点で待っている持ち主だけ。
    // 全員を起こすと、探索の木が細いとき（事前パス）に、起きたスレッドのほとんどが手を取れずにまた眠り、
    // 起こす側もその数だけシステムコールを呼ぶ
    fn notify(&self, sp: &Arc<SplitPoint>) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.nparked.load(Ordering::SeqCst) == 0 {
            return;
        }
        let mut wake: ArrayVec<usize, MAX_NEXT_COUNT> = ArrayVec::new();
        {
            let mut parked = self.parked.lock();
            // あとから寝たスレッドを先に起こす
            let mut i = parked.len();
            while i > 0 && wake.len() < sp.moves.len() {
                i -= 1;
                let (id, under) = parked[i];
                if (under == 0 && sp.may_help(id)) || (under != 0 && sp.is_under_ptr(under)) {
                    wake.push(id);
                    parked.remove(i);
                }
            }
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
        for id in wake {
            self.unpark(id);
        }
    }

    // 分割点を公開する
    fn register(&self, me: usize, sp: &Arc<SplitPoint>) {
        {
            let slot = &self.slots[me];
            let mut splits = slot.splits.lock();
            splits.push(sp.clone());
            let mut st = sp.state.lock();
            if !st.cut && st.remaining != 0 {
                st.counted = true;
                slot.avail.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.notify(sp);
    }

    fn unregister(&self, me: usize, sp: &Arc<SplitPoint>) {
        let slot = &self.slots[me];
        let mut splits = slot.splits.lock();
        let top = splits.pop();
        debug_assert!(top.is_some_and(|top| Arc::ptr_eq(&top, sp)));
        let mut st = sp.state.lock();
        st.dead = true;
        sp.uncount(self, &mut st);
    }

    // 公開されている分割点から手を1つ取る。under を指定したら、その分割点の下にあるものに限る
    fn find_work(&self, me: usize, under: Option<&Arc<SplitPoint>>) -> Option<(Arc<SplitPoint>, usize, i8)> {
        // 手があるのに None を返すと、呼んだ側が眠ってしまうので、配る手のある分割点が無くなるまで探し直す
        loop {
            // ルートに近い分割点ほど部分木が大きく、やりとりが少なくて済む
            let mut chosen: Option<Arc<SplitPoint>> = None;
            let mut chosen_key = (true, i8::MAX);
            for slot in self.slots.iter() {
                if slot.avail.load(Ordering::Relaxed) == 0 {
                    continue;
                }
                let splits = slot.splits.lock();
                for sp in splits.iter() {
                    if sp.exhausted.load(Ordering::Relaxed) {
                        continue;
                    }
                    // 終わったルートの分割点（下のスレッドが打ち切りに気づく前のもの）と、手伝うスレッドを限ったルートのもの
                    if under.is_none() && (sp.root().finished.load(Ordering::Relaxed) || !sp.may_help(me)) {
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
    }

    // epoch が変わる（分割点が公開される、手伝いが終わる、など）まで眠って待つ。
    // epoch は、呼び出し側が待つ条件を確かめる前に読んだ値。理由なく戻ることもある
    fn wait(&self, me: usize, epoch: usize, under: Option<&Arc<SplitPoint>>) {
        {
            let mut parked = self.parked.lock();
            parked.push((me, under.map_or(0, |u| Arc::as_ptr(u) as usize)));
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
        // notify は epoch を増やしてから nparked を見るので、ここで変わっていなければ必ず起こしてもらえる
        if self.epoch.load(Ordering::SeqCst) == epoch && !self.finished.load(Ordering::SeqCst) {
            thread::park();
        }
        let mut parked = self.parked.lock();
        if let Some(i) = parked.iter().position(|&(id, _)| id == me) {
            parked.swap_remove(i);
            self.nparked.store(parked.len(), Ordering::SeqCst);
        }
    }
}

/// 仕事が無かった時間（手を探していた時間と待っていた時間）の合計（ナノ秒、全スレッドの和）と、待った回数。
/// 計測用で、`ffobench` が表示する
pub static WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
pub static WAIT_COUNT: AtomicU64 = AtomicU64::new(0);

pub(crate) struct YBWCContext<'a, Eval: Evaluator> {
    solve_obj: &'a mut SolveObj<Eval>,
    shared: Arc<Shared>,
    id: usize,
    // 自分がルートを探索しているなら、そのルート
    root: Option<Arc<RootCtx>>,
    // solve_obj の設定を合わせてあるルートの番号（まだ無ければ 0）
    root_id: u64,
    stats: SolveStat,
    wait_nanos: u64,
    wait_count: u64,
}

// 探索が終わったか、祖先の分割点でカットが見つかっていたら true
fn aborted<Eval: Evaluator>(ctx: &YBWCContext<'_, Eval>, mut sp: Option<&Arc<SplitPoint>>) -> bool {
    if let Some(stop) = &ctx.solve_obj.stop
        && stop.load(Ordering::Relaxed)
    {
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

// 分割点 sp の手を探索する前に、スレッドの設定を sp のルートに合わせる
fn enter_root<Eval: Evaluator>(ctx: &mut YBWCContext<'_, Eval>, sp: &SplitPoint) {
    let root = sp.root();
    if ctx.root_id != root.id {
        ctx.root_id = root.id;
        ctx.solve_obj.stop = Some(root.finished.clone());
        ctx.solve_obj.selective = root.selective;
        ctx.solve_obj.hint_generation = root.hint_generation;
        ctx.solve_obj.eval_leaf = root.eval_leaf;
        ctx.solve_obj.cache_generation = root.cache_generation;
    }
    ctx.solve_obj.stopped = false;
}

// 手伝ったスレッドの統計を、sp のルートに足し込む
fn flush_stats<Eval: Evaluator>(ctx: &mut YBWCContext<'_, Eval>, sp: &SplitPoint) {
    let root = sp.root();
    let stat = std::mem::replace(&mut ctx.stats, SolveStat::zero());
    root.node_count
        .fetch_add(stat.node_count as u64, Ordering::Relaxed);
    if stat.st_cut_count != 0 {
        root.st_cut_count
            .fetch_add(stat.st_cut_count as u64, Ordering::Relaxed);
    }
}

// 分割点から取った手を探索して、結果を分割点に反映する。打ち切られたら false
fn run_move<Eval: Evaluator>(ctx: &mut YBWCContext<'_, Eval>, sp: &Arc<SplitPoint>, index: usize, alpha: i8) -> bool {
    let (pos, next) = sp.moves[index];
    let beta = sp.beta;
    if ctx.shared.is_searching(sp.root(), next, -alpha - 1) {
        // 同じ局面を、ほかのスレッドが同じ窓で探索している（手順の前後で同じ局面になる場合など）。
        // ほかに配る手があるなら、そちらを先にする。戻ってくるころには、置換表に結果が入っている
        let mut st = sp.state.lock();
        let bit = 1u32 << index;
        if !st.cut && !st.dead && st.was_busy & bit == 0 && st.remaining & !st.busy != 0 {
            st.running -= 1;
            st.was_busy |= bit;
            st.busy |= bit;
            sp.requeue(&ctx.shared, &mut st, bit);
            return true;
        }
    }
    // このスレッドが、窓を開いた探索の番を取った
    let mut pv = false;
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
            // 窓を開いた探索（事前パスでは打ち切りが効かず、高くつく）は、分割点ごとに 1 本ずつ行う。
            // 逐次探索なら、最善手を上回った手だけが 1 本ずつ探索し直される。同時に何本も上回ったときに
            // 全部を開いた窓で探索すると、そのほとんどは、先の 1 本が上げた alpha に届かない手の探索になる
            loop {
                let cur = {
                    let mut st = sp.state.lock();
                    if st.cut {
                        return Some((tmp, false));
                    }
                    if st.pv_busy {
                        st.deferred |= 1 << index;
                        return Some((tmp, true));
                    }
                    if st.alpha <= max(alpha, tmp - 1) || tmp > st.alpha {
                        // tmp は下界。いまの alpha を上回っているので、開いた窓で値を求める
                        st.pv_busy = true;
                        pv = true;
                        break;
                    }
                    st.alpha
                };
                // ほかのスレッドが alpha を tmp 以上に上げた。その alpha を上回るかを null window で確かめる
                let (cres, _) = ybwc_intro(
                    ctx,
                    Some(sp),
                    next,
                    (-cur - 1, -cur),
                    false,
                    sp.depth + 1,
                    NodeType::Cut,
                )?;
                tmp = -cres;
                if tmp <= cur || tmp >= beta {
                    return Some((tmp, false));
                }
            }
            let lower = max(tmp, sp.state.lock().alpha);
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
        let mut st = sp.state.lock();
        st.running -= 1;
        if pv {
            // 待たせていた手を、新しい alpha で配り直す（このあと下で alpha を更新する）
            st.pv_busy = false;
        }
        if let Some((_, true)) = result {
            if st.deferred & (1 << index) != 0 {
                // 開いた窓の探索が終わるまで待つ。もう終わっていたら、すぐ配り直す
                if !st.pv_busy {
                    st.deferred &= !(1 << index);
                    opened = sp.requeue(&ctx.shared, &mut st, 1 << index);
                }
            } else if sp.speculative.load(Ordering::Relaxed) {
                // 長男がもう終わっていたら、すぐ配り直す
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
        if pv && !st.cut {
            let deferred = std::mem::take(&mut st.deferred);
            opened |= sp.requeue(&ctx.shared, &mut st, deferred);
        }
        st.cut || (st.running == 0 && st.remaining == 0)
    };
    if opened {
        ctx.shared.notify(sp);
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
    let (v, estimate) = move_ordering_impl(&mut ctx.solve_obj, board, old_best, (alpha, beta));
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
    let (root, root_keep) = match parent {
        Some(parent) => (parent.root, None),
        None => {
            let root = ctx
                .root
                .as_ref()
                .expect("root search without a root context");
            (Arc::as_ptr(root), Some(root.clone()))
        }
    };
    let new_split = |moves: ArrayVec<(Hand, Board), MAX_NEXT_COUNT>,
                     start: usize,
                     alpha: i8,
                     res: i8,
                     best: Option<Hand>,
                     wait: usize,
                     speculative: bool| {
        let len = moves.len();
        Arc::new(SplitPoint {
            root,
            _root_keep: root_keep.clone(),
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
                pv_busy: false,
                deferred: 0,
                dead: false,
                busy: 0,
                was_busy: 0,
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
            let mut st = sp.state.lock();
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
            ctx.shared.notify(&sp);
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
            let st = sp.state.lock();
            if st.cut || (st.running == 0 && st.remaining == 0) {
                break;
            }
        }
        if aborted(ctx, parent) {
            break;
        }
        let idle_start = Instant::now();
        let work = ctx.shared.find_work(ctx.id, Some(&sp));
        if work.is_none() {
            ctx.shared.wait(ctx.id, epoch, Some(&sp));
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
    let st = sp.state.lock();
    Some((st.res, st.best))
}

fn ybwc_intro<Eval: Evaluator>(
    ctx: &mut YBWCContext<'_, Eval>,
    parent: Option<&Arc<SplitPoint>>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
    node_type: NodeType,
) -> Option<(i8, Option<Hand>)> {
    // 探索しているあいだ、ほかのスレッドが同じ局面の手を後回しにできるよう、印をつける
    let key = match parent.map(|parent| parent.root()).or(ctx.root.as_deref()) {
        Some(root) => ctx.shared.begin_searching(root, board, alpha),
        None => 0,
    };
    let res = ybwc_intro_impl(ctx, parent, board, (alpha, beta), passed, depth, node_type);
    if key != 0 {
        ctx.shared.end_searching(key);
    }
    res
}

fn ybwc_intro_impl<Eval: Evaluator>(
    ctx: &mut YBWCContext<'_, Eval>,
    parent: Option<&Arc<SplitPoint>>,
    board: Board,
    (mut alpha, mut beta): (i8, i8),
    passed: bool,
    depth: i8,
    node_type: NodeType,
) -> Option<(i8, Option<Hand>)> {
    let rem = popcnt(board.empty());
    let limit = if ctx.solve_obj.selective.is_some() {
        ctx.solve_obj.params.selective_parallel_empties_limit
    } else {
        ctx.solve_obj.params.parallel_empties_limit
    };
    if depth >= ctx.solve_obj.params.parallel_depth_limit || rem < limit {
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
    let pv_estimate = if node_type == NodeType::Pv && ctx.solve_obj.params.ybwc_pv_split {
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
        let found = ctx.shared.find_work(ctx.id, None);
        if found.is_none() {
            ctx.shared.wait(ctx.id, epoch, None);
            ctx.wait_count += 1;
        }
        ctx.wait_nanos += idle_start.elapsed().as_nanos() as u64;
        if let Some((sp, index, alpha)) = found {
            enter_root(ctx, &sp);
            let mut work = Some((index, alpha));
            while let Some((index, alpha)) = work {
                if !run_move(ctx, &sp, index, alpha) {
                    break;
                }
                work = sp.take_move(&ctx.shared);
            }
            flush_stats(ctx, &sp);
        }
    }
}

// ctx のスレッドがルートになって、1つの局面を探索する。
// 事前パスかどうかなどの設定は、ctx.solve_obj のもの（selective、hint_generation、cache_generation）を使う
fn search_root<Eval: Evaluator>(
    ctx: &mut YBWCContext<'_, Eval>,
    board: Board,
    (alpha, beta): (i8, i8),
    passed: bool,
    depth: i8,
) -> (i8, Option<Hand>, SolveStat) {
    // 事前パスのうち、末端の局面を完全読みせずに評価値で済ませるものは、数スレッド分の仕事しか無い。
    // そこで、探索に参加するスレッドを helper_stride 個に 1 個だけにして、
    // およそ selective_eval_pass_threads 個に減らす
    let limit = ctx.solve_obj.params.selective_eval_pass_threads;
    let helper_stride = if ctx.solve_obj.eval_leaf && limit > 0 {
        (ctx.shared.slots.len() / limit).max(1)
    } else {
        1
    };
    let root = Arc::new(RootCtx {
        eval_leaf: ctx.solve_obj.eval_leaf,
        helper_stride,
        helper_phase: ctx.id % helper_stride,
        id: NEXT_ROOT_ID.fetch_add(1, Ordering::Relaxed),
        finished: Arc::new(AtomicBool::new(false)),
        selective: ctx.solve_obj.selective,
        hint_generation: ctx.solve_obj.hint_generation,
        cache_generation: ctx.solve_obj.cache_generation,
        node_count: AtomicU64::new(0),
        st_cut_count: AtomicU64::new(0),
    });
    let outer_stats = std::mem::replace(&mut ctx.stats, SolveStat::zero());
    ctx.root_id = root.id;
    // ルートを探索するスレッドは、自分が終わるまで finished を立てないので打ち切られない
    ctx.solve_obj.stop = Some(root.finished.clone());
    ctx.solve_obj.stopped = false;
    ctx.root = Some(root.clone());
    let node_type = if beta as i16 - alpha as i16 > 1 {
        NodeType::Pv
    } else {
        NodeType::Cut
    };
    let res = ybwc_intro(ctx, None, board, (alpha, beta), passed, depth, node_type);
    // このルートを手伝っているスレッドが、逐次探索の途中でも打ち切れるようにする
    root.finished.store(true, Ordering::SeqCst);
    ctx.root = None;
    ctx.solve_obj.stop = None;
    ctx.solve_obj.stopped = false;
    let mut stat = std::mem::replace(&mut ctx.stats, outer_stats);
    stat.node_count += root.node_count.load(Ordering::Relaxed) as usize;
    stat.st_cut_count += root.st_cut_count.load(Ordering::Relaxed) as usize;
    let (res, best) = res.unwrap_or((-(BOARD_SIZE as i8), None));
    (res, best, stat)
}

impl<Eval: Evaluator> RootSearch<Eval> for YBWCContext<'_, Eval> {
    fn solve_obj(&mut self) -> &mut SolveObj<Eval> {
        self.solve_obj
    }

    fn search(
        &mut self,
        board: Board,
        window: (i8, i8),
        passed: bool,
        depth: i8,
        _exact: bool,
    ) -> (i8, Option<Hand>, SolveStat) {
        search_root(self, board, window, passed, depth)
    }
}

fn new_shared<Eval: Evaluator>(solve_obj: &SolveObj<Eval>, num_threads: usize) -> Arc<Shared> {
    Arc::new(Shared {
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
        finished: AtomicBool::new(false),
        epoch: AtomicUsize::new(0),
        threads: (0..num_threads).map(|_| OnceLock::new()).collect(),
        searching: (0..SEARCHING_SIZE).map(|_| AtomicU64::new(0)).collect(),
        split_all: solve_obj.params.ybwc_split_all,
        help_closed: solve_obj.params.ybwc_help_closed,
        cut_wait: solve_obj.params.ybwc_cut_wait,
        all_wait: solve_obj.params.ybwc_all_wait,
    })
}

impl Shared {
    // 全部の探索が終わったことを知らせて、寝ているスレッドを起こす
    fn finish(&self) {
        self.finished.store(true, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        for i in 0..self.threads.len() {
            self.unpark(i);
        }
    }
}

// スレッド1本の仕事。body が自分の分の探索をして、そのあと全部の探索が終わるまでほかのスレッドを手伝う
fn run_thread<Eval: Evaluator, R>(
    shared: &Arc<Shared>,
    id: usize,
    solve_obj: &mut SolveObj<Eval>,
    body: impl FnOnce(&mut YBWCContext<'_, Eval>) -> R,
) -> (R, SolveStat) {
    shared.threads[id].set(thread::current()).unwrap();
    solve_obj.stopped = false;
    let mut ctx = YBWCContext {
        solve_obj,
        shared: shared.clone(),
        id,
        root: None,
        root_id: 0,
        stats: SolveStat::zero(),
        wait_nanos: 0,
        wait_count: 0,
    };
    let res = body(&mut ctx);
    // 手伝うあいだは solve_obj の設定をルートに合わせて書き換えるので、あとで戻す
    let saved = (
        ctx.solve_obj.selective,
        ctx.solve_obj.hint_generation,
        ctx.solve_obj.cache_generation,
        ctx.solve_obj.eval_leaf,
    );
    helper_loop(&mut ctx);
    (
        ctx.solve_obj.selective,
        ctx.solve_obj.hint_generation,
        ctx.solve_obj.cache_generation,
        ctx.solve_obj.eval_leaf,
    ) = saved;
    WAIT_NANOS.fetch_add(ctx.wait_nanos, Ordering::Relaxed);
    WAIT_COUNT.fetch_add(ctx.wait_count, Ordering::Relaxed);
    ctx.solve_obj.stop = None;
    ctx.solve_obj.stopped = false;
    (res, ctx.stats)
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
    let shared = new_shared(solve_obj, num_threads);
    let results = solve_obj.run_workers(num_threads, |id, solve_obj| {
        run_thread(&shared, id, solve_obj, |ctx| {
            if id != 0 {
                return None;
            }
            let res = search_root(ctx, board, (alpha, beta), passed, depth);
            ctx.shared.finish();
            Some(res)
        })
    });
    let mut stat = SolveStat::zero();
    let mut res = -(BOARD_SIZE as i8);
    let mut best = None;
    for (tres, tstat) in results {
        // 手伝ったスレッドが、ルートに足し込む前に打ち切られた分
        stat.merge(tstat);
        if let Some((tscore, tbest, root_stat)) = tres {
            res = tscore;
            best = tbest;
            stat.merge(root_stat);
        }
    }
    (res, best, stat)
}

/// 仕事 num_jobs 個を、num_threads 本のスレッドでまとめて行う。job(番号, 探索器) は1つの局面を解く仕事で、
/// 探索器（RootSearch）を通して探索する。各スレッドは、まだ誰も始めていない仕事があればそれを1本で行い、
/// 無くなったら、ほかのスレッドの探索を手伝う。1つの局面を全スレッドで探索するより無駄な探索と待ち時間が少ないので、
/// 局面がたくさんあるときは、1つずつ解くより速い。戻り値は仕事の番号順
pub(crate) fn ybwc_batch<Eval: Evaluator, T: Send>(
    solve_obj: &mut SolveObj<Eval>,
    num_threads: Option<usize>,
    num_jobs: usize,
    job: impl Fn(usize, &mut YBWCContext<'_, Eval>) -> T + Sync,
) -> Vec<T> {
    if num_jobs == 0 {
        return Vec::new();
    }
    let num_threads = num_threads.unwrap_or(num_cpus::get());
    let shared = new_shared(solve_obj, num_threads);
    let next_job = AtomicUsize::new(0);
    let done_jobs = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<T>>> = (0..num_jobs).map(|_| Mutex::new(None)).collect();
    solve_obj.run_workers(num_threads, |id, solve_obj| {
        run_thread(&shared, id, solve_obj, |ctx| loop {
            let index = next_job.fetch_add(1, Ordering::Relaxed);
            if index >= num_jobs {
                break;
            }
            let result = job(index, ctx);
            *results[index].lock() = Some(result);
            if done_jobs.fetch_add(1, Ordering::SeqCst) + 1 == num_jobs {
                ctx.shared.finish();
            }
        })
    });
    results
        .into_iter()
        .map(|result| result.into_inner().unwrap())
        .collect()
}
