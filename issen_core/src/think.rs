mod split;
use crate::bits::*;
use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::table::*;
use arrayvec::ArrayVec;
use serde::{Deserialize, Serialize};
use split::*;
pub use split::{ParallelContext, MIDGAME_IDLE_NANOS};
use std::cmp::max;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[derive(Clone)]
pub struct Timer {
    pub period: Instant,
    pub time_limit: u128,
}

impl Timer {
    fn is_ok(&self) -> bool {
        self.period.elapsed().as_millis() <= self.time_limit
    }
}

/// 中盤探索（評価値探索）のパラメータ。
/// Stockfish などのチェスエンジンで使われている手法のうち、オセロに使えるものを入れている。
/// 各手法はフィールドで切り替えられる。`legacy()` はすべて切った、以前の探索と同じ動作になる。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MidgameParams {
    /// ProbCut（Multi-ProbCut）: 浅い探索の結果から、深い探索の結果が窓の外になることを
    /// 統計的に予想して枝刈りする。null window の局面でだけ行う
    pub probcut: bool,
    /// ProbCut を試す最小の深さ（手数）
    pub probcut_min_depth: i32,
    /// 値が β 以上と予想して枝刈りする側の、ProbCut の閾値。
    /// 浅い探索の値が窓から（この値 × 標準偏差）以上離れていたら枝刈りする
    pub probcut_t: f32,
    /// 値が α 以下と予想して枝刈りする側の、ProbCut の閾値。
    /// こちらの側のほうが枝刈りの間違いが多いので、大きめにする
    pub probcut_t_low: f32,
    /// ProbCut の標準偏差を、この値（石数）だけ底上げする
    pub probcut_sigma_offset: f32,
    /// ルートで aspiration window を使う
    pub aspiration: bool,
    /// aspiration window の初期の幅（石数）
    pub aspiration_delta: i16,
    /// 反復深化で時間切れになった反復でも、最善手より良いと分かった手があれば使う
    pub use_partial_iteration: bool,
    /// 深さ 2〜3 の局面でも、相手の着手可能位置の少ない順に手を並べる
    pub naive_ordering: bool,
    /// 0 でなければ、この順番以降の手は 1 手余計に浅く読む（late move reduction）
    pub lmr_move_count: usize,
    /// 0 より大きければ、lmr_move_count の代わりに Stockfish 型の
    /// ln(深さ) × ln(手の順番) / lmr_log_divisor 手だけ余計に浅く読む
    pub lmr_log_divisor: f32,
    /// PV ノード（窓が null window でない局面）では、浅く読む量を 1 手減らす
    pub lmr_pv_less: bool,
    /// βカットが起きると見込まれる局面（cut node）では、2 番目以降の手を 1 手余計に浅く読む
    pub cut_node_reduction: bool,
    /// ProbCut で枝刈りした結果を置換表に書く
    pub probcut_store_tt: bool,
    /// 0 でなければ、この深さ（手数）以上の局面で ETC（Enhanced Transposition Cutoff）を行う。
    /// 子局面を探索する前に、子局面の置換表だけでβカットできないかを調べる
    pub etc_min_depth: i32,
    /// 0 でなければ、この深さ（手数）以上で置換表に最善手が無い局面は 1 手浅く読む
    /// （internal iterative reduction）
    pub iir_min_depth: i32,
    /// 並列探索で、最も深く読んだスレッドの手ではなく、スレッドの投票で手を選ぶ
    pub thread_voting: bool,
    /// 並列探索で、補助スレッド（番号 1 以上）が反復深化の深さをスレッドごとにずらして飛ばす。
    /// false なら全スレッドが同じ深さを順に探索する
    pub smp_skip_depths: bool,
    /// 並列探索のスレッドを、この数ずつの組に分ける。組の中は YBWC で1つの木を分担し、
    /// 組どうしは lazy SMP（それぞれが反復深化を行い、置換表を共有する）で並列に探索する。
    /// 1 なら全スレッドが別々の組（純粋な lazy SMP）、0 なら全スレッドで1つの組（純粋な YBWC）
    pub smp_team_size: usize,
    /// YBWC で分割する局面の最小の深さ（手数。4 より小さい値は 4 とみなす）
    pub split_min_depth: i32,
    /// βカットが起きると見込まれる局面を YBWC で分割したとき、この数の手がカットせずに終わるまでは、
    /// ほかに仕事が無いスレッドだけが手伝う
    pub split_cut_wait: usize,
    /// YBWC で、長男を読み終えるのを待たずに分割する局面。0 なら無し、1 なら全部の手を読む見込みの局面
    /// （all node）、2 ならβカットが起きると見込まれる局面（cut node）も。PV の局面は split_pv で決まる
    pub split_eager: usize,
    /// YBWC で、PV の局面の弟の手を、前の反復で求めた値を見積もりにして、長男と並行に読む
    pub split_pv: bool,
    /// 組が複数あるとき、自分の組に仕事が無いスレッドが、ほかの組の分割点も手伝う
    pub smp_share: bool,
    /// 評価値の差で浅く読む量を決める閾値（石数）。子局面の評価値が α よりこれだけ低いと、
    /// それぞれ 2・3・4 手浅く読む
    pub reduce_margin1: f32,
    pub reduce_margin2: f32,
    pub reduce_margin3: f32,
    /// 手を並べるとき、置換表の最善手に与える加点（石数）
    pub tt_move_bonus: f32,
    /// 手を並べるとき、相手の weighted mobility に掛ける重み（石数）
    pub ordering_mobility_weight: f32,
    /// 0 より大きければ history heuristic を使う。手を並べるときの history の重み
    pub history_weight: f32,
    /// 0 より大きければ futility pruning を行う。null window の局面で深さ futility_max_depth 以下のとき、
    /// 子局面の評価値 + この値（石数）× 深さ が α 以下の手は読まない
    pub futility_margin: f32,
    pub futility_max_depth: i32,
    /// 0 でなければ late move pruning を行う。null window の局面で深さ lmp_max_depth 以下のとき、
    /// (この値 + 深さ) 番目以降の手は読まない
    pub lmp_count: usize,
    pub lmp_max_depth: i32,
}

// 数値は midgame-spsa（8000 反復、1 手 40ms）で調整した値
impl Default for MidgameParams {
    fn default() -> Self {
        MidgameParams {
            probcut: true,
            probcut_min_depth: 2,
            probcut_t: 0.65,
            probcut_t_low: 1.8,
            probcut_sigma_offset: -0.13,
            aspiration: true,
            aspiration_delta: 2,
            use_partial_iteration: true,
            naive_ordering: true,
            lmr_move_count: 3,
            lmr_log_divisor: 0.0,
            lmr_pv_less: false,
            cut_node_reduction: false,
            probcut_store_tt: false,
            etc_min_depth: 0,
            iir_min_depth: 0,
            thread_voting: false,
            smp_skip_depths: true,
            smp_team_size: 4,
            split_min_depth: 8,
            split_cut_wait: 0,
            split_eager: 1,
            split_pv: true,
            smp_share: true,
            reduce_margin1: 2.94,
            reduce_margin2: 4.96,
            reduce_margin3: 8.01,
            tt_move_bonus: 17.17,
            ordering_mobility_weight: 1.08,
            history_weight: 0.0,
            futility_margin: 0.0,
            futility_max_depth: 6,
            lmp_count: 0,
            lmp_max_depth: 6,
        }
    }
}

impl MidgameParams {
    /// 新しい手法をすべて切った、以前の探索と同じ動作のパラメータ
    pub fn legacy() -> Self {
        MidgameParams {
            probcut: false,
            aspiration: false,
            use_partial_iteration: false,
            naive_ordering: false,
            lmr_move_count: 0,
            lmr_log_divisor: 0.0,
            lmr_pv_less: false,
            cut_node_reduction: false,
            probcut_store_tt: false,
            etc_min_depth: 0,
            iir_min_depth: 0,
            thread_voting: false,
            smp_skip_depths: true,
            smp_team_size: 1,
            reduce_margin1: 3.0,
            reduce_margin2: 5.0,
            reduce_margin3: 8.0,
            tt_move_bonus: 16.0,
            ordering_mobility_weight: 1.0,
            history_weight: 0.0,
            futility_margin: 0.0,
            lmp_count: 0,
            ..Self::default()
        }
    }

    /// `legacy` または TOML の文字列（`probcut = false, aspiration_delta = 4` のように `,` 区切りでもよい）から読む。
    /// 書かれていない項目はデフォルトの値になる
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let text = text.trim();
        if text == "legacy" {
            return Ok(Self::legacy());
        }
        if text.is_empty() || text == "default" {
            return Ok(Self::default());
        }
        let text = text.replace(',', "\n");
        Ok(toml::from_str(&text)?)
    }
}

/// ProbCut で使う浅い探索の深さ（手数）。深さとの差は偶数にして、手番による評価値の偏りを打ち消す
pub fn probcut_shallow_depth(depth: i32) -> i32 {
    let shallow = 2 * (depth / 4) + (depth & 1);
    if shallow == 0 {
        depth - 2
    } else {
        shallow
    }
}

/// 深さ `probcut_shallow_depth(depth)` と深さ `depth` の探索結果の差の標準偏差（石数）。
/// `midgame-stats` サブコマンドで測った値（空きマス 24〜50 の局面 3000 個）。
/// 空きマスが少ないほど大きくなるので、空きマス数で補正する
pub fn probcut_sigma(depth: i32, empties: i8) -> f32 {
    const SIGMA: [f32; 15] = [
        0.0, 0.0, 3.30, 2.80, 2.42, 2.25, 3.29, 2.85, 2.64, 2.39, 3.03, 2.77, 2.65, 2.43, 2.90,
    ];
    // これより深いところは、浅い探索の深さとの関係が同じ（depth % 4 が同じ）値を使う
    let index = if depth < SIGMA.len() as i32 {
        depth.max(0)
    } else {
        11 + (depth - 11) % 4
    };
    let factor = (1.2 - 0.024 * (empties as f32 - 28.0)).clamp(0.6, 1.5);
    SIGMA[index as usize] * factor
}

/// history heuristic の表。マスごとに、βカットを起こした手は増やし、その前に読んで
/// カットしなかった手は減らす（Stockfish の history gravity: 値は ±HISTORY_MAX に収まる）
#[derive(Clone)]
pub struct History(Box<[i32; 64]>);

const HISTORY_MAX: i32 = 16384;

impl Default for History {
    fn default() -> Self {
        History(Box::new([0; 64]))
    }
}

impl History {
    fn get(&self, hand: Hand) -> i32 {
        match hand {
            Hand::Play(pos) => self.0[pos],
            Hand::Pass => 0,
        }
    }

    fn update(&mut self, hand: Hand, bonus: i32) {
        if let Hand::Play(pos) = hand {
            let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
            let h = &mut self.0[pos];
            *h += bonus - *h * bonus.abs() / HISTORY_MAX;
        }
    }
}

pub struct Searcher<Eval: Evaluator> {
    pub evaluator: Arc<Eval>,
    pub cache: Arc<EvalCacheTable>,
    pub timer: Option<Timer>,
    pub node_count: usize,
    pub cache_generation: u32,
    pub params: MidgameParams,
    pub history: History,
    /// 深さ2・3の探索でも、評価値で手を並べ、見込みの薄い手を浅く読む
    /// （完全読みの手の並べ替え用。false なら深さ4以上だけ）
    pub reduce_shallow: bool,
    /// 並列探索に参加しているときの情報。think_parallel がスレッドごとに設定するので、作るときは None でよい
    pub parallel: Option<ParallelContext>,
}

// 2 番目以降の手の扱い
enum LateMove {
    // この手と、これより後ろの手は読まない
    Stop,
    // 読まずに、この値（α 以下）とみなす
    Prune(i16),
    // null window で、この深さまで読む
    Search(i32),
}

impl<Eval: Evaluator> Clone for Searcher<Eval> {
    fn clone(&self) -> Self {
        Searcher::<Eval> {
            evaluator: self.evaluator.clone(),
            cache: self.cache.clone(),
            timer: self.timer.clone(),
            node_count: self.node_count.clone(),
            cache_generation: self.cache_generation.clone(),
            params: self.params.clone(),
            history: self.history.clone(),
            reduce_shallow: self.reduce_shallow,
            parallel: self.parallel.clone(),
        }
    }
}

pub const DEPTH_SCALE: i32 = 256;

impl<Eval: Evaluator> Searcher<Eval> {
    fn think_naive(
        &mut self,
        board: Board,
        mut alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
    ) -> Option<(i16, Hand)> {
        if depth <= DEPTH_SCALE {
            if let Some(result) = self.think_leaf_parent(board, alpha, beta) {
                return Some(result);
            }
        }
        let mut res = self.evaluator.score_min() - 1;
        let mut best = None;
        let mut moves = ArrayVec::<(Board, Hand, i8), 32>::new();
        for (next, pos) in board.next_iter() {
            moves.push((next, pos, 0));
        }
        if self.params.naive_ordering && depth >= 2 * DEPTH_SCALE {
            // 相手の着手可能位置が少ない手から探索する
            for m in moves.iter_mut() {
                m.2 = weighted_mobility_from_bits(m.0.mobility_bits());
            }
            moves.sort_by_key(|m| m.2);
        }
        for (i, &(next, pos, _)) in moves.iter().enumerate() {
            if i == 0 {
                res = res.max(
                    -self
                        .think(next, -beta, -alpha, false, depth - DEPTH_SCALE)?
                        .0,
                );
                best = Some(pos);
                if res >= beta {
                    return Some((res, pos));
                }
                alpha = max(alpha, res);
            } else {
                let tmp = -self
                    .think(next, -alpha - 1, -alpha, false, depth - DEPTH_SCALE)?
                    .0;
                if tmp > res {
                    res = tmp;
                    best = Some(pos);
                }
                if res >= beta {
                    return Some((res, best.unwrap()));
                }
                if res > alpha {
                    alpha = res;
                    res = res.max(
                        -self
                            .think(next, -beta, -alpha, false, depth - DEPTH_SCALE)?
                            .0,
                    );
                }
            }
        }
        if best == None {
            if passed {
                return Some((
                    (board.score() as i16) * self.evaluator.score_scale(),
                    Hand::Pass,
                ));
            } else {
                return Some((
                    -self
                        .think(board.pass_unchecked(), -beta, -alpha, true, depth)?
                        .0,
                    Hand::Pass,
                ));
            }
        }
        Some((res, best.unwrap()))
    }

    // 子局面がすべて葉（深さ 0 で評価値を返すだけ）の局面を、think_naive と同じ手順で探索する。
    // 葉の値は探索窓によらないので、子局面をまとめて親局面からの差分で評価してから、
    // think_naive と同じ順序で値を比べる（枝刈りされる手まで評価するが、返す値と手は同じ）。
    // 打てる手が無ければ None を返す
    fn think_leaf_parent(&mut self, board: Board, mut alpha: i16, beta: i16) -> Option<(i16, Hand)> {
        const MAX_NEXT_COUNT: usize = 32;
        let mut children = ArrayVec::<(Board, u64), MAX_NEXT_COUNT>::new();
        let mut hands = ArrayVec::<Hand, MAX_NEXT_COUNT>::new();
        for (next, pos) in board.next_iter() {
            children.push((next, next.mobility_bits()));
            hands.push(pos);
        }
        if children.is_empty() {
            return None;
        }
        self.node_count += children.len();
        let mut scores = [0i16; MAX_NEXT_COUNT];
        self.evaluator
            .eval_children(board, &children, &mut scores[..children.len()]);
        let mut res = -scores[0];
        let mut best = hands[0];
        if res >= beta {
            return Some((res, best));
        }
        alpha = max(alpha, res);
        for (&score, &pos) in scores[1..children.len()].iter().zip(hands[1..].iter()) {
            let tmp = -score;
            if tmp > res {
                res = tmp;
                best = pos;
            }
            if res >= beta {
                return Some((res, best));
            }
            alpha = max(alpha, res);
        }
        Some((res, best))
    }

    fn think_impl(
        &mut self,
        board: Board,
        mut alpha: i16,
        beta: i16,
        passed: bool,
        old_best: Option<Hand>,
        depth: i32,
        cut_node: bool,
        // PV の局面の値の見積もり
        estimate: Option<i16>,
    ) -> Option<(i16, Hand)> {
        const MAX_NEXT_COUNT: usize = 32;
        let use_eval_depth = if self.reduce_shallow { 2 } else { 4 };
        let pv_node = beta as i32 - alpha as i32 > 1;
        // 子局面とその着手可能位置
        let mut children = ArrayVec::<(Board, u64), MAX_NEXT_COUNT>::new();
        let mut hands = ArrayVec::<Hand, MAX_NEXT_COUNT>::new();
        for (next, pos) in board.next_iter() {
            children.push((next, next.mobility_bits()));
            hands.push(pos);
        }
        // ETC: 子局面の置換表の上界だけでβカットできるなら、子局面を探索しない
        if self.params.etc_min_depth > 0 && depth >= self.params.etc_min_depth * DEPTH_SCALE {
            for (&(next, _), &pos) in children.iter().zip(hands.iter()) {
                if let Some(entry) = self.cache.get(next) {
                    if entry.depth >= depth - DEPTH_SCALE && -entry.upper >= beta {
                        return Some((-entry.upper, pos));
                    }
                }
            }
        }
        let mut eval_scores = [0i16; MAX_NEXT_COUNT];
        if depth >= use_eval_depth * DEPTH_SCALE {
            self.evaluator
                .eval_children(board, &children, &mut eval_scores[..children.len()]);
        }
        let scale = self.evaluator.score_scale() as f32;
        let tt_bonus = -(self.params.tt_move_bonus * scale) as i32;
        let mobility_weight = self.params.ordering_mobility_weight * scale;
        let history_weight = self.params.history_weight / 16.0;
        let mut v = ArrayVec::<_, MAX_NEXT_COUNT>::new();
        for ((&(next, next_mobility), &pos), &eval_score) in children.iter().zip(hands.iter()).zip(eval_scores.iter()) {
            let bonus = if Some(pos) == old_best { tt_bonus } else { 0 };
            let weighted_mobility = weighted_mobility_from_bits(next_mobility);
            let history = if history_weight > 0.0 {
                (self.history.get(pos) as f32 * history_weight) as i32
            } else {
                0
            };
            v.push((
                next,
                pos,
                bonus + (weighted_mobility as f32 * mobility_weight) as i32 + eval_score as i32 - history,
                eval_score,
            ));
        }
        v.sort_by(|a, b| (a.2, a.3).cmp(&(b.2, b.3)));
        let mut res = self.evaluator.score_min();
        let mut best = None;
        // null window の局面では長男を読んでも α は変わらないので、長男を待たずに分割できる
        // （カットされる見込みの局面では、長男でカットされたら弟を読んだ分が無駄になる）
        if !pv_node && self.params.split_eager > cut_node as usize && self.should_split(v.len(), depth) {
            return self.split_inner(&v, (alpha, beta), depth, res, 0, pv_node, cut_node, None);
        }
        if pv_node
            && let Some(estimate) = self.split_estimate(estimate, alpha, beta)
            && self.should_split(v.len(), depth)
        {
            return self.split_inner(
                &v,
                (alpha, beta),
                depth,
                res,
                0,
                pv_node,
                cut_node,
                Some(estimate),
            );
        }
        for (i, &(next, pos, _, eval_score)) in v.iter().enumerate() {
            if i == 0 {
                // PV ノードの最初の手は PV ノード、cut node の最初の手は all node（その逆も）
                res = -self
                    .think_node(
                        next,
                        -beta,
                        -alpha,
                        false,
                        depth - DEPTH_SCALE,
                        !pv_node && !cut_node,
                    )?
                    .0;
                best = Some(pos);
            } else {
                let next_depth = match self.late_move(i, eval_score, alpha, depth, pv_node, cut_node) {
                    LateMove::Stop => break,
                    LateMove::Prune(v) => {
                        res = res.max(v);
                        continue;
                    }
                    LateMove::Search(next_depth) => next_depth,
                };
                // null window で探索する子局面は、PV ノードからなら cut node、そうでなければ親と逆
                let child_cut = pv_node || !cut_node;
                let tmp = -self
                    .think_node(next, -alpha - 1, -alpha, false, next_depth, child_cut)?
                    .0;
                if tmp > res {
                    res = tmp;
                    best = Some(pos);
                }
                if res >= beta {
                    self.update_history(&v[..i], pos, depth);
                    return Some((res, best.unwrap()));
                }
                if res > alpha {
                    alpha = res;
                    res = res.max(
                        -self
                            .think_node(next, -beta, -alpha, false, depth - DEPTH_SCALE, false)?
                            .0,
                    );
                }
            }
            alpha = alpha.max(res);
            if alpha >= beta {
                self.update_history(&v[..i], pos, depth);
                return Some((res, best.unwrap()));
            }
            if i == 0 && self.should_split(v.len() - 1, depth) {
                // 長男を読み終えたので、残りの手は組のスレッドで分担する
                return self.split_inner(&v, (alpha, beta), depth, res, 1, pv_node, cut_node, None);
            }
        }
        if v.is_empty() {
            if passed {
                return Some((
                    (board.score() as i16) * self.evaluator.score_scale(),
                    Hand::Pass,
                ));
            } else {
                return Some((
                    -self
                        .think(board.pass_unchecked(), -beta, -alpha, true, depth)?
                        .0,
                    Hand::Pass,
                ));
            }
        }
        Some((res, best.unwrap()))
    }

    // PV の局面で弟の手を長男と並行に読むときの、値の見積もり。窓の外なら並行には読まない
    fn split_estimate(&self, estimate: Option<i16>, alpha: i16, beta: i16) -> Option<i16> {
        if !self.params.split_pv {
            return None;
        }
        estimate.filter(|&v| alpha < v && v < beta - 1)
    }

    // think_impl の局面の手 v のうち start 番目以降を、組のスレッドで分担して読む
    #[allow(clippy::too_many_arguments)]
    fn split_inner(
        &mut self,
        v: &[(Board, Hand, i32, i16)],
        (alpha, beta): (i16, i16),
        depth: i32,
        res: i16,
        start: usize,
        pv_node: bool,
        cut_node: bool,
        estimate: Option<i16>,
    ) -> Option<(i16, Hand)> {
        let moves = v
            .iter()
            .map(|&(board, _, _, eval_score)| SplitMove { board, eval_score })
            .collect();
        let args = SplitArgs {
            kind: SplitKind::Inner { pv_node, cut_node },
            alpha,
            beta,
            depth,
            res,
            start,
            wait: if cut_node {
                self.params.split_cut_wait
            } else {
                0
            },
        };
        let split = match estimate {
            Some(estimate) => self.search_split_pv(moves, args, estimate),
            None => self.search_split(moves, args),
        };
        if !split.complete {
            return None;
        }
        let best = v[split.best].1;
        if split.res >= beta {
            self.update_history(&v[..split.best], best, depth);
        }
        Some((split.res, best))
    }

    // 2 番目以降の手（i 番目、子局面の評価値が eval_score）を読むか、読むならどの深さまで読むかを決める
    fn late_move(&self, i: usize, eval_score: i16, alpha: i16, depth: i32, pv_node: bool, cut_node: bool) -> LateMove {
        let scale = self.evaluator.score_scale() as f32;
        let depth_plies = depth / DEPTH_SCALE;
        let null_window = !pv_node;
        // late move pruning: 浅い局面では、後ろの方の手を読まない
        if self.params.lmp_count > 0
            && null_window
            && depth_plies <= self.params.lmp_max_depth
            && i >= self.params.lmp_count + depth_plies as usize
        {
            return LateMove::Stop;
        }
        // futility pruning: 評価値が α より十分低い手は読まない
        if self.params.futility_margin > 0.0 && null_window && depth_plies <= self.params.futility_max_depth {
            let futility = -eval_score as i32 + (self.params.futility_margin * scale) as i32 * depth_plies;
            if futility <= alpha as i32 {
                return LateMove::Prune(futility as i16);
            }
        }
        let gap = alpha as i32 + eval_score as i32;
        let reduce = if gap > (self.params.reduce_margin3 * scale) as i32 {
            4 * DEPTH_SCALE
        } else if gap > (self.params.reduce_margin2 * scale) as i32 {
            3 * DEPTH_SCALE
        } else if gap > (self.params.reduce_margin1 * scale) as i32 {
            2 * DEPTH_SCALE
        } else {
            DEPTH_SCALE
        };
        // 後ろの手ほど良い手である見込みが小さいので、さらに浅く読む
        let mut reduce = reduce;
        if self.params.lmr_log_divisor > 0.0 {
            let extra = ((depth / DEPTH_SCALE) as f32).ln() * ((i + 1) as f32).ln() / self.params.lmr_log_divisor;
            reduce += extra as i32 * DEPTH_SCALE;
        } else if self.params.lmr_move_count > 0 && i >= self.params.lmr_move_count {
            reduce += DEPTH_SCALE;
        }
        if self.params.cut_node_reduction && cut_node {
            reduce += DEPTH_SCALE;
        }
        if self.params.lmr_pv_less && pv_node {
            reduce = max(DEPTH_SCALE, reduce - DEPTH_SCALE);
        }
        LateMove::Search(max(
            (2 * DEPTH_SCALE).min(depth - DEPTH_SCALE),
            depth - reduce,
        ))
    }

    // βカットを起こした手の history を増やし、その前に読んだ手の history を減らす
    fn update_history(&mut self, searched: &[(Board, Hand, i32, i16)], cut_move: Hand, depth: i32) {
        if self.params.history_weight <= 0.0 {
            return;
        }
        let d = depth / DEPTH_SCALE;
        let bonus = (d * d * 32).min(4096);
        self.history.update(cut_move, bonus);
        for &(_, hand, _, _) in searched {
            self.history.update(hand, -bonus);
        }
    }

    // ProbCut: 浅い探索の値から、この局面の値が窓の外になると予想できるなら、その境界値を返す
    fn probcut(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
        cut_node: bool,
    ) -> Option<Option<i16>> {
        let depth_plies = depth / DEPTH_SCALE;
        let shallow = probcut_shallow_depth(depth_plies);
        let scale = self.evaluator.score_scale() as f32;
        let sigma = (probcut_sigma(depth_plies, popcnt(board.empty())) + self.params.probcut_sigma_offset) * scale;
        let static_eval = self.evaluator.eval(board);
        let t = if static_eval <= alpha {
            self.params.probcut_t_low
        } else {
            self.params.probcut_t
        };
        let margin = ((t * sigma) as i16).max(1);
        // 評価値が窓のどちら側にあるかで、試す向きを決める
        if static_eval >= beta {
            let bound = beta.saturating_add(margin);
            if bound >= self.evaluator.score_max() {
                return Some(None);
            }
            let v = if shallow <= 0 {
                static_eval
            } else {
                self.think_node(
                    board,
                    bound - 1,
                    bound,
                    passed,
                    shallow * DEPTH_SCALE,
                    cut_node,
                )?
                .0
            };
            if v >= bound {
                return Some(Some(beta));
            }
        } else if static_eval <= alpha {
            let bound = alpha.saturating_sub(margin);
            if bound <= self.evaluator.score_min() {
                return Some(None);
            }
            let v = if shallow <= 0 {
                static_eval
            } else {
                self.think_node(
                    board,
                    bound,
                    bound + 1,
                    passed,
                    shallow * DEPTH_SCALE,
                    cut_node,
                )?
                .0
            };
            if v <= bound {
                return Some(Some(alpha));
            }
        }
        Some(None)
    }

    pub fn think(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
    ) -> Option<(i16, Option<Hand>)> {
        self.think_node(board, alpha, beta, passed, depth, false)
    }

    // cut_node: βカットが起きると見込まれる局面か（Stockfish の cutNode）
    fn think_node(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
        cut_node: bool,
    ) -> Option<(i16, Option<Hand>)> {
        self.node_count += 1;
        if depth <= 0 {
            let res = self.evaluator.eval(board);
            return Some((res, None));
        }
        let null_window = beta as i32 - alpha as i32 <= 1;
        let try_probcut = self.params.probcut && null_window && depth >= self.params.probcut_min_depth * DEPTH_SCALE;
        if depth
            <= if self.reduce_shallow {
                DEPTH_SCALE
            } else {
                3 * DEPTH_SCALE
            }
        {
            if try_probcut {
                if let Some(v) = self.probcut(board, alpha, beta, passed, depth, cut_node)? {
                    return Some((v, None));
                }
            }
            let (res, best) = self.think_naive(board, alpha, beta, passed, depth)?;
            Some((res, Some(best)))
        } else {
            if depth > 8 * DEPTH_SCALE {
                if let Some(t) = &self.timer {
                    if !t.is_ok() {
                        return None;
                    }
                }
            }
            if let Some(p) = &self.parallel
                && p.aborted(depth)
            {
                return None;
            }
            let min_cache_depth = 4 * DEPTH_SCALE;
            let mut estimate = None;
            let (lower, upper, old_best) = if depth >= min_cache_depth {
                match self.cache.get(board) {
                    Some(entry) => {
                        if entry.lower == entry.upper {
                            estimate = Some(entry.lower);
                        }
                        if entry.depth >= depth {
                            (entry.lower, entry.upper, entry.best.unpack())
                        } else {
                            (
                                self.evaluator.score_min(),
                                self.evaluator.score_max(),
                                entry.best.unpack(),
                            )
                        }
                    }
                    None => (self.evaluator.score_min(), self.evaluator.score_max(), None),
                }
            } else {
                (self.evaluator.score_min(), self.evaluator.score_max(), None)
            };
            let new_alpha = alpha.max(lower);
            let new_beta = beta.min(upper);
            if new_alpha >= new_beta {
                return if alpha >= upper {
                    Some((upper, old_best))
                } else {
                    Some((lower, old_best))
                };
            }
            if try_probcut {
                if let Some(v) = self.probcut(board, new_alpha, new_beta, passed, depth, cut_node)? {
                    if self.params.probcut_store_tt {
                        let (lower, upper) = if v >= new_beta {
                            (v, self.evaluator.score_max())
                        } else {
                            (self.evaluator.score_min(), v)
                        };
                        self.cache.update(EvalCache {
                            board,
                            lower,
                            upper,
                            generation: self.cache_generation,
                            depth,
                            best: old_best.into(),
                        });
                    }
                    return Some((v, old_best));
                }
            }
            // IIR: 置換表に最善手が無い深い局面は、手の順序が悪いので浅く読む
            let depth = if self.params.iir_min_depth > 0
                && old_best.is_none()
                && depth >= self.params.iir_min_depth * DEPTH_SCALE
            {
                depth - DEPTH_SCALE
            } else {
                depth
            };
            let (res, best) = self.think_impl(
                board, new_alpha, new_beta, passed, old_best, depth, cut_node, estimate,
            )?;
            if depth >= min_cache_depth {
                let range = if res <= new_alpha {
                    (self.evaluator.score_min(), res)
                } else if res >= new_beta {
                    (res, self.evaluator.score_max())
                } else {
                    (res, res)
                };
                let entry = EvalCache {
                    board,
                    lower: range.0,
                    upper: range.1,
                    generation: self.cache_generation,
                    depth,
                    best: Some(best).into(),
                };
                self.cache.update(entry);
            }
            Some((res, Some(best)))
        }
    }

    pub fn think_with_move(
        &mut self,
        board: Board,
        mut alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
    ) -> Option<(i16, Hand)> {
        let (score, hand) = self.think(board, alpha, beta, passed, depth)?;

        if let Some(b) = hand {
            return Some((score, b));
        }

        let mut current_score = self.evaluator.score_min() - 1;
        let mut current_hand = None;
        let mut pass = true;
        for (next, hand) in board.next_iter() {
            let s = -self
                .think(next, -beta, -alpha, false, depth - DEPTH_SCALE)?
                .0;
            if s > current_score {
                current_hand = Some(hand);
                current_score = s;
                alpha = max(alpha, current_score);
            }
            pass = false;
        }
        if pass {
            Some((score, Hand::Pass))
        } else {
            Some((score, current_hand.unwrap()))
        }
    }

    // ルート局面の探索。root_moves の手を順に PVS で探索し、最善手を先頭に移す。
    // 時間切れのときは、探索を終えた範囲で先頭の手より良いと分かった手があれば、それを Aborted に入れて返す
    fn search_root(
        &mut self,
        root_moves: &mut [RootMove],
        alpha: i16,
        beta: i16,
        depth: i32,
        // 値の見積もり
        estimate: Option<i16>,
    ) -> RootSearchResult {
        if let Some(estimate) = self.split_estimate(estimate, alpha, beta)
            && self.should_split(root_moves.len(), depth)
        {
            return self.split_root(root_moves, alpha, beta, depth, None, Some(estimate));
        }
        let mut current_alpha = alpha;
        let mut best_score = self.evaluator.score_min() - 1;
        let mut best_index = 0;
        // 先頭の手の値が窓の中（fail low していない）と分かっているか
        let mut first_ok = false;
        for i in 0..root_moves.len() {
            let next = root_moves[i].board;
            let score = if i == 0 {
                match self.think(next, -beta, -current_alpha, false, depth - DEPTH_SCALE) {
                    Some((v, _)) => -v,
                    None => return RootSearchResult::Aborted(None),
                }
            } else {
                let partial = |root_moves: &[RootMove], best_index: usize| {
                    if first_ok && best_index != 0 {
                        Some((best_score, root_moves[best_index].hand))
                    } else {
                        None
                    }
                };
                // ルートは PV の局面なので、弟の子局面はβカットが起きる見込み（cut node）
                let v = match self.think_node(
                    next,
                    -current_alpha - 1,
                    -current_alpha,
                    false,
                    depth - DEPTH_SCALE,
                    true,
                ) {
                    Some((v, _)) => -v,
                    None => return RootSearchResult::Aborted(partial(root_moves, best_index)),
                };
                if v > current_alpha && v < beta {
                    match self.think(next, -beta, -v, false, depth - DEPTH_SCALE) {
                        Some((v, _)) => -v,
                        None => {
                            // null window の探索で、今の最善手より良いことは分かっている
                            if first_ok {
                                return RootSearchResult::Aborted(Some((v, root_moves[i].hand)));
                            }
                            return RootSearchResult::Aborted(None);
                        }
                    }
                } else {
                    v
                }
            };
            root_moves[i].score = score;
            if i == 0 {
                first_ok = score > alpha;
            }
            if score > best_score {
                best_score = score;
                best_index = i;
            }
            if score > current_alpha {
                current_alpha = score;
            }
            if score >= beta {
                break;
            }
            if i == 0 && self.should_split(root_moves.len() - 1, depth) {
                return self.split_root(root_moves, alpha, beta, depth, Some(score), None);
            }
        }
        Self::finish_root(root_moves, best_score, best_index)
    }

    // ルートの手を組のスレッドで分担して読む。eldest は、読み終えていれば長男の値
    fn split_root(
        &mut self,
        root_moves: &mut [RootMove],
        alpha: i16,
        beta: i16,
        depth: i32,
        eldest: Option<i16>,
        estimate: Option<i16>,
    ) -> RootSearchResult {
        let moves = root_moves
            .iter()
            .map(|m| SplitMove {
                board: m.board,
                eval_score: 0,
            })
            .collect();
        let args = SplitArgs {
            kind: SplitKind::Root,
            alpha: eldest.map_or(alpha, |v| alpha.max(v)),
            beta,
            depth,
            res: eldest.unwrap_or(self.evaluator.score_min() - 1),
            start: 1,
            wait: 0,
        };
        let split = match estimate {
            Some(estimate) => self.search_split_pv(moves, args, estimate),
            None => self.search_split(moves, args),
        };
        if !split.complete {
            // 先頭の手の値が窓の中と分かっていて、それより良い手があれば使う
            let first_ok = eldest.or(split.scores[0]).is_some_and(|v| v > alpha);
            let partial = (first_ok && split.best != 0).then(|| (split.res, root_moves[split.best].hand));
            return RootSearchResult::Aborted(partial);
        }
        for (m, score) in root_moves.iter_mut().zip(split.scores) {
            if let Some(score) = score {
                m.score = score;
            }
        }
        Self::finish_root(root_moves, split.res, split.best)
    }

    fn finish_root(root_moves: &mut [RootMove], best_score: i16, best_index: usize) -> RootSearchResult {
        // 最善手を先頭に、残りは前の値の順に並べる
        root_moves[..=best_index].rotate_right(1);
        root_moves[1..].sort_by(|a, b| b.score.cmp(&a.score));
        RootSearchResult::Complete(best_score, root_moves[0].hand)
    }

    pub fn iterative_think(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        min_depth: i32,
        thread_id: usize,
    ) -> (i16, Hand, i8) {
        if !self.params.aspiration && !self.params.use_partial_iteration {
            return self.iterative_think_legacy(board, alpha, beta, passed, min_depth, thread_id);
        }
        let mut root_moves: Vec<RootMove> = board
            .next_iter()
            .map(|(next, hand)| RootMove {
                hand,
                board: next,
                score: -self.evaluator.eval(next),
            })
            .collect();
        if root_moves.is_empty() {
            // パスの局面は以前と同じ探索で扱う
            return self.iterative_think_legacy(board, alpha, beta, passed, min_depth, thread_id);
        }
        root_moves.sort_by(|a, b| b.score.cmp(&a.score));

        let max_depth = 60;
        let mut current_depth = min_depth;
        // 最初の深さは時間切れにならない（時間を見るのは深さ 9 以上）
        let (mut score, mut hand) = match self.search_root(&mut root_moves, alpha, beta, min_depth * DEPTH_SCALE, None)
        {
            RootSearchResult::Complete(score, hand) => (score, hand),
            RootSearchResult::Aborted(_) => panic!("the first iteration must not be aborted"),
        };
        // 深さごとの結果。aspiration window の中心には、手番による偏りが同じ 2 手前の値を使う
        let mut scores_by_depth = vec![None; max_depth as usize + 1];
        scores_by_depth[min_depth as usize] = Some(score);

        if !self.timer.as_ref().is_none_or(|t| t.is_ok()) {
            return (score, hand, current_depth as i8);
        }

        let skip_size = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
        let skip_phase = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];
        let scale = self.evaluator.score_scale();

        for depth in (min_depth + 1)..=max_depth {
            if thread_id > 0 && self.params.smp_skip_depths {
                let idx = (thread_id - 1) % 20;
                if ((depth + skip_phase[idx]) / skip_size[idx]) % 2 == 1 {
                    continue;
                }
            }
            let center = scores_by_depth[depth as usize - 2].unwrap_or(score);
            let mut delta = self.params.aspiration_delta.max(1) * scale;
            let (mut a, mut b) = if self.params.aspiration && depth >= 6 {
                (
                    center.saturating_sub(delta).max(alpha),
                    center.saturating_add(delta).min(beta),
                )
            } else {
                (alpha, beta)
            };
            loop {
                match self.search_root(&mut root_moves, a, b, depth * DEPTH_SCALE, Some(center)) {
                    RootSearchResult::Complete(s, h) => {
                        if s <= a && a > alpha {
                            // fail low: 下に広げる。上端は今の値の少し上まで縮める
                            b = (a + b) / 2;
                            a = s.saturating_sub(delta).max(alpha);
                            delta = delta.saturating_add(delta / 2 + scale);
                        } else if s >= b && b < beta {
                            // fail high: 上に広げる
                            b = s.saturating_add(delta).min(beta);
                            delta = delta.saturating_add(delta / 2 + scale);
                            // fail high した手は先頭に来ている
                            if self.params.use_partial_iteration {
                                hand = h;
                            }
                        } else {
                            score = s;
                            hand = h;
                            current_depth = depth;
                            scores_by_depth[depth as usize] = Some(s);
                            if self
                                .parallel
                                .as_ref()
                                .is_some_and(|p| p.reached_target(depth))
                            {
                                return (score, hand, current_depth as i8);
                            }
                            break;
                        }
                    }
                    RootSearchResult::Aborted(partial) => {
                        if self.params.use_partial_iteration {
                            if let Some((s, h)) = partial {
                                score = s;
                                hand = h;
                            }
                        }
                        return (score, hand, current_depth as i8);
                    }
                }
            }
        }
        (score, hand, current_depth as i8)
    }

    fn iterative_think_legacy(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        min_depth: i32,
        thread_id: usize,
    ) -> (i16, Hand, i8) {
        let max_depth = 60;
        let mut current_depth = min_depth;

        let (mut score, mut hand) = self
            .think_with_move(board, alpha, beta, passed, min_depth)
            .unwrap();

        if !self.timer.as_ref().is_none_or(|t| t.is_ok()) {
            return (score, hand, current_depth as i8);
        }

        let skip_size = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
        let skip_phase = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];

        for depth in (min_depth + 1)..=max_depth {
            if thread_id > 0 {
                let idx = (thread_id - 1) % 20;
                if ((depth + skip_phase[idx]) / skip_size[idx]) % 2 == 1 {
                    continue;
                }
            }
            let t = match self.think_with_move(board, alpha, beta, passed, depth * DEPTH_SCALE) {
                Some(t) => t,
                _ => return (score, hand, current_depth as i8),
            };
            score = t.0;
            hand = t.1;
            current_depth = depth;
            if self
                .parallel
                .as_ref()
                .is_some_and(|p| p.reached_target(depth))
            {
                break;
            }
        }
        (score, hand, current_depth as i8)
    }
}

#[derive(Clone, Copy)]
struct RootMove {
    hand: Hand,
    board: Board,
    score: i16,
}

enum RootSearchResult {
    // 探索を終えたときの値と最善手
    Complete(i16, Hand),
    // 時間切れ。途中までの探索で今の最善手より良いと分かった手があれば、その値と手
    Aborted(Option<(i16, Hand)>),
}

pub fn think_parallel<Eval: Evaluator>(
    searcher: &Searcher<Eval>,
    board: Board,
    alpha: i16,
    beta: i16,
    passed: bool,
) -> (i16, Hand, i8, usize) {
    think_parallel_with_threads(searcher, board, alpha, beta, passed, num_cpus::get())
}

/// `threads` スレッドで探索する。返り値は（評価値、最善手、深さ、ノード数）。
/// 並列化の方法（lazy SMP・YBWC・その組み合わせ）は `MidgameParams::smp_team_size` で決まる
pub fn think_parallel_with_threads<Eval: Evaluator>(
    searcher: &Searcher<Eval>,
    board: Board,
    alpha: i16,
    beta: i16,
    passed: bool,
    threads: usize,
) -> (i16, Hand, i8, usize) {
    think_parallel_impl(searcher, board, alpha, beta, passed, threads, None)
}

/// `think_parallel_with_threads` と同じだが、どれかの組が深さ `target_depth`（手数）以上を読み終えたら
/// 全スレッドの探索を終える（並列化の速さを、同じ深さに届くまでの時間で比べるため）
pub fn think_parallel_to_depth<Eval: Evaluator>(
    searcher: &Searcher<Eval>,
    board: Board,
    alpha: i16,
    beta: i16,
    passed: bool,
    threads: usize,
    target_depth: i32,
) -> (i16, Hand, i8, usize) {
    think_parallel_impl(
        searcher,
        board,
        alpha,
        beta,
        passed,
        threads,
        Some(target_depth),
    )
}

fn think_parallel_impl<Eval: Evaluator>(
    searcher: &Searcher<Eval>,
    board: Board,
    alpha: i16,
    beta: i16,
    passed: bool,
    threads: usize,
    target_depth: Option<i32>,
) -> (i16, Hand, i8, usize) {
    let threads = threads.max(1);
    let team_size = match searcher.params.smp_team_size {
        0 => threads,
        size => size.min(threads),
    };
    let stop = Arc::new(AtomicBool::new(false));
    // 組どうしで手伝うなら全スレッドで1つの置き場を、そうでなければ組ごとの置き場を使う。
    // スレッド数が割り切れないときは、最後の組が小さくなる
    let share_size = if searcher.params.smp_share {
        threads
    } else {
        team_size
    };
    let teams: Vec<Arc<Team>> = (0..threads)
        .step_by(share_size)
        .map(|start| Team::new(share_size.min(threads - start), team_size, stop.clone()))
        .collect();
    thread::scope(|s| {
        let mut handles = Vec::new();
        for i in 0..threads {
            let team = &teams[i / share_size];
            handles.push(s.spawn(move || {
                let mut ctx = searcher.clone();
                if team_size > 1 || target_depth.is_some() {
                    ctx.join_team(team.clone(), i % share_size, target_depth);
                }
                let mut result = None;
                if i % team_size == 0 {
                    result = Some(ctx.iterative_think(board, alpha, beta, passed, 3, i / team_size));
                    team.finish();
                }
                if team_size > 1 {
                    ctx.help_team();
                }
                (result, ctx.node_count)
            }));
        }
        let all: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let node_count = all.iter().map(|r| r.1).sum();
        // 組ごとの結果
        let results: Vec<_> = all.into_iter().filter_map(|r| r.0).collect();
        let (score, hand, depth) = if searcher.params.thread_voting {
            vote_threads(&results, searcher.evaluator.score_scale())
        } else {
            // 最も深く読んだ組の結果（同じ深さなら番号の小さい組）
            let mut best = 0;
            for (i, r) in results.iter().enumerate() {
                if r.2 > results[best].2 {
                    best = i;
                }
            }
            (results[best].0, results[best].1, results[best].2)
        };
        (score, hand, depth, node_count)
    })
}

// Stockfish のスレッドの投票。各スレッドが自分の最善手に（評価値 - 最低の評価値 + 1 石）× 深さ を投票し、
// 得票の最も多い手を選ぶ。値と深さはその手を選んだスレッドのうち最も深く読んだものを使う
fn vote_threads(results: &[(i16, Hand, i8)], scale: i16) -> (i16, Hand, i8) {
    let min_score = results.iter().map(|r| r.0).min().unwrap() as i64;
    let mut votes: Vec<(Hand, i64)> = Vec::new();
    for &(score, hand, depth) in results {
        let weight = (score as i64 - min_score + scale as i64) * depth as i64;
        match votes.iter_mut().find(|v| v.0 == hand) {
            Some(v) => v.1 += weight,
            None => votes.push((hand, weight)),
        }
    }
    // 同じ得票なら先に出た手（番号の小さいスレッドの手）
    let mut best_hand = votes[0].0;
    let mut best_votes = votes[0].1;
    for &(hand, v) in &votes[1..] {
        if v > best_votes {
            best_hand = hand;
            best_votes = v;
        }
    }
    let mut best: Option<(i16, Hand, i8)> = None;
    for &(score, hand, depth) in results {
        if hand == best_hand && best.is_none_or(|b| depth > b.2) {
            best = Some((score, hand, depth));
        }
    }
    best.unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern_eval::*;
    use crate::test_util::*;

    #[test]
    fn test_legacy_disables_all_techniques() {
        let p = MidgameParams::legacy();
        assert!(!p.probcut);
        assert!(!p.aspiration);
        assert!(!p.use_partial_iteration);
        assert!(!p.naive_ordering);
        assert_eq!(p.lmr_move_count, 0);
        assert_eq!(p.smp_team_size, 1);
    }

    #[test]
    fn test_parse_params() {
        assert_eq!(
            MidgameParams::parse("legacy").unwrap(),
            MidgameParams::legacy()
        );
        assert_eq!(
            MidgameParams::parse("default").unwrap(),
            MidgameParams::default()
        );
        let p = MidgameParams::parse("probcut = false, aspiration_delta = 5").unwrap();
        assert!(!p.probcut);
        assert_eq!(p.aspiration_delta, 5);
        assert!(MidgameParams::parse("unknown_field = 1").is_err());
    }

    #[test]
    fn test_probcut_shallow_depth() {
        for depth in 2..=60 {
            let shallow = probcut_shallow_depth(depth);
            assert!(shallow >= 0 && shallow < depth);
            // 手番による評価値の偏りを打ち消すため、深さの差は偶数
            assert_eq!((depth - shallow) % 2, 0);
            assert!(probcut_sigma(depth, 30) > 0.0);
        }
    }

    // 浅く読む手や枝刈りが無ければ、どの並列化でも、逐次の探索と同じ値になる
    #[test]
    fn test_ybwc_matches_serial() {
        let evaluator = Arc::new(PatternLinearEvaluator::load(&workspace_path("table-220710")).unwrap());
        let full_width = MidgameParams {
            probcut: false,
            lmr_move_count: 0,
            reduce_margin1: 1000.0,
            reduce_margin2: 1000.0,
            reduce_margin3: 1000.0,
            split_min_depth: 4,
            // 目標より深い反復の結果が、置換表を通して混ざらないようにする
            smp_skip_depths: false,
            ..Default::default()
        };
        let search = |board: Board, team_size: usize, threads: usize, depth: i32| {
            let searcher = Searcher {
                evaluator: evaluator.clone(),
                cache: Arc::new(EvalCacheTable::new(256, 1024)),
                timer: None,
                node_count: 0,
                cache_generation: 0,
                params: MidgameParams {
                    smp_team_size: team_size,
                    split_eager: threads / 2 % 3,
                    split_pv: threads % 4 != 0,
                    smp_share: threads != 6,
                    ..full_width.clone()
                },
                history: Default::default(),
                reduce_shallow: false,
                parallel: None,
            };
            think_parallel_to_depth(
                &searcher,
                board,
                evaluator.score_min(),
                evaluator.score_max(),
                false,
                threads,
                depth,
            )
        };
        let mut board = Board::initial_state();
        for i in 0..24 {
            let moves: Vec<_> = board.next_iter().collect();
            if moves.is_empty() {
                board = board.pass_unchecked();
                continue;
            }
            if i >= 6 {
                let serial = search(board, 1, 1, 8);
                for (threads, team_size) in [(2, 0), (4, 0), (5, 0), (6, 0), (6, 3), (7, 3)] {
                    let parallel = search(board, team_size, threads, 8);
                    assert_eq!(
                        serial.0, parallel.0,
                        "value differs at move {i} ({threads} threads, team {team_size})"
                    );
                    // 返した手が、その値を実現する手である
                    let next = board.play_hand(parallel.1).unwrap();
                    if next.mobility_bits() != 0 {
                        assert_eq!(
                            -search(next, 1, 1, 7).0,
                            parallel.0,
                            "wrong move at move {i} ({threads} threads, team {team_size})"
                        );
                    }
                }
            }
            board = moves[(i * 7 + 3) % moves.len()].0;
        }
    }

    // 時間切れやスレッド数の端数があっても、合法手を返して終わる
    #[test]
    fn test_parallel_modes_with_timer() {
        let evaluator = Arc::new(PatternLinearEvaluator::load(&workspace_path("table-220710")).unwrap());
        let mut board = Board::initial_state();
        for i in 0..30 {
            let Some((next, _)) = board.next_iter().nth(i % 2).or(board.next_iter().next()) else {
                board = board.pass_unchecked();
                continue;
            };
            for (threads, team_size) in [(8, 0), (8, 1), (8, 4), (7, 3), (1, 0)] {
                let searcher = Searcher {
                    evaluator: evaluator.clone(),
                    cache: Arc::new(EvalCacheTable::new(64, 1024)),
                    timer: Some(Timer {
                        period: Instant::now(),
                        time_limit: 10,
                    }),
                    node_count: 0,
                    cache_generation: 0,
                    params: MidgameParams {
                        smp_team_size: team_size,
                        ..Default::default()
                    },
                    history: Default::default(),
                    reduce_shallow: false,
                    parallel: None,
                };
                let (_, hand, _, _) = think_parallel_with_threads(
                    &searcher,
                    board,
                    evaluator.score_min(),
                    evaluator.score_max(),
                    false,
                    threads,
                );
                assert!(board.play_hand(hand).is_some());
            }
            board = next;
        }
    }
}
