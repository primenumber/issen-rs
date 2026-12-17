use crate::board::*;
use crate::eval::*;
use crate::hand::*;
use crate::table::*;
use arrayvec::ArrayVec;
use std::cmp::max;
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

pub struct Searcher<Eval: Evaluator> {
    pub evaluator: Arc<Eval>,
    pub cache: Arc<EvalCacheTable>,
    pub timer: Option<Timer>,
    pub node_count: usize,
    pub cache_generation: u32,
    /// 深さ2・3の探索でも、評価値で手を並べ、見込みの薄い手を浅く読む
    /// （完全読みの手の並べ替え用。false なら深さ4以上だけ）
    pub reduce_shallow: bool,
}

impl<Eval: Evaluator> Clone for Searcher<Eval> {
    fn clone(&self) -> Self {
        Searcher::<Eval> {
            evaluator: self.evaluator.clone(),
            cache: self.cache.clone(),
            timer: self.timer.clone(),
            node_count: self.node_count.clone(),
            cache_generation: self.cache_generation.clone(),
            reduce_shallow: self.reduce_shallow,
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
        for (i, (next, pos)) in board.next_iter().enumerate() {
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
    ) -> Option<(i16, Hand)> {
        const MAX_NEXT_COUNT: usize = 32;
        let use_eval_depth = if self.reduce_shallow { 2 } else { 4 };
        // 子局面とその着手可能位置
        let mut children = ArrayVec::<(Board, u64), MAX_NEXT_COUNT>::new();
        let mut hands = ArrayVec::<Hand, MAX_NEXT_COUNT>::new();
        for (next, pos) in board.next_iter() {
            children.push((next, next.mobility_bits()));
            hands.push(pos);
        }
        let mut eval_scores = [0i16; MAX_NEXT_COUNT];
        if depth >= use_eval_depth * DEPTH_SCALE {
            self.evaluator
                .eval_children(board, &children, &mut eval_scores[..children.len()]);
        }
        let mut v = ArrayVec::<_, MAX_NEXT_COUNT>::new();
        for ((&(next, next_mobility), &pos), &eval_score) in children.iter().zip(hands.iter()).zip(eval_scores.iter()) {
            let bonus = if Some(pos) == old_best {
                -16 * self.evaluator.score_scale()
            } else {
                0
            };
            let weighted_mobility = weighted_mobility_from_bits(next_mobility);
            v.push((
                next,
                pos,
                bonus + weighted_mobility as i16 * self.evaluator.score_scale() + eval_score,
                eval_score,
            ));
        }
        v.sort_by(|a, b| (a.2, a.3).cmp(&(b.2, b.3)));
        let mut res = self.evaluator.score_min();
        let mut best = None;
        for (i, &(next, pos, _, eval_score)) in v.iter().enumerate() {
            if i == 0 {
                res = -self
                    .think(next, -beta, -alpha, false, depth - DEPTH_SCALE)?
                    .0;
                best = Some(pos);
            } else {
                let reduce = if -eval_score < alpha - 8 * self.evaluator.score_scale() {
                    4 * DEPTH_SCALE
                } else if -eval_score < alpha - 5 * self.evaluator.score_scale() {
                    3 * DEPTH_SCALE
                } else if -eval_score < alpha - 3 * self.evaluator.score_scale() {
                    2 * DEPTH_SCALE
                } else {
                    DEPTH_SCALE
                };
                let next_depth = max((2 * DEPTH_SCALE).min(depth - DEPTH_SCALE), depth - reduce);
                let tmp = -self.think(next, -alpha - 1, -alpha, false, next_depth)?.0;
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
            alpha = alpha.max(res);
            if alpha >= beta {
                return Some((res, best.unwrap()));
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

    pub fn think(
        &mut self,
        board: Board,
        alpha: i16,
        beta: i16,
        passed: bool,
        depth: i32,
    ) -> Option<(i16, Option<Hand>)> {
        self.node_count += 1;
        if depth <= 0 {
            let res = self.evaluator.eval(board);
            Some((res, None))
        } else if depth <= if self.reduce_shallow { DEPTH_SCALE } else { 3 * DEPTH_SCALE } {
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
            let min_cache_depth = 4 * DEPTH_SCALE;
            let (lower, upper, old_best) = if depth >= min_cache_depth {
                match self.cache.get(board) {
                    Some(entry) => {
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
            let (res, best) = self.think_impl(board, new_alpha, new_beta, passed, old_best, depth)?;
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

    pub fn iterative_think(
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

        if !self.timer.as_ref().unwrap().is_ok() {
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
        }
        (score, hand, current_depth as i8)
    }
}

pub fn think_parallel<Eval: Evaluator>(
    searcher: &Searcher<Eval>,
    board: Board,
    alpha: i16,
    beta: i16,
    passed: bool,
) -> (i16, Hand, i8, usize) {
    thread::scope(|s| {
        let mut handles = Vec::new();
        for i in 0..num_cpus::get() {
            handles.push(s.spawn(move || {
                let mut ctx = searcher.clone();
                let (score, hand, depth) = ctx.iterative_think(board, alpha, beta, passed, 3, i);
                (score, hand, depth, ctx.node_count)
            }));
        }
        let mut result_depth = 0;
        let mut result_score = None;
        let mut result_hand = None;
        let mut result_node_count = 0;
        for h in handles {
            let (tscore, thand, tdepth, node_count) = h.join().unwrap();
            result_node_count += node_count;
            if tdepth > result_depth {
                result_depth = tdepth;
                result_score = Some(tscore);
                result_hand = Some(thand);
            }
        }
        (
            result_score.unwrap(),
            result_hand.unwrap(),
            result_depth,
            result_node_count,
        )
    })
}
