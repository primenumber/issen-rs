use crate::board::*;

pub trait Evaluator: Send + Sync + 'static {
    fn eval(&self, board: Board) -> i16;
    /// `eval` と同じ値を返す。`mobility` は `board.mobility_bits()` の値で、
    /// 呼ぶ側で計算済みのときに渡して計算を省く
    fn eval_with_mobility(&self, board: Board, mobility: u64) -> i16 {
        debug_assert_eq!(mobility, board.mobility_bits());
        self.eval(board)
    }
    /// `board` の子局面それぞれの評価値を `scores` に書く。
    /// `children[i]` は子局面とその着手可能位置（`mobility_bits()` の値）の組で、
    /// `scores[i]` は `eval_with_mobility(children[i].0, children[i].1)` と同じ値になる
    fn eval_children(&self, board: Board, children: &[(Board, u64)], scores: &mut [i16]) {
        let _ = board;
        for (score, &(child, mobility)) in scores.iter_mut().zip(children.iter()) {
            *score = self.eval_with_mobility(child, mobility);
        }
    }
    fn score_scale(&self) -> i16;
    fn score_max(&self) -> i16;
    fn score_min(&self) -> i16;
}
