use crate::board::*;

pub trait Evaluator: Send + Sync {
    fn eval(&self, board: Board) -> i16;
    /// `eval` と同じ値を返す。`mobility` は `board.mobility_bits()` の値で、
    /// 呼ぶ側で計算済みのときに渡して計算を省く
    fn eval_with_mobility(&self, board: Board, mobility: u64) -> i16 {
        debug_assert_eq!(mobility, board.mobility_bits());
        self.eval(board)
    }
    fn score_scale(&self) -> i16;
    fn score_max(&self) -> i16;
    fn score_min(&self) -> i16;
}
