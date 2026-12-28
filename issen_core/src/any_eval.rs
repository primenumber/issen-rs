use crate::board::*;
use crate::eval::*;
use crate::pattern_eval::*;
use crate::pattern_mlp_eval::*;
use std::path::Path;

/// 実行時に選べる評価関数。ディレクトリの中身で種類を決める
/// （`pattern_mlp.json` があれば PatternMLP、無ければパターンの線形和）。
/// 種類の分岐は毎回同じ向きなので予測が当たる
pub enum AnyEvaluator {
    Pattern(PatternLinearEvaluator),
    PatternMlp(PatternMlpEvaluator),
}

impl AnyEvaluator {
    pub fn load(path: &Path) -> Option<Self> {
        if !path.exists() {
            eprintln!("evaluator directory not found: {}", path.display());
            return None;
        }
        if path.join("pattern_mlp.json").exists() {
            Some(AnyEvaluator::PatternMlp(PatternMlpEvaluator::load(path)?))
        } else {
            Some(AnyEvaluator::Pattern(PatternLinearEvaluator::load(path)?))
        }
    }
}

macro_rules! dispatch {
    ($self:expr, $e:ident => $body:expr) => {
        match $self {
            AnyEvaluator::Pattern($e) => $body,
            AnyEvaluator::PatternMlp($e) => $body,
        }
    };
}

impl Evaluator for AnyEvaluator {
    #[inline]
    fn eval(&self, board: Board) -> i16 {
        dispatch!(self, e => e.eval(board))
    }

    #[inline]
    fn eval_with_mobility(&self, board: Board, mobility: u64) -> i16 {
        dispatch!(self, e => e.eval_with_mobility(board, mobility))
    }

    #[inline]
    fn eval_children(&self, board: Board, children: &[(Board, u64)], scores: &mut [i16]) {
        dispatch!(self, e => e.eval_children(board, children, scores))
    }

    fn score_scale(&self) -> i16 {
        dispatch!(self, e => e.score_scale())
    }

    fn score_max(&self) -> i16 {
        dispatch!(self, e => e.score_max())
    }

    fn score_min(&self) -> i16 {
        dispatch!(self, e => e.score_min())
    }
}
