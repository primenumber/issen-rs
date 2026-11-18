use crate::pattern_eval::*;
use crate::search::*;
use crate::setup::*;
use std::path::PathBuf;

/// ワークスペースのルートからの相対パスを解決する。
/// `cargo test` は各パッケージのディレクトリで実行されるので、テストデータと評価テーブルはこれで参照する。
pub fn workspace_path(rel: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/..")).join(rel)
}

pub fn setup_for_test() -> SolveObj<PatternLinearEvaluator> {
    setup_with_table(&workspace_path("table-220710"))
}
