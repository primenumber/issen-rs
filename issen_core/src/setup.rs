#[cfg(test)]
mod test;
use crate::any_eval::*;
use crate::search::*;
use crate::table::*;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// 置換表の大きさ
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableSize {
    /// ロックを分けるバケットの数
    pub buckets: usize,
    /// バケットあたりのエントリ数
    pub entries_per_bucket: usize,
}

/// 完全読みソルバーの設定。TOML ファイルから読める。
/// 書かれていない項目にはデフォルトの値を使う。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolverConfig {
    /// 評価関数のディレクトリ（作業ディレクトリからの相対パス）。
    /// パターン評価のテーブルか、PatternMLP（tools/pattern_mlp/export.py の出力。pattern_mlp.json がある）
    pub eval_table: PathBuf,
    /// move ordering の評価値探索で使う、パターンを減らした軽い評価テーブルのディレクトリ
    /// （パターンの定義は configs/ordering-eval/config.yaml）。指定しなければ eval_table を使う
    pub ordering_eval_table: Option<PathBuf>,
    /// 探索スレッド数。指定しなければ論理 CPU 数
    pub threads: Option<usize>,
    /// 完全読みの共有置換表
    pub res_cache: TableSize,
    /// 評価値探索の共有置換表
    pub eval_cache: TableSize,
    /// 事前パス（選択的探索）の置換表。完全読みで最初に試す手を引くのに使う
    pub hint_cache: TableSize,
    /// スレッドごとの完全読みの置換表のエントリ数
    pub local_res_cache_entries: usize,
    pub search: SearchParams,
}

impl Default for SolverConfig {
    fn default() -> Self {
        SolverConfig {
            eval_table: PathBuf::from("table-220710"),
            ordering_eval_table: None,
            threads: None,
            res_cache: TableSize {
                buckets: 2048,
                entries_per_bucket: 16384,
            },
            eval_cache: TableSize {
                buckets: 2048,
                entries_per_bucket: 16384,
            },
            hint_cache: TableSize {
                buckets: 256,
                entries_per_bucket: 16384,
            },
            local_res_cache_entries: 65536,
            search: SearchParams::default(),
        }
    }
}

impl SolverConfig {
    /// TOML ファイルから読む
    pub fn load(path: &Path) -> Result<SolverConfig> {
        let text = std::fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("failed to parse {}", path.display()))
    }

    /// TOML の文字列から読む
    pub fn parse(text: &str) -> Result<SolverConfig> {
        let config: SolverConfig = toml::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// TOML の文字列にする
    pub fn to_toml(&self) -> String {
        toml::to_string(self).unwrap()
    }

    fn validate(&self) -> Result<()> {
        for (name, size) in [
            ("res_cache", &self.res_cache),
            ("eval_cache", &self.eval_cache),
            ("hint_cache", &self.hint_cache),
        ] {
            ensure!(
                size.buckets > 0 && size.entries_per_bucket > 0,
                "{name}: buckets and entries_per_bucket must be positive"
            );
        }
        ensure!(
            self.local_res_cache_entries > 0,
            "local_res_cache_entries must be positive"
        );
        ensure!(self.threads != Some(0), "threads must be positive");
        Ok(())
    }
}

/// 中盤探索（対局、棋譜や定石の生成、計測）に使う既定の評価関数（PatternMLP）のディレクトリ。
/// 完全読みだけのときの既定は `SolverConfig::eval_table`（手の並べ替えには、軽いパターン評価で足りる）
pub const DEFAULT_MIDGAME_EVAL: &str = "pattern-mlp-dev-261224";

/// 作業ディレクトリ直下の `DEFAULT_MIDGAME_EVAL` を読み込んで、中盤探索と完全読みの両方に使う `SolveObj` を作る
pub fn setup_midgame() -> SolveObj<AnyEvaluator> {
    setup_with_table(Path::new(DEFAULT_MIDGAME_EVAL))
}

/// 作業ディレクトリ直下の `table-220710` を読み込んで、デフォルトの設定で `SolveObj` を作る
pub fn setup_default() -> SolveObj<AnyEvaluator> {
    setup_with_config(&SolverConfig::default())
}

/// 指定した評価テーブルのディレクトリを読み込んで、デフォルトの設定で `SolveObj` を作る
pub fn setup_with_table(table_dir: &Path) -> SolveObj<AnyEvaluator> {
    setup_with_config(&SolverConfig {
        eval_table: table_dir.to_path_buf(),
        ..SolverConfig::default()
    })
}

/// 設定に従って `SolveObj` を作る（`threads` は探索を呼ぶ側で使う）
pub fn setup_with_config(config: &SolverConfig) -> SolveObj<AnyEvaluator> {
    let res_cache = Arc::new(ResCacheTable::new(
        config.res_cache.buckets,
        config.res_cache.entries_per_bucket,
    ));
    let eval_cache = Arc::new(EvalCacheTable::new(
        config.eval_cache.buckets,
        config.eval_cache.entries_per_bucket,
    ));
    let evaluator = Arc::new(AnyEvaluator::load(&config.eval_table).unwrap());
    let mut solve_obj = SolveObj::new(res_cache, eval_cache, evaluator, config.search.clone(), 0);
    if let Some(path) = &config.ordering_eval_table {
        solve_obj.ordering_evaluator = Arc::new(AnyEvaluator::load(path).unwrap());
    }
    solve_obj.hint_cache = Arc::new(ResCacheTable::new(
        config.hint_cache.buckets,
        config.hint_cache.entries_per_bucket,
    ));
    solve_obj.local_res_cache = LocalResCache::new(config.local_res_cache_entries);
    solve_obj
}
