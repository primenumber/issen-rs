use super::*;
use crate::test_util::*;

#[test]
fn test_partial_config_uses_defaults() {
    let config = SolverConfig::parse(
        r#"
threads = 8

[search]
parallel_empties_limit = 12
"#,
    )
    .unwrap();
    let default = SolverConfig::default();
    assert_eq!(config.threads, Some(8));
    assert_eq!(config.search.parallel_empties_limit, 12);
    assert_eq!(
        config.search.res_cache_limit,
        default.search.res_cache_limit
    );
    assert_eq!(config.res_cache, default.res_cache);
    assert_eq!(config.eval_table, default.eval_table);
}

#[test]
fn test_config_rejects_unknown_and_invalid_fields() {
    assert!(SolverConfig::parse("[search]\nparalel_empties_limit = 12\n").is_err());
    assert!(SolverConfig::parse("unknown = 1\n").is_err());
    assert!(SolverConfig::parse("[res_cache]\nbuckets = 0\nentries_per_bucket = 16\n").is_err());
    assert!(SolverConfig::parse("threads = 0\n").is_err());
}

#[test]
fn test_config_roundtrip() {
    let default = SolverConfig::default();
    assert_eq!(SolverConfig::parse(&default.to_toml()).unwrap(), default);
}

// リポジトリにある設定ファイルの例が、デフォルトの設定と一致していること
#[test]
fn test_default_config_file() {
    let config = SolverConfig::load(&workspace_path("configs/default.toml")).unwrap();
    assert_eq!(config, SolverConfig::default());
}
