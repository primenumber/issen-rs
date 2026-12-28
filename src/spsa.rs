// 中盤探索のパラメータ（MidgameParams）を SPSA で最適化する。
// 1 回の反復で、ランダムに ±c ずらした 2 つのパラメータ（θ+ と θ-）を同じ開始局面で先後入れ替えて 2 局対局させ、
// その勝ち点の差で θ を更新する（fishtest と同じ方式）。
// 真偽のパラメータは [0, 1] の実数 θ として持ち、「true にする確率」として扱う。反復ごとに一様乱数 u を引き、
// u < θ なら true にする。θ+ と θ- で同じ u を使うので、両者が違うのは u がその間に入ったときだけになる。
// 勝率の期待値は θ について線形（滑らか）になるので、0.5 を閾値にする方法と違って、θ がどこにあっても勾配が出る。
// 整数のパラメータも同じように、小数部分を確率として切り上げる（確率的丸め）。
// 最終的な値は、真偽は θ > 0.5、整数は四捨五入で決める。
use crate::midgame_match::*;
use clap::ArgMatches;
use issen_core::any_eval::*;
use issen_core::think::*;
use rand::prelude::*;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Real,
    Int,
    Bool,
}

struct Spec {
    name: &'static str,
    kind: Kind,
    min: f64,
    max: f64,
    // 最後の反復での摂動の大きさ
    c_end: f64,
}

const fn real(name: &'static str, min: f64, max: f64, c_end: f64) -> Spec {
    Spec {
        name,
        kind: Kind::Real,
        min,
        max,
        c_end,
    }
}

const fn int(name: &'static str, min: f64, max: f64, c_end: f64) -> Spec {
    Spec {
        name,
        kind: Kind::Int,
        min,
        max,
        c_end,
    }
}

const fn flag(name: &'static str) -> Spec {
    Spec {
        name,
        kind: Kind::Bool,
        min: 0.0,
        max: 1.0,
        c_end: 0.2,
    }
}

// 最適化するパラメータ。"use_*" は、値が 0 のとき無効になるパラメータのオンとオフ
const SPECS: &[Spec] = &[
    flag("probcut"),
    real("probcut_t", 0.3, 2.5, 0.15),
    real("probcut_t_low", 0.3, 4.0, 0.3),
    real("probcut_sigma_offset", -1.5, 2.0, 0.25),
    int("probcut_min_depth", 2.0, 6.0, 1.0),
    flag("probcut_store_tt"),
    flag("aspiration"),
    int("aspiration_delta", 1.0, 10.0, 1.0),
    flag("use_partial_iteration"),
    flag("naive_ordering"),
    int("lmr_move_count", 1.0, 10.0, 1.0),
    flag("use_lmr_log"),
    real("lmr_log_divisor", 1.0, 8.0, 0.4),
    flag("lmr_pv_less"),
    flag("cut_node_reduction"),
    flag("use_etc"),
    int("etc_min_depth", 4.0, 16.0, 1.5),
    flag("use_iir"),
    int("iir_min_depth", 4.0, 16.0, 1.5),
    real("reduce_margin1", 0.5, 8.0, 0.5),
    real("reduce_margin2", 1.0, 12.0, 0.7),
    real("reduce_margin3", 2.0, 20.0, 1.0),
    real("tt_move_bonus", 0.0, 40.0, 3.0),
    real("ordering_mobility_weight", 0.0, 3.0, 0.2),
    flag("use_history"),
    real("history_weight", 0.1, 6.0, 0.4),
    flag("use_futility"),
    real("futility_margin", 0.3, 6.0, 0.4),
    int("futility_max_depth", 1.0, 10.0, 1.0),
    flag("use_lmp"),
    int("lmp_count", 1.0, 16.0, 1.5),
    int("lmp_max_depth", 1.0, 10.0, 1.0),
];

// 初期値。デフォルトで無効の手法は、有効にしたときの値を持っておく
fn initial_value(params: &MidgameParams, name: &str) -> f64 {
    let b = |v: bool| if v { 0.8 } else { 0.2 };
    match name {
        "probcut" => b(params.probcut),
        "probcut_t" => params.probcut_t as f64,
        "probcut_t_low" => params.probcut_t_low as f64,
        "probcut_sigma_offset" => params.probcut_sigma_offset as f64,
        "probcut_min_depth" => params.probcut_min_depth as f64,
        "probcut_store_tt" => b(params.probcut_store_tt),
        "aspiration" => b(params.aspiration),
        "aspiration_delta" => params.aspiration_delta as f64,
        "use_partial_iteration" => b(params.use_partial_iteration),
        "naive_ordering" => b(params.naive_ordering),
        "lmr_move_count" => (params.lmr_move_count.max(1)) as f64,
        "use_lmr_log" => b(params.lmr_log_divisor > 0.0),
        "lmr_log_divisor" => nonzero(params.lmr_log_divisor as f64, 3.0),
        "lmr_pv_less" => b(params.lmr_pv_less),
        "cut_node_reduction" => b(params.cut_node_reduction),
        "use_etc" => b(params.etc_min_depth > 0),
        "etc_min_depth" => nonzero(params.etc_min_depth as f64, 9.0),
        "use_iir" => b(params.iir_min_depth > 0),
        "iir_min_depth" => nonzero(params.iir_min_depth as f64, 6.0),
        "reduce_margin1" => params.reduce_margin1 as f64,
        "reduce_margin2" => params.reduce_margin2 as f64,
        "reduce_margin3" => params.reduce_margin3 as f64,
        "tt_move_bonus" => params.tt_move_bonus as f64,
        "ordering_mobility_weight" => params.ordering_mobility_weight as f64,
        "use_history" => b(params.history_weight > 0.0),
        "history_weight" => nonzero(params.history_weight as f64, 1.0),
        "use_futility" => b(params.futility_margin > 0.0),
        "futility_margin" => nonzero(params.futility_margin as f64, 2.0),
        "futility_max_depth" => params.futility_max_depth as f64,
        "use_lmp" => b(params.lmp_count > 0),
        "lmp_count" => nonzero(params.lmp_count as f64, 6.0),
        "lmp_max_depth" => params.lmp_max_depth as f64,
        _ => panic!("unknown parameter {name}"),
    }
}

fn nonzero(v: f64, default: f64) -> f64 {
    if v > 0.0 {
        v
    } else {
        default
    }
}

// θ の値から MidgameParams を作る。`u` はパラメータごとの [0, 1) の乱数で、真偽と整数の丸めに使う
// （すべて 0.5 なら、真偽は θ > 0.5、整数は四捨五入になる）
fn build_params(theta: &[f64], u: &[f64]) -> MidgameParams {
    let get = |name: &str| -> f64 {
        let i = SPECS.iter().position(|s| s.name == name).unwrap();
        let spec = &SPECS[i];
        let v = theta[i].clamp(spec.min, spec.max);
        match spec.kind {
            Kind::Real => v,
            Kind::Int => v.floor() + ((v - v.floor()) > u[i]) as i32 as f64,
            Kind::Bool => (v > u[i]) as i32 as f64,
        }
    };
    let on = |name: &str| get(name) > 0.5;
    let mut p = MidgameParams::default();
    p.probcut = on("probcut");
    p.probcut_t = get("probcut_t") as f32;
    p.probcut_t_low = get("probcut_t_low") as f32;
    p.probcut_sigma_offset = get("probcut_sigma_offset") as f32;
    p.probcut_min_depth = get("probcut_min_depth") as i32;
    p.probcut_store_tt = on("probcut_store_tt");
    p.aspiration = on("aspiration");
    p.aspiration_delta = get("aspiration_delta") as i16;
    p.use_partial_iteration = on("use_partial_iteration");
    p.naive_ordering = on("naive_ordering");
    p.lmr_move_count = get("lmr_move_count") as usize;
    p.lmr_log_divisor = if on("use_lmr_log") {
        get("lmr_log_divisor") as f32
    } else {
        0.0
    };
    p.lmr_pv_less = on("lmr_pv_less");
    p.cut_node_reduction = on("cut_node_reduction");
    p.etc_min_depth = if on("use_etc") {
        get("etc_min_depth") as i32
    } else {
        0
    };
    p.iir_min_depth = if on("use_iir") {
        get("iir_min_depth") as i32
    } else {
        0
    };
    p.reduce_margin1 = get("reduce_margin1") as f32;
    p.reduce_margin2 = get("reduce_margin2") as f32;
    p.reduce_margin3 = get("reduce_margin3") as f32;
    p.tt_move_bonus = get("tt_move_bonus") as f32;
    p.ordering_mobility_weight = get("ordering_mobility_weight") as f32;
    p.history_weight = if on("use_history") {
        get("history_weight") as f32
    } else {
        0.0
    };
    p.futility_margin = if on("use_futility") {
        get("futility_margin") as f32
    } else {
        0.0
    };
    p.futility_max_depth = get("futility_max_depth") as i32;
    p.lmp_count = if on("use_lmp") {
        get("lmp_count") as usize
    } else {
        0
    };
    p.lmp_max_depth = get("lmp_max_depth") as i32;
    p
}

// MidgameParams を `midgame-match -a` に渡せる形にする
fn final_params(theta: &[f64]) -> MidgameParams {
    build_params(theta, &vec![0.5; theta.len()])
}

fn params_to_arg(p: &MidgameParams) -> String {
    let d = MidgameParams::default();
    let mut s = String::new();
    macro_rules! field {
        ($($f:ident),*) => {
            $(
                if p.$f != d.$f {
                    if !s.is_empty() {
                        s += ", ";
                    }
                    write!(s, "{} = {:?}", stringify!($f), p.$f).unwrap();
                }
            )*
        };
    }
    field!(
        probcut,
        probcut_t,
        probcut_t_low,
        probcut_sigma_offset,
        probcut_min_depth,
        probcut_store_tt,
        aspiration,
        aspiration_delta,
        use_partial_iteration,
        naive_ordering,
        lmr_move_count,
        lmr_log_divisor,
        lmr_pv_less,
        cut_node_reduction,
        etc_min_depth,
        iir_min_depth,
        reduce_margin1,
        reduce_margin2,
        reduce_margin3,
        tt_move_bonus,
        ordering_mobility_weight,
        history_weight,
        futility_margin,
        futility_max_depth,
        lmp_count,
        lmp_max_depth
    );
    if s.is_empty() {
        "default".to_string()
    } else {
        s
    }
}

struct State {
    theta: Vec<f64>,
    next_iter: usize,
    done: usize,
    // θ+ の勝ち点 - θ- の勝ち点 の合計（確認用）
    result_sum: f64,
}

pub fn midgame_spsa(matches: &ArgMatches) {
    let iterations = *matches.get_one::<usize>("iterations").unwrap();
    let time_ms = *matches.get_one::<u128>("time").unwrap();
    let workers = matches
        .get_one::<usize>("threads")
        .copied()
        .unwrap_or_else(num_cpus);
    let r_end = *matches.get_one::<f64>("r-end").unwrap();
    let seed = *matches.get_one::<u64>("seed").unwrap();
    let log_path = matches.get_one::<String>("log").unwrap();
    let table = matches.get_one::<String>("table").unwrap();
    let start_params = MidgameParams::parse(matches.get_one::<String>("start").unwrap()).unwrap();

    let evaluator = Arc::new(AnyEvaluator::load(Path::new(table)).unwrap());
    let openings = gen_openings(&evaluator, 2000, 8, seed);
    let evaluators = [evaluator.clone(), evaluator.clone()];
    let n = SPECS.len();
    let theta: Vec<f64> = SPECS
        .iter()
        .map(|s| initial_value(&start_params, s.name).clamp(s.min, s.max))
        .collect();
    // fishtest と同じ係数: c_k = c / k^0.101, a_k = a / (A + k)^0.602
    let big_a = iterations as f64 * 0.1;
    let c: Vec<f64> = SPECS
        .iter()
        .map(|s| s.c_end * (iterations as f64).powf(0.101))
        .collect();
    let a: Vec<f64> = SPECS
        .iter()
        .map(|s| r_end * s.c_end * s.c_end * (big_a + iterations as f64).powf(0.602))
        .collect();
    let state = Mutex::new(State {
        theta,
        next_iter: 0,
        done: 0,
        result_sum: 0.0,
    });
    let log = Mutex::new(std::fs::File::create(log_path).unwrap());
    {
        let mut log = log.lock().unwrap();
        writeln!(
            log,
            "iter\t{}",
            SPECS.iter().map(|s| s.name).collect::<Vec<_>>().join("\t")
        )
        .unwrap();
    }
    let start = Instant::now();
    std::thread::scope(|scope| {
        for w in 0..workers {
            let state = &state;
            let log = &log;
            let evaluators = &evaluators;
            let openings = &openings;
            let a = &a;
            let c = &c;
            scope.spawn(move || {
                let mut rng = SmallRng::seed_from_u64(seed * 1000 + w as u64);
                loop {
                    // 摂動を決める
                    let (k, delta, plus, minus) = {
                        let mut st = state.lock().unwrap();
                        if st.next_iter >= iterations {
                            break;
                        }
                        st.next_iter += 1;
                        let k = st.next_iter;
                        let delta: Vec<f64> = (0..n)
                            .map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 })
                            .collect();
                        let ck: Vec<f64> = (0..n).map(|i| c[i] / (k as f64).powf(0.101)).collect();
                        let plus: Vec<f64> = (0..n).map(|i| st.theta[i] + ck[i] * delta[i]).collect();
                        let minus: Vec<f64> = (0..n).map(|i| st.theta[i] - ck[i] * delta[i]).collect();
                        (k, delta, plus, minus)
                    };
                    // θ+ と θ- で同じ乱数を使って、真偽と整数を決める
                    let u: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
                    let configs = [build_params(&plus, &u), build_params(&minus, &u)].map(|params| PlayerConfig {
                        params,
                        threads: 1,
                        time_ms,
                        wld_empties: 0,
                        wld_ratio: 1.0,
                    });
                    let opening = openings[rng.random_range(0..openings.len())];
                    let points = |s: i8| match s.signum() {
                        1 => 1.0,
                        0 => 0.5,
                        _ => 0.0,
                    };
                    let r1 = play_game(evaluators, opening, true, &configs, 16);
                    let r2 = play_game(evaluators, opening, false, &configs, 16);
                    // θ+ の勝ち点 - θ- の勝ち点（-2〜2）
                    let plus_points = points(r1.a_score) + points(r2.a_score);
                    let result = plus_points - (2.0 - plus_points);
                    let mut st = state.lock().unwrap();
                    let ak_over_ck: Vec<f64> = (0..n)
                        .map(|i| {
                            let ak = a[i] / (big_a + k as f64).powf(0.602);
                            let ck = c[i] / (k as f64).powf(0.101);
                            ak / ck
                        })
                        .collect();
                    for i in 0..n {
                        let spec = &SPECS[i];
                        st.theta[i] = (st.theta[i] + ak_over_ck[i] * result * delta[i] / 2.0).clamp(spec.min, spec.max);
                    }
                    st.done += 1;
                    st.result_sum += result;
                    if st.done % 100 == 0 {
                        let line = st
                            .theta
                            .iter()
                            .map(|v| format!("{v:.4}"))
                            .collect::<Vec<_>>()
                            .join("\t");
                        let mut log = log.lock().unwrap();
                        writeln!(log, "{}\t{}", st.done, line).unwrap();
                        log.flush().unwrap();
                        eprintln!(
                            "{}/{} ({:.0}s): {}",
                            st.done,
                            iterations,
                            start.elapsed().as_secs_f64(),
                            params_to_arg(&final_params(&st.theta))
                        );
                    }
                }
            });
        }
    });
    let st = state.lock().unwrap();
    println!("final theta:");
    for (spec, v) in SPECS.iter().zip(st.theta.iter()) {
        println!("  {:28} {:8.4}", spec.name, v);
    }
    println!(
        "mean result of theta+ - theta-: {:.4}",
        st.result_sum / st.done as f64
    );
    println!("params: {}", params_to_arg(&final_params(&st.theta)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_theta_reproduces_default() {
        let d = MidgameParams::default();
        let theta: Vec<f64> = SPECS.iter().map(|s| initial_value(&d, s.name)).collect();
        assert_eq!(final_params(&theta), d);
    }

    #[test]
    fn test_stochastic_rounding() {
        let mut theta: Vec<f64> = SPECS
            .iter()
            .map(|s| initial_value(&MidgameParams::default(), s.name))
            .collect();
        let i = SPECS
            .iter()
            .position(|s| s.name == "lmr_move_count")
            .unwrap();
        let j = SPECS.iter().position(|s| s.name == "use_history").unwrap();
        theta[i] = 3.3;
        theta[j] = 0.3;
        let mut u = vec![0.5; SPECS.len()];
        u[i] = 0.2;
        u[j] = 0.2;
        // 小数部分 0.3 > 0.2 なので切り上げ、0.3 > 0.2 なので true
        let p = build_params(&theta, &u);
        assert_eq!(p.lmr_move_count, 4);
        assert!(p.history_weight > 0.0);
        u[i] = 0.4;
        u[j] = 0.4;
        let p = build_params(&theta, &u);
        assert_eq!(p.lmr_move_count, 3);
        assert_eq!(p.history_weight, 0.0);
    }
}
