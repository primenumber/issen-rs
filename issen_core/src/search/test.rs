extern crate test;
use super::*;
use crate::test_util::*;
use std::fs::File;
use std::io::{BufRead, BufReader};
use test::Bencher;

#[test]
fn test_lookup_result() {
    const TEST_BASE81: &str = "!#jiR;rO[ORNM2MN";
    let board = Board::from_base81(TEST_BASE81).unwrap();
    let res_cache = ResCache {
        board,
        lower: -24,
        upper: 16,
        generation: 3,
        best: Some(Hand::Play(0)).into(),
    };
    // [alpha, beta] is contained in [lower, upper]
    {
        let mut alpha = -12;
        let mut beta = 4;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(
            result,
            CacheLookupResult::NoCut(res_cache.lower, res_cache.upper, res_cache.best.unpack())
        );
        assert_eq!(alpha, -12);
        assert_eq!(beta, 4);
    }
    // [alpha, beta] contains [lower, upper]
    {
        let mut alpha = -30;
        let mut beta = 20;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(
            result,
            CacheLookupResult::NoCut(res_cache.lower, res_cache.upper, res_cache.best.unpack())
        );
        assert_eq!(alpha, res_cache.lower);
        assert_eq!(beta, res_cache.upper);
    }
    // alpha < lower < beta < upper
    {
        let mut alpha = -32;
        let mut beta = 8;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(
            result,
            CacheLookupResult::NoCut(res_cache.lower, res_cache.upper, res_cache.best.unpack())
        );
        assert_eq!(alpha, res_cache.lower);
        assert_eq!(beta, 8);
    }
    // lower < alpha < upper < beta
    {
        let mut alpha = -6;
        let mut beta = 26;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(
            result,
            CacheLookupResult::NoCut(res_cache.lower, res_cache.upper, res_cache.best.unpack())
        );
        assert_eq!(alpha, -6);
        assert_eq!(beta, res_cache.upper);
    }
    // lower < upper < alpha < beta
    {
        let mut alpha = 22;
        let mut beta = 46;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(result, CacheLookupResult::Cut(res_cache.upper));
        assert_eq!(alpha, 22);
        assert_eq!(beta, res_cache.upper);
    }
    // alpha < beta < lower < upper
    {
        let mut alpha = -42;
        let mut beta = -24;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(result, CacheLookupResult::Cut(res_cache.lower));
        assert_eq!(alpha, res_cache.lower);
        assert_eq!(beta, -24);
    }
    // res_cache is None
    {
        let mut alpha = -6;
        let mut beta = 26;
        let result = make_lookup_result(None, (&mut alpha, &mut beta));
        assert_eq!(
            result,
            CacheLookupResult::NoCut(-(BOARD_SIZE as i8), BOARD_SIZE as i8, None)
        );
        assert_eq!(alpha, -6);
        assert_eq!(beta, 26);
    }
    // lower < alpha = upper < beta
    {
        let mut alpha = 16;
        let mut beta = 26;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(result, CacheLookupResult::Cut(res_cache.upper));
        assert_eq!(alpha, 16);
        assert_eq!(beta, 16);
    }
    // alpha < beta = lower < upper
    {
        let mut alpha = -38;
        let mut beta = -24;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(result, CacheLookupResult::Cut(res_cache.lower));
        assert_eq!(alpha, res_cache.lower);
        assert_eq!(beta, -24);
    }
    // alpha < lower = upper < beta
    {
        let res_cache = ResCache {
            board,
            lower: 16,
            upper: 16,
            generation: 3,
            best: Some(Hand::Play(0)).into(),
        };
        let mut alpha = -38;
        let mut beta = 30;
        let result = make_lookup_result(Some(res_cache.clone()), (&mut alpha, &mut beta));
        assert_eq!(result, CacheLookupResult::Cut(res_cache.lower));
        assert_eq!(alpha, res_cache.lower);
        assert_eq!(beta, res_cache.lower);
    }
}

fn load_stress_test_set() -> Vec<(Board, i8)> {
    let name = workspace_path("problem/stress_test_54_1k.b81r");
    let file = File::open(name).unwrap();
    let reader = BufReader::new(file);
    let mut dataset = Vec::new();
    for (_idx, line) in reader.lines().enumerate() {
        let line_str = line.unwrap();
        let desired: i8 = line_str[17..].parse().unwrap();
        match Board::from_base81(&line_str[..16]) {
            Ok(board) => {
                dataset.push((board, desired));
            }
            Err(_) => {
                panic!();
            }
        }
    }
    dataset
}

#[bench]
fn bench_move_ordering(b: &mut Bencher) {
    // SolveObj の複製はスレッドごとの置換表を作り直すので重い。並べ替えだけを測るよう、複製せずに使い回す
    let mut obj = setup_for_test();
    // 並べ替えの結果の置換表に当たると評価値探索を測れないので、1 エントリにして当たらないようにする
    obj.ordering_cache = Arc::new(OrderingCache::new(1));
    let dataset = load_stress_test_set();

    b.iter(|| {
        let mut sum = 0;
        for &(board, _desired) in dataset.iter() {
            let (nexts, _) = move_ordering_impl(&mut obj, board, None, (-64, 64));
            sum += nexts.len();
        }
        sum
    });
}

// 事前パス（選択的探索）を行っても、完全読みの結果が変わらないこと。
// 並列部分を空きマスの少ない局面まで広げて、事前パスでのカットと、ヒントの手を先に試す経路を通す
fn check_selective_pre_pass(num_threads: usize, algorithm: ParallelAlgorithm, margins: &[i8], aspiration: bool) {
    let mut solve_obj = setup_for_test();
    solve_obj.params.parallel_algorithm = algorithm;
    solve_obj.params.parallel_empties_limit = 5;
    solve_obj.params.selective_parallel_empties_limit = 5;
    solve_obj.params.res_cache_limit = 5;
    solve_obj.params.selective_margins = margins.to_vec();
    solve_obj.params.aspiration = aspiration;
    solve_obj.params.selective_min_empties = 0;
    let dataset = load_stress_test_set();
    let mut hinted = 0;
    for &(board, desired) in dataset.iter() {
        solve_obj.cache_generation += 1;
        let (res, best, _stat) = solve(
            &mut solve_obj,
            &[],
            board,
            (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
            false,
            0,
            Some(num_threads),
        );
        assert_eq!(res, desired);
        // 返した手が本当に最善であること（スコアが合っていても、手が違うことがありうる）
        if let Some(Hand::Play(pos)) = best {
            let next = board.play(pos).unwrap();
            let (next_res, _) = crate::endgame::solve_inner(
                &mut solve_obj,
                next,
                (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
                false,
            );
            assert_eq!(-next_res, desired, "best move {} of {:?}", pos, board);
        }
        if solve_obj.hint_cache.get(board).is_some() {
            hinted += 1;
        }
    }
    // 事前パスがルートの結果を hint_cache に残していること（置換表の書き込みは競合すると諦めるので、全部とは限らない）
    assert!(hinted > dataset.len() / 2);
}

#[test]
fn test_selective_pre_pass_single_thread() {
    check_selective_pre_pass(1, ParallelAlgorithm::Ybwc, &[2, 6], true);
}

#[test]
fn test_selective_pre_pass_parallel() {
    check_selective_pre_pass(8, ParallelAlgorithm::Ybwc, &[2, 6], true);
}

#[test]
fn test_selective_pre_pass_parallel_abdada() {
    check_selective_pre_pass(8, ParallelAlgorithm::Abdada, &[2, 6], true);
}

#[test]
fn test_selective_pre_pass_without_aspiration() {
    check_selective_pre_pass(8, ParallelAlgorithm::Ybwc, &[2, 6], false);
}

#[test]
fn test_aspiration_window() {
    // 最終スコアは偶数なので、偶数の見積もりではその値だけ、奇数の見積もりでは両隣の偶数が窓に入る
    assert_eq!(aspiration_window(-10), (-11, -9));
    assert_eq!(aspiration_window(0), (-1, 1));
    assert_eq!(aspiration_window(19), (17, 21));
    assert_eq!(aspiration_window(-9), (-11, -7));
}

// 見積もりが上下に外れても、正しいスコアと最善の手を返すこと
fn check_aspiration(num_threads: usize, algorithm: ParallelAlgorithm) {
    let mut solve_obj = setup_for_test();
    solve_obj.params.parallel_algorithm = algorithm;
    solve_obj.params.parallel_empties_limit = 5;
    solve_obj.params.selective_parallel_empties_limit = 5;
    solve_obj.params.res_cache_limit = 5;
    let full = (-(BOARD_SIZE as i8), BOARD_SIZE as i8);
    for &(board, desired) in load_stress_test_set().iter() {
        for diff in [-20, -3, -2, -1, 0, 1, 2, 3, 20] {
            let estimate = (desired + diff).clamp(-64, 64);
            solve_obj.cache_generation += 1;
            // 前の見積もりでの結果を使わないよう、置換表を空にする
            solve_obj.res_cache = Arc::new(ResCacheTable::new(16, 256));
            let mut searcher = Standalone {
                solve_obj: &mut solve_obj,
                num_threads: Some(num_threads),
            };
            let (res, best, _) = solve_aspiration(&mut searcher, board, full, false, 0, estimate);
            assert_eq!(res, desired, "estimate {} of {:?}", estimate, board);
            if let Some(Hand::Play(pos)) = best {
                let next = board.play(pos).unwrap();
                let (next_res, _) = crate::endgame::solve_inner(&mut solve_obj, next, full, false);
                assert_eq!(
                    -next_res, desired,
                    "best move {} (estimate {}) of {:?}",
                    pos, estimate, board
                );
            }
        }
    }
}

#[test]
fn test_aspiration_single_thread() {
    check_aspiration(1, ParallelAlgorithm::Ybwc);
}

#[test]
fn test_aspiration_parallel() {
    check_aspiration(8, ParallelAlgorithm::Ybwc);
}

#[test]
fn test_aspiration_parallel_abdada() {
    check_aspiration(8, ParallelAlgorithm::Abdada);
}

// まとめ解きが、局面ごとの正しいスコアと最善の手を、渡した順に返すこと。
// 並列部分を空きマスの少ない局面まで広げて、事前パスと、局面が尽きたあとにほかの局面を手伝う経路を通す
fn check_solve_batch(num_threads: usize, margins: &[i8]) {
    let mut solve_obj = setup_for_test();
    solve_obj.params.parallel_empties_limit = 5;
    solve_obj.params.selective_parallel_empties_limit = 5;
    solve_obj.params.res_cache_limit = 5;
    solve_obj.params.selective_margins = margins.to_vec();
    solve_obj.params.selective_min_empties = 0;
    let dataset = load_stress_test_set();
    let boards: Vec<Board> = dataset.iter().map(|&(board, _)| board).collect();
    let full = (-(BOARD_SIZE as i8), BOARD_SIZE as i8);
    // 2回目は、スレッドとその設定を使い回す
    for _ in 0..2 {
        let generation = solve_obj.cache_generation;
        let results = solve_batch(&mut solve_obj, &boards, Some(num_threads));
        assert_eq!(results.len(), dataset.len());
        assert_eq!(
            solve_obj.cache_generation,
            generation + dataset.len() as u32
        );
        // 手伝ったルートの設定が、呼び出したスレッドの SolveObj に残っていないこと
        assert_eq!(solve_obj.selective, None);
        for (&(board, desired), result) in dataset.iter().zip(results.iter()) {
            assert_eq!(result.score, desired, "{:?}", board);
            if let Some(Hand::Play(pos)) = result.best {
                let next = board.play(pos).unwrap();
                let (next_res, _) = crate::endgame::solve_inner(&mut solve_obj, next, full, false);
                assert_eq!(-next_res, desired, "best move {} of {:?}", pos, board);
            }
        }
    }
    assert!(solve_batch(&mut solve_obj, &[], Some(num_threads)).is_empty());
    // まとめ解きのあとも、ふつうの探索ができること
    let (board, desired) = dataset[0];
    let (res, _, _) = solve(
        &mut solve_obj,
        &[],
        board,
        full,
        false,
        0,
        Some(num_threads),
    );
    assert_eq!(res, desired);
}

#[test]
fn test_solve_batch_single_thread() {
    check_solve_batch(1, &[2, 6]);
}

#[test]
fn test_solve_batch_parallel() {
    check_solve_batch(8, &[2, 6]);
}

#[test]
fn test_solve_batch_without_pre_pass() {
    check_solve_batch(8, &[]);
}

// 局面より多いスレッドで解く（ほとんどのスレッドが最初から手伝いに回る）
#[test]
fn test_solve_batch_few_boards() {
    let mut solve_obj = setup_for_test();
    solve_obj.params.parallel_empties_limit = 5;
    solve_obj.params.selective_parallel_empties_limit = 5;
    solve_obj.params.res_cache_limit = 5;
    solve_obj.params.selective_margins = vec![2, 6];
    solve_obj.params.selective_min_empties = 0;
    let dataset = load_stress_test_set();
    for chunk in dataset.chunks(3).take(100) {
        let boards: Vec<Board> = chunk.iter().map(|&(board, _)| board).collect();
        let results = solve_batch(&mut solve_obj, &boards, Some(8));
        for (&(board, desired), result) in chunk.iter().zip(results.iter()) {
            assert_eq!(result.score, desired, "{:?}", board);
        }
    }
}

// 事前パスの上下界は、同じパスが書いたものだけを使うこと
#[test]
fn test_hint_cache_generation() {
    let mut solve_obj = setup_for_test();
    let board = load_stress_test_set()[0].0;
    solve_obj.selective = Some(0);
    solve_obj.hint_generation = 1;
    update_upper(
        &solve_obj,
        board,
        10,
        Some(Hand::Play(3)),
        (0, 1),
        (-64, 64),
    );
    // 同じパスからは下界が見える
    let (mut alpha, mut beta) = (4, 5);
    assert_eq!(
        lookup_upper(&mut solve_obj, board, (&mut alpha, &mut beta)),
        CacheLookupResult::Cut(10)
    );
    // 別のパスからは最善手だけが見える
    solve_obj.hint_generation = 2;
    let (mut alpha, mut beta) = (4, 5);
    assert_eq!(
        lookup_upper(&mut solve_obj, board, (&mut alpha, &mut beta)),
        CacheLookupResult::NoCut(-64, 64, Some(Hand::Play(3)))
    );
    // 別のパスが書くと上下界は置き換わり、最善手は、新しいほうに無ければ残る
    update_upper(&solve_obj, board, -6, None, (0, 1), (-64, 64));
    let cache = solve_obj.hint_cache.get(board).unwrap();
    assert_eq!((cache.lower, cache.upper), (-64, -6));
    assert_eq!(cache.best.unpack(), Some(Hand::Play(3)));
    // 完全読みでは、事前パスの上下界を使わず、最善手だけを使う
    solve_obj.selective = None;
    let (mut alpha, mut beta) = (4, 5);
    assert_eq!(
        lookup_upper(&mut solve_obj, board, (&mut alpha, &mut beta)),
        CacheLookupResult::NoCut(-64, 64, Some(Hand::Play(3)))
    );
}
