use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn test_run_uses_each_context() {
    // 文脈 0 は呼び出し側が持ち、1〜7 は常駐スレッドが持つ
    let mut context0 = 0usize;
    let mut pool = WorkerPool::new((1..8usize).collect(), false);
    assert_eq!(pool.len(), 8);
    for round in 0..100usize {
        let results = pool.run(&mut context0, |id, context| {
            *context += id;
            *context
        });
        let expected: Vec<usize> = (0..8).map(|id| id + id * (round + 1)).collect();
        assert_eq!(results, expected);
    }
    let mut sum = context0;
    pool.for_each_context(|context| sum += *context);
    assert_eq!(sum, (0..8).map(|id| id + id * 100).sum::<usize>());
}

#[test]
fn test_run_borrows_local() {
    let mut pool = WorkerPool::new(vec![(); 3], false);
    let counter = AtomicUsize::new(0);
    pool.run(&mut (), |_, _| counter.fetch_add(1, Ordering::Relaxed));
    assert_eq!(counter.load(Ordering::Relaxed), 4);
}

#[test]
fn test_run_propagates_panic() {
    let mut pool = WorkerPool::new(vec![(); 3], true);
    for panicking in [0, 2] {
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&mut (), |id, _| {
                if id == panicking {
                    panic!("boom");
                }
            })
        }));
        assert!(result.is_err());
        // パニックのあとも使える
        assert_eq!(pool.run(&mut (), |id, _| id), vec![0, 1, 2, 3]);
    }
}
