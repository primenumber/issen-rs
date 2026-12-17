use super::*;
use std::sync::atomic::AtomicUsize;

#[test]
fn test_run_uses_each_context() {
    let mut pool = WorkerPool::new((0..8usize).collect(), false);
    for round in 0..100usize {
        let results = pool.run(|id, context| {
            *context += id;
            *context
        });
        let expected: Vec<usize> = (0..8).map(|id| id + id * (round + 1)).collect();
        assert_eq!(results, expected);
    }
    let mut sum = 0;
    pool.for_each_context(|context| sum += *context);
    assert_eq!(sum, (0..8).map(|id| id + id * 100).sum::<usize>());
}

#[test]
fn test_run_borrows_local() {
    let mut pool = WorkerPool::new(vec![(); 4], false);
    let counter = AtomicUsize::new(0);
    pool.run(|_, _| counter.fetch_add(1, Ordering::Relaxed));
    assert_eq!(counter.load(Ordering::Relaxed), 4);
}

#[test]
fn test_run_propagates_panic() {
    let mut pool = WorkerPool::new(vec![(); 4], true);
    let result = catch_unwind(AssertUnwindSafe(|| {
        pool.run(|id, _| {
            if id == 2 {
                panic!("boom");
            }
        })
    }));
    assert!(result.is_err());
    // パニックのあとも使える
    assert_eq!(pool.run(|id, _| id), vec![0, 1, 2, 3]);
}
