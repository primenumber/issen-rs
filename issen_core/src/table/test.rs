use super::*;

// 空きマスが `empties` 個で、`id` ごとに異なる局面
fn board_with_empties(empties: u32, id: u32) -> Board {
    let filled = 64 - empties;
    let player = (1u64 << filled) - 1;
    // 埋まっているマスのうち先頭の id 番目までを相手の石にして区別する
    let opponent = (1u64 << id) - 1;
    Board {
        player: player & !opponent,
        opponent,
    }
}

fn res_entry(board: Board, generation: u32, lower: i8, upper: i8) -> ResCache {
    ResCache {
        board,
        lower,
        upper,
        generation,
        best: PackedHand::none(),
    }
}

#[test]
fn test_cluster_size() {
    assert_eq!(std::mem::size_of::<ResCache>(), 24);
    assert_eq!(std::mem::size_of::<EvalCache>(), 32);
    assert_eq!(
        std::mem::size_of::<Cluster<ResCache, RES_CACHE_SLOTS>>(),
        128
    );
    assert_eq!(
        std::mem::size_of::<Cluster<EvalCache, EVAL_CACHE_SLOTS>>(),
        128
    );
}

#[test]
fn test_cluster_holds_n_entries() {
    let mut array = LocalResCache::new(RES_CACHE_SLOTS);
    let boards: Vec<_> = (0..RES_CACHE_SLOTS as u32)
        .map(|i| board_with_empties(20, i + 1))
        .collect();
    for &board in &boards {
        array.update(&res_entry(board, 1, -2, 2), 0);
    }
    for &board in &boards {
        assert!(array.get(board, 0).is_some());
    }
}

#[test]
fn test_cluster_evicts_fewest_empties() {
    let mut array = LocalResCache::new(RES_CACHE_SLOTS);
    let shallow = board_with_empties(14, 1);
    array.update(&res_entry(shallow, 1, 0, 0), 0);
    let deep: Vec<_> = (1..RES_CACHE_SLOTS as u32)
        .map(|i| board_with_empties(20, i + 1))
        .collect();
    for &board in &deep {
        array.update(&res_entry(board, 1, 0, 0), 0);
    }
    // 満杯のところに入れると、空きマスの最も少ない局面が追い出される
    let incoming = board_with_empties(18, 1);
    array.update(&res_entry(incoming, 1, 0, 0), 0);
    assert!(array.get(shallow, 0).is_none());
    assert!(array.get(incoming, 0).is_some());
    for &board in &deep {
        assert!(array.get(board, 0).is_some());
    }
    // 同じ世代で、全エントリより空きマスの少ない局面は入らない
    let shallower = board_with_empties(10, 1);
    array.update(&res_entry(shallower, 1, 0, 0), 0);
    assert!(array.get(shallower, 0).is_none());
    // 新しい世代なら、古い世代のエントリを追い出して入る
    array.update(&res_entry(shallower, 2, 0, 0), 0);
    assert!(array.get(shallower, 0).is_some());
}

#[test]
fn test_cluster_merges_same_board() {
    let mut array = LocalResCache::new(RES_CACHE_SLOTS);
    let board = board_with_empties(20, 1);
    array.update(&res_entry(board, 1, -10, 10), 0);
    array.update(&res_entry(board, 1, -4, 20), 0);
    let entry = array.get(board, 0).unwrap();
    assert_eq!((entry.lower, entry.upper), (-4, 10));
}

#[test]
fn test_cluster_alignment() {
    assert_eq!(
        std::mem::align_of::<Cluster<ResCache, RES_CACHE_SLOTS>>(),
        128
    );
    assert_eq!(
        std::mem::align_of::<Cluster<EvalCache, EVAL_CACHE_SLOTS>>(),
        128
    );
    // 共有の置換表とスレッドごとの置換表（clone したものを含む）の確保先が 128 バイト境界にあること
    let table = ResCacheTable::new(4, 1000);
    for bucket in &table.arrays {
        assert_eq!(bucket.lock().clusters.as_ptr() as usize % 128, 0);
    }
    let eval_table = EvalCacheTable::new(4, 1000);
    for bucket in &eval_table.arrays {
        assert_eq!(bucket.lock().clusters.as_ptr() as usize % 128, 0);
    }
    let local = LocalResCache::new(1000);
    assert_eq!(local.clusters.as_ptr() as usize % 128, 0);
    let cloned = local.clone();
    assert_eq!(cloned.clusters.as_ptr() as usize % 128, 0);
}
