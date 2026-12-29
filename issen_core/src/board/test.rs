extern crate test;
use super::*;
use crate::test_util::*;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::num::Wrapping;
use test::Bencher;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Empty,
    Player,
    Opponent,
}

#[derive(Clone)]
struct NaiveBoard {
    data: [State; BOARD_SIZE],
}

impl From<Board> for NaiveBoard {
    fn from(board: Board) -> Self {
        let mut res = NaiveBoard {
            data: [State::Empty; BOARD_SIZE],
        };
        for i in 0..BOARD_SIZE {
            if ((board.player >> i) & 1) == 1 {
                res.data[i] = State::Player;
            } else if ((board.opponent >> i) & 1) == 1 {
                res.data[i] = State::Opponent;
            }
        }
        res
    }
}

impl From<NaiveBoard> for Board {
    fn from(naive_board: NaiveBoard) -> Self {
        let mut player = 0;
        let mut opponent = 0;
        for i in 0..BOARD_SIZE {
            match naive_board.data[i] {
                State::Player => {
                    player |= 1 << i;
                }
                State::Opponent => {
                    opponent |= 1 << i;
                }
                _ => (),
            }
        }
        Board { player, opponent }
    }
}

impl NaiveBoard {
    fn flip(&self, pos: usize) -> u64 {
        const DELTA: [(isize, isize); 8] = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ];
        if self.data[pos] != State::Empty {
            return 0;
        }
        let r = (pos / 8) as isize;
        let c = (pos % 8) as isize;
        let mut res = 0;
        for (dr, dc) in DELTA.iter() {
            for i in 1..8 {
                let nr = r + i * dr;
                let nc = c + i * dc;
                if nr < 0 || nr >= 8 || nc < 0 || nc >= 8 {
                    break;
                }
                let ni = (nr * 8 + nc) as usize;
                match self.data[ni] {
                    State::Player => {
                        for j in 1..i {
                            let mr = r + j * dr;
                            let mc = c + j * dc;
                            let mi = mr * 8 + mc;
                            res |= 1 << mi;
                        }
                        break;
                    }
                    State::Empty => {
                        break;
                    }
                    State::Opponent => (),
                }
            }
        }
        res
    }

    fn is_movable(&self, pos: usize) -> bool {
        if pos >= BOARD_SIZE {
            return false;
        }
        if self.data[pos] != State::Empty {
            return false;
        }
        self.flip(pos) != 0
    }

    fn play(&self, pos: usize) -> Result<NaiveBoard, UnmovableError> {
        if pos >= BOARD_SIZE {
            return Err(UnmovableError {});
        }
        if self.data[pos] != State::Empty {
            return Err(UnmovableError {});
        }
        let flip_bits = self.flip(pos);
        if flip_bits == 0 {
            return Err(UnmovableError {});
        }
        let mut res = NaiveBoard {
            data: [State::Empty; BOARD_SIZE],
        };
        for i in 0..BOARD_SIZE {
            if ((flip_bits >> i) & 1) == 1 {
                res.data[i] = State::Opponent;
            } else if self.data[i] == State::Player {
                res.data[i] = State::Opponent;
            } else if self.data[i] == State::Opponent {
                res.data[i] = State::Player;
            } else if i == pos {
                res.data[i] = State::Opponent;
            }
        }
        Ok(res)
    }

    fn empty(&self) -> u64 {
        let mut res = 0;
        for i in 0..BOARD_SIZE {
            if self.data[i] == State::Empty {
                res |= 1 << i;
            }
        }
        res
    }

    fn mobility_bits(&self) -> u64 {
        let mut res = 0;
        for i in 0..BOARD_SIZE {
            if self.is_movable(i) {
                res |= 1 << i;
            }
        }
        res
    }

    fn mobility(&self) -> Vec<usize> {
        let mut res = Vec::new();
        for i in 0..BOARD_SIZE {
            if self.is_movable(i) {
                res.push(i);
            }
        }
        res
    }

    fn score(&self) -> i8 {
        let mut pcnt = 0;
        let mut ocnt = 0;
        for i in 0..BOARD_SIZE {
            match self.data[i] {
                State::Player => {
                    pcnt += 1;
                }
                State::Opponent => {
                    ocnt += 1;
                }
                _ => (),
            }
        }
        if pcnt == ocnt {
            0
        } else if pcnt > ocnt {
            BOARD_SIZE as i8 - 2 * ocnt
        } else {
            -(BOARD_SIZE as i8) + 2 * pcnt
        }
    }
}

#[test]
fn test_ops() {
    const TEST_BASE81: &str = "!#jiR;rO[ORNM2MN";
    let board = Board::from_base81(TEST_BASE81).unwrap();
    let naive_board = NaiveBoard::from(board);
    assert_eq!(board, Board::from(naive_board.clone()));
    for i in 0..BOARD_SIZE {
        assert_eq!(board.flip(i), naive_board.flip(i));
        assert_eq!(board.flip_const(i), naive_board.flip(i));
        assert_eq!(board.is_movable(i), naive_board.is_movable(i));
        if board.is_movable(i) {
            assert_eq!(
                board.play(i).unwrap(),
                Board::from(naive_board.play(i).unwrap())
            );
        }
    }
    assert_eq!(board.empty(), naive_board.empty());
    assert_eq!(board.mobility_bits(), naive_board.mobility_bits());
    assert_eq!(board.mobility(), naive_board.mobility());
    assert_eq!(board.score(), naive_board.score());
}

#[test]
fn test_base81() {
    const TEST_BASE81: &str = "!#jiR;rO[ORNM2MN";
    let board = Board::from_base81(TEST_BASE81).unwrap();
    let encoded = board.to_base81();
    assert_eq!(TEST_BASE81, encoded)
}

fn upper_bit_naive(x: [u64; 4]) -> [u64; 4] {
    let mut res = [0, 0, 0, 0];
    for i in 0..4 {
        let y = x[i];
        let mut ans = 0;
        for j in 0..64 {
            let bit = 1 << j;
            if (y & bit) != 0 {
                ans = bit;
            }
        }
        res[i] = ans;
    }
    res
}

fn iszero_naive(x: [u64; 4]) -> [u64; 4] {
    let mut res = [0, 0, 0, 0];
    for i in 0..4 {
        let y = x[i];
        let ans = if y == 0 { 0xffffffffffffffff } else { 0 };
        res[i] = ans;
    }
    res
}

fn upper_bit_wrapper(x: [u64; 4]) -> [u64; 4] {
    let x = Simd::from_array(x);
    let y = upper_bit(x);
    y.to_array()
}

fn iszero_wrapper(x: [u64; 4]) -> [u64; 4] {
    let x = Simd::from_array(x);
    let y = iszero(x);
    y.to_array()
}

#[test]
fn test_upper_bit() {
    // gen data
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    let mask = [
        0x0101_0101_0101_0100,
        0x0000_0000_0000_00fe,
        0x0102_0408_1020_4080,
        0x8040_2010_0804_0200,
    ];
    const LENGTH: usize = 256;
    let mut ary = [0u64; LENGTH];
    for i in 0..LENGTH {
        ary[i] = rng.random::<u64>() & (mask[i % 4] << rng.random_range(0..64));
    }
    // upper_bit
    for i in 0..(LENGTH / 4) {
        let a = &ary[(4 * i)..(4 * i + 4)];
        assert_eq!(
            upper_bit_wrapper(a.try_into().unwrap()),
            upper_bit_naive(a.try_into().unwrap())
        );
    }
}

#[test]
fn test_iszero() {
    // gen data
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    const LENGTH: usize = 256;
    let mut ary = [0u64; LENGTH];
    for i in 0..LENGTH {
        ary[i] = rng.random::<u64>();
    }
    // iszero
    for i in 0..=(LENGTH - 4) {
        let a = &ary[i..(i + 4)];
        assert_eq!(
            iszero_wrapper(a.try_into().unwrap()),
            iszero_naive(a.try_into().unwrap())
        );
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
fn bench_flip(b: &mut Bencher) {
    let dataset = load_stress_test_set();

    b.iter(|| {
        dataset
            .iter()
            .map(|(board, _)| {
                board
                    .next_iter()
                    .map(|(next, _pos)| Wrapping(next.player))
                    .sum::<Wrapping<u64>>()
            })
            .sum::<Wrapping<u64>>()
    });
}

#[bench]
fn bench_mobility(b: &mut Bencher) {
    let dataset = load_stress_test_set();

    b.iter(|| {
        dataset
            .iter()
            .map(|(board, _)| Wrapping(board.mobility_bits()))
            .sum::<Wrapping<u64>>()
    });
}

// stable_partial が安定石とした石は、そのあとどう打っても返らないこと。
// ランダムな対局の途中の局面で安定石を求め、そこから終局までランダムに打って確かめる
#[test]
fn test_stable_partial_sound() {
    let mut rng = SmallRng::seed_from_u64(0xdead_beef);
    let mut total_stable = 0;
    let mut spread_stable = 0;
    for _ in 0..20000 {
        let mut board = Board::initial_state();
        // (手番側の安定石, 相手の安定石)。手番が替わるたびに入れ替える
        let mut stable: Option<(u64, u64)> = None;
        let start = rng.random_range(20..58);
        let mut passed = false;
        loop {
            if let Some((me, op)) = stable {
                assert_eq!(board.player & me, me, "{:?}", board);
                assert_eq!(board.opponent & op, op, "{:?}", board);
            } else if popcnt(board.player | board.opponent) >= start {
                let (me, op) = board.stable_partial();
                assert_eq!(me & !board.player, 0);
                assert_eq!(op & !board.opponent, 0);
                // 片方だけ求めても同じ
                assert_eq!(board.stable_partial_select(true, false), (me, 0));
                assert_eq!(board.stable_partial_select(false, true), (0, op));
                total_stable += popcnt(me | op) as usize;
                // 辺でない安定石（列が埋まっているか、安定石に隣接しているもの）
                spread_stable += popcnt((me | op) & 0x007E_7E7E_7E7E_7E00) as usize;
                stable = Some((me, op));
            }
            let mobility = board.mobility();
            if mobility.is_empty() {
                if passed {
                    break;
                }
                passed = true;
                board = board.pass_unchecked();
            } else {
                passed = false;
                let pos = mobility[rng.random_range(0..mobility.len())];
                board = board.play(pos).unwrap();
            }
            stable = stable.map(|(me, op)| (op, me));
        }
    }
    // 安定石がそれなりに見つかっていること（何も返さない実装でも上の検査は通ってしまうため）
    assert!(total_stable > 50000, "{}", total_stable);
    assert!(spread_stable > 5000, "{}", spread_stable);
}

// 図の局面の安定石が、図のとおりであること。
// X・x は手番側の石、O・o は相手の石で、大文字が安定石、小文字が安定石と判定されない石。
// 盤の対称な 8 通りと、手番を入れ替えた局面でも確かめる
fn check_stable_partial(name: &str, rows: [&str; 8]) {
    let mut board = Board {
        player: 0,
        opponent: 0,
    };
    let mut stable = Board {
        player: 0,
        opponent: 0,
    };
    for (i, c) in rows.concat().chars().enumerate() {
        let bit = 1 << i;
        match c {
            'X' | 'x' => board.player |= bit,
            'O' | 'o' => board.opponent |= bit,
            '-' => (),
            _ => panic!("{}: unexpected character {}", name, c),
        }
        match c {
            'X' => stable.player |= bit,
            'O' => stable.opponent |= bit,
            _ => (),
        }
    }
    for flip in [false, true] {
        for rot in 0..4 {
            let transform = |b: Board| {
                let b = if flip { b.flip_diag() } else { b };
                (0..rot).fold(b, |b, _| b.rot90())
            };
            let b = transform(board);
            let expected = transform(stable);
            let (me, op) = (expected.player, expected.opponent);
            let swapped = Board {
                player: b.opponent,
                opponent: b.player,
            };
            assert_eq!(
                b.stable_partial(),
                (me, op),
                "{} flip={} rot={}",
                name,
                flip,
                rot
            );
            assert_eq!(
                swapped.stable_partial(),
                (op, me),
                "{} swapped flip={} rot={}",
                name,
                flip,
                rot
            );
        }
    }
}

#[test]
#[rustfmt::skip]
fn test_stable_partial_corner_cases() {
    check_stable_partial("石が無い", [
        "--------", "--------", "--------", "--------",
        "--------", "--------", "--------", "--------",
    ]);
    check_stable_partial("初期局面: 起点になる安定石が無い", [
        "--------",
        "--------",
        "--------",
        "---ox---",
        "---xo---",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("隅だけ", [
        "X------O",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "O------X",
    ]);
    check_stable_partial("辺の石は、隅からつながっていれば安定、隅が空いていれば安定でない", [
        "XXX-----",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "-xxxxxx-",
    ]);
    check_stable_partial("埋まった辺は、隅が相手の石でも安定", [
        "OXXXXXXO",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("B2 は 4 方向とも安定石に隣接している（斜めの 1 方向は C1 だけ）", [
        "XXX-----",
        "XX------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("B2 は 3 方向だけ（C1-A3 の斜めが空いている）", [
        "XX------",
        "Xx------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("隣の安定石の色が違えば、安定としない", [
        "XXX-----",
        "Xo------",
        "X-------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("新しく安定になった石を起点に、何段も広がる", [
        "XXXXXX--",
        "XXXXX---",
        "XXXX----",
        "XXX-----",
        "XX------",
        "X-------",
        "--------",
        "--------",
    ]);
    check_stable_partial("途中が欠けると、そこから先へは広がらない", [
        "XXXXXX--",
        "X-xxx---",
        "Xxxx----",
        "Xxx-----",
        "Xx------",
        "X-------",
        "--------",
        "--------",
    ]);
    check_stable_partial("4 方向の列が埋まった石は、周りが相手の石でも安定", [
        "O--o--o-",
        "-o-o-o--",
        "--ooo---",
        "oooXoooo",
        "--ooo---",
        "-o-o-o--",
        "o--o--o-",
        "---o---O",
    ]);
    check_stable_partial("同じ形で、縦の列が 1 マス空いている", [
        "O--o--o-",
        "-o-o-o--",
        "--ooo---",
        "oooxoooo",
        "--ooo---",
        "-o-o-o--",
        "o--o--o-",
        "-------O",
    ]);
    check_stable_partial("埋まった列と、隣の安定石を組み合わせる（B2 の斜めだけ A3-C1 が埋まっている）", [
        "XXo-----",
        "XX------",
        "o-------",
        "--------",
        "--------",
        "--------",
        "--------",
        "--------",
    ]);
    check_stable_partial("全部埋まっていれば、すべて安定", [
        "XOXOXOXO",
        "OXOXOXOX",
        "XXOOXXOO",
        "OOXXOOXX",
        "XOOXXOOX",
        "OXXOOXXO",
        "XXXXOOOO",
        "OOOOXXXX",
    ]);
}
