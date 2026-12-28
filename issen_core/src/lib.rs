#![feature(portable_simd)]
#![cfg_attr(test, feature(test))]
pub mod any_eval;
pub mod bits;
pub mod board;
pub mod endgame;
pub mod eval;
pub mod hand;
pub mod last_cache;
pub mod midgame;
pub mod pattern_eval;
pub mod pattern_mlp_eval;
mod pool;
pub mod search;
pub mod setup;
pub mod table;
#[cfg(test)]
mod test_util;
pub mod think;
pub mod ybwc;
