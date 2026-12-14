use super::*;

#[test]
fn test_packed_hand_roundtrip() {
    assert_eq!(PackedHand::from(None).unpack(), None);
    assert_eq!(PackedHand::default().unpack(), None);
    assert_eq!(
        PackedHand::from(Some(Hand::Pass)).unpack(),
        Some(Hand::Pass)
    );
    for pos in 0..64 {
        assert_eq!(
            PackedHand::from(Some(Hand::Play(pos))).unpack(),
            Some(Hand::Play(pos))
        );
    }
}
