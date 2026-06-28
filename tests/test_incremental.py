from verify.incremental import IncrementalLineState


def test_incremental_blocks_collinear_third_point():
    state = IncrementalLineState(4)
    assert state.add((0, 0))
    assert state.add((1, 1))
    assert not state.can_add((2, 2))
