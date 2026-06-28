from decode.masks import DecodeState, allowed_column_mask


def test_permutation_mask_blocks_repeated_a():
    state = DecodeState(4)
    state.update_column(2)
    mask = allowed_column_mask(state, mask_mode='permutation')
    assert not mask[2]


def test_collinearity_mask_blocks_third_point():
    state = DecodeState(4)
    state.update_column(0)  # A row 0
    state.update_column(1)  # A row 1
    mask = allowed_column_mask(state, mask_mode='permutation_collinearity')
    assert not mask[2]
