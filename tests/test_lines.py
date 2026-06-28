from verify.lines import canonical_line, collinear, points_on_line_in_grid


def test_canonical_line_sign_is_stable():
    assert canonical_line((0, 0), (1, 1)) == canonical_line((1, 1), (0, 0))


def test_collinear():
    assert collinear((0, 0), (1, 1), (2, 2))
    assert not collinear((0, 0), (1, 1), (2, 3))


def test_points_on_line():
    line = canonical_line((0, 0), (2, 2))
    assert points_on_line_in_grid(line, 3) == [(0, 0), (1, 1), (2, 2)]
