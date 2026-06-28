from verify.verifier import verify_full_solution, verify_partial


def test_partial_rejects_triple():
    result = verify_partial(3, [(0, 0), (1, 1), (2, 2)])
    assert not result.valid
    assert result.violation_count == 1


def test_full_accepts_small_solution():
    points = [(0, 0), (0, 1), (1, 2), (1, 0), (2, 1), (2, 2)]
    result = verify_full_solution(3, points)
    assert result.valid, result.reasons
