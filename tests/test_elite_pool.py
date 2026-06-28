from data.types import BoardRecord
from patternboost.elite_pool import ElitePool


def rec(i, k):
    return BoardRecord(3, [(0, 0), (1, 2)][:k], 0, i, 'h', 'v', k, True, False, 0, [1,1,0], [1,0,1], {})


def test_elite_pool_capacity():
    pool = ElitePool(capacity=1)
    pool.add(rec(0, 1))
    pool.add(BoardRecord(3, [(0, 0), (1, 2), (2, 1)], 0, 1, 'h', 'v', 3, True, False, 0, [1,1,1], [1,1,1], {}))
    assert len(pool.records()) == 1
    assert pool.records()[0].k == 3
