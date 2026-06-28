from patternboost.generator import PatternBoostConfig, generate_one
from verify.verifier import verify_partial


def test_patternboost_generates_valid_partial():
    record = generate_one(PatternBoostConfig(n=5, samples=1, seed=0, rollout_count=0), 0)
    assert verify_partial(record.n, record.points).valid
    assert record.k <= 10
