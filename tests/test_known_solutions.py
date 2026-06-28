from pathlib import Path

from training.known_solutions import load_achim_permutation_sequences


def test_load_achim_permutation_sequences_tmp(tmp_path: Path):
    path = tmp_path / 'solutions.jsonl'
    path.write_text('{"n": 3, "symmetry": "iden", "points": [[0,0],[0,1],[1,2],[1,0],[2,1],[2,2]], "valid": true}\n')
    seqs = load_achim_permutation_sequences(path, n_values={3})
    assert len(seqs) == 1
    assert sorted(seqs[0].A) == [0, 1, 2]
    assert sorted(seqs[0].B) == [0, 1, 2]
