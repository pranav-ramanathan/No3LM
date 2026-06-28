import json
from pathlib import Path

from experiments.n10_generalization import train_n10_model, evaluate_checkpoint


def test_n10_experiment_tiny(tmp_path: Path):
    corpus = tmp_path / 'solutions.jsonl'
    # This is a known valid n=10 code from Achim's README; point set is expanded here.
    corpus.write_text(json.dumps({
        'n': 10,
        'symmetry': 'full',
        'points': [[0,4],[0,5],[1,2],[1,7],[2,1],[2,8],[3,3],[3,6],[4,0],[4,9],[5,0],[5,9],[6,3],[6,6],[7,1],[7,8],[8,2],[8,7],[9,4],[9,5]],
        'valid': True,
    }) + '\n')
    ckpt, meta = train_n10_model(corpus=corpus, out_dir=tmp_path, steps=1, batch_size=1, d_model=64, heads=4, ffn_hidden=128, layers=1, n_max=16)
    assert ckpt.exists()
    summary = evaluate_checkpoint(checkpoint=ckpt, out_dir=tmp_path, eval_ns=[10], samples_per_n=1, seed=0)
    assert summary['10']['samples'] == 1
