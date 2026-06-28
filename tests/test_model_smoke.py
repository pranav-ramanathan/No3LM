import torch

from models.config import NoThreeLMConfig
from models.no_three_lm import NoThreeLM
from tokenizer.n3l_tokenizer import N3LTokenizer


def test_model_forward_loss():
    tok = N3LTokenizer(n_max=8)
    model = NoThreeLM(NoThreeLMConfig(vocab_size=tok.vocab_size, n_max=8, layers=1, d_model=64, heads=4, ffn_hidden=128))
    x = torch.tensor([[tok.ids.bos, tok.token_to_id('<MODE=FULL>'), tok.token_to_id('<TARGET=2N>')]])
    logits, loss = model(x, labels=x)
    assert logits.shape[:2] == x.shape
    assert loss is not None
    assert torch.isfinite(loss)
