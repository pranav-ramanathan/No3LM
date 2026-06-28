from data.types import PartialPointSequence, PermutationSequence
from tokenizer.n3l_tokenizer import N3LTokenizer


def test_full_round_trip():
    tok = N3LTokenizer(n_max=8)
    seq = PermutationSequence(n=4, A=[0, 1, 2, 3], B=[1, 2, 3, 0])
    out = tok.decode_full_tokens(tok.encode_full(seq))
    assert out.n == 4
    assert out.A == seq.A
    assert out.B == seq.B


def test_partial_encodes():
    tok = N3LTokenizer(n_max=8)
    ids = tok.encode_partial(PartialPointSequence(n=4, points=[(0, 1), (1, 3)]))
    assert ids[0] == tok.ids.bos
    assert ids[-1] == tok.ids.eos
