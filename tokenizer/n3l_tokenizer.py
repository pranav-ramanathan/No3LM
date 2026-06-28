from __future__ import annotations

from dataclasses import dataclass

from data.types import PartialPointSequence, PermutationSequence

SPECIAL_TOKENS = [
    '<PAD>', '<BOS>', '<EOS>', '<A>', '<B>', '<P>', '<MODE=FULL>', '<MODE=PARTIAL>',
    '<TARGET=2N>', '<SOURCE=known>', '<SOURCE=patternboost>', '<SOURCE=synthetic>',
    '<VALID=0>', '<VALID=1>', '<SYM=none>', '<SEP>'
]


@dataclass(frozen=True)
class TokenIds:
    pad: int
    bos: int
    eos: int
    a: int
    b: int
    p: int


class N3LTokenizer:
    def __init__(self, n_max: int = 128):
        self.n_max = n_max
        tokens = list(SPECIAL_TOKENS)
        tokens += [f'<N_{i}>' for i in range(2, n_max + 1)]
        tokens += [f'<K_{i}>' for i in range(0, 2 * n_max + 1)]
        tokens += [f'R{i:03d}' for i in range(n_max)]
        tokens += [f'C{i:03d}' for i in range(n_max)]
        tokens += ['<N>']
        self.itos = tokens
        self.stoi = {tok: i for i, tok in enumerate(tokens)}
        self.ids = TokenIds(
            pad=self.stoi['<PAD>'], bos=self.stoi['<BOS>'], eos=self.stoi['<EOS>'],
            a=self.stoi['<A>'], b=self.stoi['<B>'], p=self.stoi['<P>'],
        )

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def token_to_id(self, token: str) -> int:
        return self.stoi[token]

    def id_to_token(self, idx: int) -> str:
        return self.itos[int(idx)]

    def column_id(self, c: int) -> int:
        if not 0 <= c < self.n_max:
            raise ValueError(f'column out of tokenizer range: {c}')
        return self.stoi[f'C{c:03d}']

    def row_id(self, r: int) -> int:
        if not 0 <= r < self.n_max:
            raise ValueError(f'row out of tokenizer range: {r}')
        return self.stoi[f'R{r:03d}']

    def column_from_id(self, idx: int) -> int | None:
        tok = self.id_to_token(idx)
        return int(tok[1:]) if tok.startswith('C') and tok[1:].isdigit() else None

    def full_prompt(self, n: int, symmetry: str = 'none', generic_n: bool = False) -> list[int]:
        n_token = '<N>' if generic_n else f'<N_{n}>'
        return [
            self.stoi['<BOS>'], self.stoi['<MODE=FULL>'], self.stoi['<TARGET=2N>'],
            self.stoi[n_token], self.stoi[f'<SYM={symmetry}>'], self.stoi['<A>'],
        ]

    def encode_full(self, seq: PermutationSequence, generic_n: bool = False) -> list[int]:
        ids = self.full_prompt(seq.n, seq.symmetry, generic_n=generic_n)
        ids += [self.column_id(c) for c in seq.A]
        ids += [self.stoi['<B>']]
        ids += [self.column_id(c) for c in seq.B]
        ids += [self.stoi['<EOS>']]
        return ids

    def encode_partial(self, seq: PartialPointSequence, generic_n: bool = False) -> list[int]:
        valid_tok = '<VALID=1>' if seq.valid else '<VALID=0>'
        n_token = '<N>' if generic_n else f'<N_{seq.n}>'
        ids = [
            self.stoi['<BOS>'], self.stoi['<MODE=PARTIAL>'], self.stoi['<SOURCE=patternboost>'],
            self.stoi[n_token], self.stoi[f'<K_{seq.k}>'], self.stoi[valid_tok],
        ]
        for r, c in seq.points:
            ids += [self.stoi['<P>'], self.row_id(r), self.column_id(c)]
        ids.append(self.stoi['<EOS>'])
        return ids

    def decode_full_tokens(self, ids: list[int]) -> PermutationSequence:
        toks = [self.id_to_token(i) for i in ids]
        n_tok = next(t for t in toks if t.startswith('<N_'))
        n = int(n_tok[3:-1])
        a_pos = toks.index('<A>')
        b_pos = toks.index('<B>')
        eos_pos = toks.index('<EOS>') if '<EOS>' in toks else len(toks)
        A = [int(t[1:]) for t in toks[a_pos + 1:b_pos] if t.startswith('C')]
        B = [int(t[1:]) for t in toks[b_pos + 1:eos_pos] if t.startswith('C')]
        return PermutationSequence(n=n, A=A, B=B)
