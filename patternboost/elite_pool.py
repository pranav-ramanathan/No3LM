from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from data.canonicalize import canonical_signature
from data.types import BoardRecord


@dataclass
class ElitePool:
    capacity: int
    heap: list[tuple[int, str, BoardRecord]] = field(default_factory=list)
    signatures: set[str] = field(default_factory=set)

    def add(self, record: BoardRecord) -> None:
        sig = canonical_signature(record.n, record.points)
        if sig in self.signatures:
            return
        item = (record.k, sig, record)
        if len(self.heap) < self.capacity:
            heapq.heappush(self.heap, item)
            self.signatures.add(sig)
            return
        if item[:2] > self.heap[0][:2]:
            _, old_sig, _ = heapq.heapreplace(self.heap, item)
            self.signatures.discard(old_sig)
            self.signatures.add(sig)

    def records(self) -> list[BoardRecord]:
        return [item[2] for item in sorted(self.heap, key=lambda x: (x[0], x[1]), reverse=True)]
