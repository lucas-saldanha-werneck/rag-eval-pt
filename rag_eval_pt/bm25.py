import math
from collections import Counter


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df = Counter()
        for d in self.tf:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: list[str], i: int) -> float:
        s = 0.0
        for t in query:
            f = self.tf[i].get(t, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))
            s += self.idf[t] * f * (self.k1 + 1) / denom
        return s

    def rank(self, query: list[str]) -> list[int]:
        scores = [(self.score(query, i), i) for i in range(len(self.tf))]
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [i for s, i in scores if s > 0]
