import re
import unicodedata

STOPWORDS = frozenset(
    "a o as os um uma uns umas de do da dos das em no na nos nas por para com sem "
    "e ou que se ao aos como qual quais quando onde eu meu minha seu sua ser ter "
    "e foi sao esta estou pode posso preciso".split()
)


def fold_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def stem(w: str) -> str:
    """Very light Portuguese suffix stripping. Not a full stemmer."""
    for suf in ("coes", "cao", "mente", "ados", "adas", "ado", "ada", "ar", "er", "ir", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tokenize(text: str, *, fold: bool, stop: bool, stemming: bool) -> list[str]:
    t = text.lower()
    if fold:
        t = fold_accents(t)
    toks = re.findall(r"\w+", t)
    if stop:
        sw = {fold_accents(x) for x in STOPWORDS} if fold else STOPWORDS
        toks = [x for x in toks if x not in sw]
    if stemming:
        toks = [stem(x) for x in toks]
    return toks
