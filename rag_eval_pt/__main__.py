import argparse

from .evaluate import load_jsonl, run_all, to_markdown


def main() -> None:
    p = argparse.ArgumentParser(prog="rag-eval-pt", description=__doc__)
    p.add_argument("corpus", help="JSONL with id, text")
    p.add_argument("questions", help="JSONL with question, relevant (list of ids)")
    p.add_argument("-k", type=int, default=3)
    a = p.parse_args()
    res = run_all(a.corpus, a.questions, a.k)
    print(to_markdown(res, a.k, len(load_jsonl(a.corpus)), len(load_jsonl(a.questions))))


main()
