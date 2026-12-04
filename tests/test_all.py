import unittest
from pathlib import Path

from rag_eval_pt.bm25 import BM25
from rag_eval_pt.evaluate import evaluate, flips, run_all, to_markdown
from rag_eval_pt.metrics import recall_at_k, reciprocal_rank
from rag_eval_pt.text import fold_accents, stem, tokenize

DATA = Path(__file__).resolve().parent.parent / "data"
CORPUS, QUESTIONS = DATA / "example_corpus.jsonl", DATA / "example_questions.jsonl"


class TextTests(unittest.TestCase):
    def test_fold_accents(self):
        self.assertEqual(fold_accents("renovação é grátis"), "renovacao e gratis")

    def test_tokenize_stopwords_and_fold(self):
        t = tokenize("O seguro de Incêndio", fold=True, stop=True, stemming=False)
        self.assertEqual(t, ["seguro", "incendio"])

    def test_stem_keeps_short_words(self):
        self.assertEqual(stem("casa"), "casa")
        self.assertEqual(stem("renovacoes"), "renova")


class MetricTests(unittest.TestCase):
    def test_recall(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], {"a", "c"}, 2), 0.5)
        self.assertEqual(recall_at_k(["a"], set(), 3), 0.0)

    def test_rr(self):
        self.assertEqual(reciprocal_rank(["x", "a"], {"a"}), 0.5)
        self.assertEqual(reciprocal_rank(["x"], {"a"}), 0.0)


class BM25Tests(unittest.TestCase):
    def test_exact_term_ranks_first(self):
        idx = BM25([["gato", "preto"], ["cachorro", "branco"], ["gato", "gato", "branco"]])
        self.assertEqual(idx.rank(["cachorro"]), [1])
        self.assertEqual(idx.rank(["gato"])[0], 2)

    def test_no_match_returns_empty(self):
        self.assertEqual(BM25([["a"]]).rank(["z"]), [])


class EvaluateTests(unittest.TestCase):
    def test_accent_folding_matters_on_toy_case(self):
        corpus = [{"id": "d1", "text": "Cobertura de incêndio"}, {"id": "d2", "text": "Outro assunto"}]
        qs = [{"question": "incendio", "relevant": ["d1"]}]
        off = evaluate(corpus, qs, 1, fold=False, stop=False, stemming=False)
        on = evaluate(corpus, qs, 1, fold=True, stop=False, stemming=False)
        self.assertEqual(off["recall"], 0.0)
        self.assertEqual(on["recall"], 1.0)

    def test_example_data_runs_and_is_deterministic(self):
        a = run_all(CORPUS, QUESTIONS)
        b = run_all(CORPUS, QUESTIONS)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 4)
        for r in a.values():
            self.assertTrue(0.0 <= r["recall"] <= 1.0)

    def test_report_has_table_and_flips(self):
        res = run_all(CORPUS, QUESTIONS)
        md = to_markdown(res, 3, 15, 16)
        self.assertIn("| Config |", md)
        self.assertIn("Changes between steps", md)

    def test_flips_empty_when_nothing_changes(self):
        r = {"a": {"misses": ["q"]}, "b": {"misses": ["q"]}}
        self.assertEqual(flips(r), [])


if __name__ == "__main__":
    unittest.main()
