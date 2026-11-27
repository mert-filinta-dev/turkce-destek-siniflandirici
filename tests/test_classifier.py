import tempfile
import unittest
from pathlib import Path

from src import NaiveBayesClassifier, tokenize, turkish_lower, urgency


class TestText(unittest.TestCase):
    def test_turkish_lower(self):
        self.assertEqual(turkish_lower("ISPARTA İZMİR"), "ısparta izmir")

    def test_tokenize_drops_stopwords_and_stems(self):
        self.assertEqual(tokenize("Merhaba, çekimimi bekliyorum!"), ["çekim", "bekli"])


class TestClassifier(unittest.TestCase):
    def setUp(self):
        texts = ["çekim bekliyor", "çekim gelmedi", "kimlik reddedildi", "kimlik belgesi onay"]
        labels = ["para_cekme", "para_cekme", "hesap_dogrulama", "hesap_dogrulama"]
        self.model = NaiveBayesClassifier().fit(texts, labels)

    def test_predict(self):
        self.assertEqual(self.model.predict("çekimim hâlâ gelmedi"), "para_cekme")
        self.assertEqual(self.model.predict("kimliğim reddedildi"), "hesap_dogrulama")

    def test_probabilities_sum_to_one(self):
        self.assertAlmostEqual(sum(self.model.predict_proba("çekim").values()), 1.0)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.json"
            self.model.save(path)
            loaded = NaiveBayesClassifier.load(path)
            self.assertEqual(loaded.predict("çekim gelmedi"), "para_cekme")

    def test_errors(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit([], [])
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict("x")


class TestUrgency(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(urgency("Hesabım hacklendi"), "high")
        self.assertEqual(urgency("Yatırma 3 saattir bekliyor"), "medium")
        self.assertEqual(urgency("Komisyon oranı nedir"), "low")
        self.assertEqual(urgency("Çekim limiti nedir", "para_cekme"), "medium")


if __name__ == "__main__":
    unittest.main()
