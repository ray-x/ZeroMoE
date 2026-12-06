import unittest

from textstats.report import format_report, top_words

TEXT = "The cat sat. The dog sat! A bird flew over the cat?"


class ReportTest(unittest.TestCase):
    def test_top_words_break_ties_alphabetically(self):
        self.assertEqual(top_words(TEXT), [("the", 3), ("cat", 2), ("sat", 2)])

    def test_report(self):
        expected = "\n".join([
            "words: 12",
            "unique: 8",
            "sentences: 3",
            "mean length: 3.08",
            "median length: 3.0",
            "top: the x3",
            "top: cat x2",
            "top: sat x2",
        ])
        self.assertEqual(format_report(TEXT), expected)


if __name__ == "__main__":
    unittest.main()
