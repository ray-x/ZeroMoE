import unittest

from textstats.tokenize import sentences, words


class TokenizeTest(unittest.TestCase):
    def test_lowercase_and_digits(self):
        self.assertEqual(words("Route 66 is Open"), ["route", "66", "is", "open"])

    def test_apostrophe_stays_inside_word(self):
        self.assertEqual(words("Don't stop, it's fine"), ["don't", "stop", "it's", "fine"])

    def test_sentences(self):
        self.assertEqual(sentences("One. Two! Three?  "), ["One.", "Two!", "Three?"])


if __name__ == "__main__":
    unittest.main()
