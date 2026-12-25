"""Split text into words and sentences."""
import re

_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def words(text):
    """Lower-cased words; an apostrophe inside a word ("don't") keeps it whole."""
    return [m.group(0).lower() for m in _WORD.finditer(text)]


def sentences(text):
    """Sentences split after '.', '!' or '?'; blank pieces are dropped."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
