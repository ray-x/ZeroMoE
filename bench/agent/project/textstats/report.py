"""Plain-text report for a piece of text."""
from collections import Counter

from .stats import mean, median
from .tokenize import sentences, words


def top_words(text, n=3):
    """The n most frequent words; ties are broken alphabetically."""
    counts = Counter(words(text))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:n]


def format_report(text):
    ws = words(text)
    lengths = [len(w) for w in ws]
    lines = [
        f"words: {len(ws)}",
        f"unique: {len(set(ws))}",
        f"sentences: {len(sentences(text))}",
        f"mean length: {mean(lengths):.2f}",
        f"median length: {median(lengths)}",
    ]
    for word, count in top_words(text):
        lines.append(f"top: {word} x{count}")
    return "\n".join(lines)
