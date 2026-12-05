"""Compare what a recogniser heard against what the chunk was supposed to say (spec sections 7-8).

The same normalisation is applied to both sides: case, punctuation, hyphenation, digits vs number words,
and British vs American spelling. These are the spec's "examples for individual review": they are not
used to wave flags through, only to stop equivalent written forms from raising flags at all. Everything
that still differs becomes a flag carrying its word span.
"""

from __future__ import annotations

import difflib
import re

from num2words import num2words

UK_US = {
    "neighbour": "neighbor", "colour": "color", "favour": "favor", "favourite": "favorite", "behaviour": "behavior",
    "honour": "honor", "labour": "labor", "humour": "humor", "rumour": "rumor", "harbour": "harbor",
    "defence": "defense", "offence": "offense", "licence": "license", "centre": "center", "metre": "meter",
    "litre": "liter", "fibre": "fiber", "theatre": "theater", "mould": "mold", "grey": "gray",
    "programme": "program", "catalogue": "catalog", "dialogue": "dialog", "analogue": "analog",
    "travelled": "traveled", "travelling": "traveling", "modelling": "modeling", "modelled": "modeled",
    "labelled": "labeled", "labelling": "labeling", "cancelled": "canceled", "judgement": "judgment",
    "ageing": "aging", "aluminium": "aluminum", "whilst": "while", "towards": "toward", "sceptical": "skeptical",
}
_NUMWORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
             "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion"}
_ISE = re.compile(r"(?<=[a-z]{3})(is)(e|es|ed|ing|ation|ations|er|ers)$")
_YSE = re.compile(r"(?<=[a-z]{2})ys(e|es|ed|ing)$")


def _spelling(word: str) -> str:
    stem_hit = next((k for k in UK_US if word.startswith(k)), None)
    if stem_hit:
        return UK_US[stem_hit] + word[len(stem_hit):]
    word = _ISE.sub(lambda m: "iz" + m.group(2), word)
    return _YSE.sub(lambda m: "yz" + m.group(1), word)


def _number_words(token: str) -> str:
    raw = token.replace(",", "")
    try:
        if re.fullmatch(r"\d+\.\d+", raw):
            return num2words(float(raw))
        if re.fullmatch(r"\d+", raw):
            return num2words(int(raw))
    except (OverflowError, ValueError):
        pass
    return token


def normalize_words(text: str) -> list[str]:
    t = text.lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"(\d)%", r"\1 percent", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"[-–—/]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # keep decimal points only
    t = re.sub(r"[^a-z0-9. ']", " ", t).replace("'", "")
    words = []
    for w in t.split():
        if re.fullmatch(r"\d+(\.\d+)?", w):
            words += re.sub(r"[-,]", " ", _number_words(w)).replace(" and ", " ").split()
        else:
            words.append(_spelling(w))
    # Spelled-out acronyms ("M C E D", from a pronunciation edit) vs recognisers writing "MCED": merge runs of
    # 2+ single letters into one token on both sides ('a' and 'i' alone are ordinary words, not merged).
    merged, run = [], []
    for w in words + [""]:
        if len(w) == 1 and w.isalpha():
            run.append(w)
            continue
        if len(run) >= 2:
            merged.append("".join(run))
        else:
            merged += run
        run = []
        if w:
            merged.append(w)
    words = merged
    # British number words ("nine hundred and fifty") vs digits expanded without "and": drop an "and" that
    # sits between two number words so both spoken forms compare equal.
    return [w for i, w in enumerate(words)
            if not (w == "and" and 0 < i < len(words) - 1 and words[i - 1] in _NUMWORDS and words[i + 1] in _NUMWORDS)]


def diff_flags(expected: str, heard: str) -> list[dict]:
    exp, got = normalize_words(expected), normalize_words(heard)
    sm = difflib.SequenceMatcher(a=exp, b=got, autojunk=False)
    flags = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        kind = {"delete": "omission", "insert": "addition", "replace": "substitution"}[op]
        # A long stretch of exact repeats of neighbouring expected words is a repetition.
        if kind == "addition" and got[j1:j2] and " ".join(got[j1:j2]) in " ".join(exp[max(0, i1 - (j2 - j1)):i1 + (j2 - j1)]):
            kind = "repetition"
        flags.append({"kind": kind, "exp_span": [i1, i2], "expected": " ".join(exp[i1:i2]),
                      "heard": " ".join(got[j1:j2])})
    return flags


def spans_overlap(a: list[int], b: list[int]) -> bool:
    if a[0] == a[1] or b[0] == b[1]:  # insertion point: same position counts as overlap
        return a[0] <= b[1] and b[0] <= a[1]
    return a[0] < b[1] and b[0] < a[1]
