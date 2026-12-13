import random
import re
import unicodedata

DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F\u200C\u200D]+")
MATRAS = set("\u093E\u093F\u0940\u0941\u0942\u0943\u0947\u0948\u094B\u094C")
CONSONANTS = set(chr(c) for c in range(0x0915, 0x093A))
INDEP_VOWELS = set(chr(c) for c in range(0x0905, 0x0915))
MODIFIERS = set("\u0901\u0902\u0903")
HALANTA = "\u094D"
NON_WORD_CHARS = set("\u0964\u0965") | set(chr(c) for c in range(0x0966, 0x0970))

MATRA_SWAPS = {
    "\u093F": ["\u0940"],  # ि -> ी
    "\u0940": ["\u093F"],  # ी -> ि
    "\u0941": ["\u0942"],  # ु -> ू
    "\u0942": ["\u0941"],  # ू -> ु
    "\u0947": ["\u0948"],  # े -> ै
    "\u0948": ["\u0947"],  # ै -> े
    "\u094B": ["\u094C"],  # ो -> ौ
    "\u094C": ["\u094B"],  # ौ -> ो
    "\u0907": ["\u0908"],  # इ -> ई
    "\u0908": ["\u0907"],  # ई -> इ
    "\u0909": ["\u090A"],  # उ -> ऊ
    "\u090A": ["\u0909"],  # ऊ -> उ
}

CONSONANT_SWAPS = {
    "श": ["स", "ष"],
    "ष": ["स", "श"],
    "स": ["श", "ष"],
    "व": ["ब"],
    "ब": ["व", "भ"],
    "भ": ["ब"],
    "ण": ["न"],
    "न": ["ण"],
    "क": ["ख"],
    "ख": ["क"],
    "ग": ["घ"],
    "घ": ["ग"],
    "च": ["छ"],
    "छ": ["च"],
    "ज": ["झ"],
    "झ": ["ज"],
    "त": ["थ", "ट"],
    "थ": ["त"],
    "द": ["ध", "ड"],
    "ध": ["द"],
    "प": ["फ"],
    "फ": ["प"],
    "ट": ["ठ", "त"],
    "ठ": ["ट"],
    "ड": ["ढ", "द"],
    "ढ": ["ड"],
}

CLUSTER_SWAPS = [
    ("क्ष", "छ"),
    ("छ", "क्ष"),
    ("ज्ञ", "ग्य"),
]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        ch for ch in text
        if ch in ("\u200C", "\u200D") or unicodedata.category(ch)[0] != "C"
    )
    return re.sub(r"\s+", " ", text).strip()


def is_valid_devanagari(word: str) -> bool:
    if not word or word[0] in MATRAS or word[0] in MODIFIERS or word[0] == HALANTA:
        return False
    prev = ""
    for ch in word:
        if ch in ("\u200C", "\u200D"):
            continue
        if ch == "\u093C":  # nukta attaches to consonant
            if prev not in CONSONANTS:
                return False
            continue
        if ch in MATRAS and prev not in CONSONANTS:
            return False
        if ch == HALANTA and prev not in CONSONANTS:
            return False
        if ch in MODIFIERS and prev in (HALANTA, ""):
            return False
        prev = ch
    return True


def is_eligible_word(word: str) -> bool:
    if len(word) < 3:
        return False
    if any(ch in NON_WORD_CHARS for ch in word):
        return False
    return any(ch in CONSONANTS for ch in word)


def _matra_swap_candidates(word: str) -> list[str]:
    out = []
    for i, ch in enumerate(word):
        if ch in MATRA_SWAPS:
            for rep in MATRA_SWAPS[ch]:
                out.append(word[:i] + rep + word[i + 1 :])
    return out


def _consonant_swap_candidates(word: str) -> list[str]:
    out = []
    for src, dst in CLUSTER_SWAPS:
        start = 0
        while True:
            idx = word.find(src, start)
            if idx == -1:
                break
            out.append(word[:idx] + dst + word[idx + len(src) :])
            start = idx + 1
    for i, ch in enumerate(word):
        if ch in CONSONANT_SWAPS:
            for rep in CONSONANT_SWAPS[ch]:
                if i == 0 and rep == "ण":
                    continue
                out.append(word[:i] + rep + word[i + 1 :])
    return out


def _nasal_halanta_candidates(word: str) -> list[str]:
    out = []
    for i, ch in enumerate(word):
        if ch == "\u0901":
            out.append(word[:i] + "\u0902" + word[i + 1 :])
        elif ch == "\u0902":
            out.append(word[:i] + "\u0901" + word[i + 1 :])
        elif ch == HALANTA:
            # Drop halanta between consonants or at word end
            out.append(word[:i] + word[i + 1 :])
    return out


def _typo_candidates(word: str) -> list[str]:
    out = []
    if len(word) >= 4:
        for i, ch in enumerate(word):
            if ch in MATRAS:
                out.append(word[:i] + word[i + 1 :])
    # Double a single consonant that isn't already part of a halanta conjunct
    for i, ch in enumerate(word):
        if i == 0 or word[i - 1] == HALANTA:
            continue
        if ch in CONSONANTS and (i + 1 >= len(word) or word[i + 1] != HALANTA):
            out.append(word[:i] + ch + HALANTA + ch + word[i + 1 :])
    return out


STRATEGIES = [
    ("matra_swap", _matra_swap_candidates, 0.35),
    ("consonant_swap", _consonant_swap_candidates, 0.35),
    ("nasal_halanta", _nasal_halanta_candidates, 0.15),
    ("typo", _typo_candidates, 0.15),
]


def mutate_word(
    word: str,
    valid_words: set[str] | None = None,
    rng: random.Random | None = None,
) -> tuple[str, str] | None:
    rng = rng or random.Random()
    order = rng.choices(
        STRATEGIES,
        weights=[w for _, _, w in STRATEGIES],
        k=len(STRATEGIES),
    )
    seen = set()
    ordered = []
    for item in order + STRATEGIES:
        if item[0] not in seen:
            seen.add(item[0])
            ordered.append(item)

    for error_type, fn, _ in ordered:
        cands = [
            c for c in fn(word)
            if c != word
            and is_valid_devanagari(c)
            and (valid_words is None or c not in valid_words)
        ]
        if cands:
            return rng.choice(cands), error_type
    return None


def inject_spelling_error(
    sentence: str,
    valid_words: set[str] | None = None,
    rng: random.Random | None = None,
) -> tuple[str, str] | None:
    rng = rng or random.Random()
    matches = [
        m for m in DEVANAGARI_WORD_RE.finditer(sentence)
        if is_eligible_word(m.group(0))
    ]
    if not matches:
        return None

    rng.shuffle(matches)
    for m in matches:
        res = mutate_word(m.group(0), valid_words=valid_words, rng=rng)
        if res is not None:
            mutated, error_type = res
            corrupted = sentence[: m.start()] + mutated + sentence[m.end() :]
            return corrupted, error_type
    return None


if __name__ == "__main__":
    samples = [
        "नेपाल एक सुन्दर र शान्त देश हो।",
        "विद्यार्थीहरू बिहानै विद्यालय जान्छन्।",
        "सरकारले नयाँ नीति लागू गरेको छ।",
    ]
    rng = random.Random(42)
    for s in samples:
        res = inject_spelling_error(s, rng=rng)
        print(s, "->", res)
