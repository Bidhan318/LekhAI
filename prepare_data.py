import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from spelling import DEVANAGARI_WORD_RE, inject_spelling_error, normalize_text

DEFAULT_DATASET = "sumitaryal/nepali_grammatical_error_detection"
DATA_DIR = Path("data")


def _detect_columns(row: dict) -> tuple[str, str]:
    text_col = next(
        (k for k in ("sentence", "text", "input", "correct") if k in row),
        None,
    )
    label_col = next(
        (k for k in ("label", "labels", "target", "is_correct") if k in row),
        None,
    )
    if not text_col or not label_col:
        raise KeyError(f"Could not infer text/label columns from keys: {list(row.keys())}")
    return text_col, label_col


def _is_good_sentence(text: str, min_words: int = 4, max_words: int = 50) -> bool:
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if "http://" in text or "https://" in text:
        return False
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return False
    dev_chars = sum(1 for ch in non_space if "\u0900" <= ch <= "\u097F")
    return (dev_chars / len(non_space)) >= 0.8


def cmd_inspect(args: argparse.Namespace) -> None:
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    rows = list(ds.take(args.limit))
    if not rows:
        print("No rows returned.")
        return

    text_col, label_col = _detect_columns(rows[0])
    print(f"Columns: {list(rows[0].keys())}")
    print(f"Using text_col={text_col!r}, label_col={label_col!r}")
    print("Label counts in sample:", dict(Counter(r[label_col] for r in rows)))
    print("\nSample clean (label==0 in source) rows:")
    shown = 0
    for r in rows:
        if r[label_col] == 0:
            print(f"  - {normalize_text(str(r[text_col]))}")
            shown += 1
            if shown >= 5:
                break


def cmd_collect(args: argparse.Namespace) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    seen = set()
    clean_rows = []
    word_counts: Counter[str] = Counter()
    text_col = args.text_col
    label_col = args.label_col

    pbar = tqdm(total=args.target, desc="Collecting clean sentences")
    for row in ds:
        if text_col is None or label_col is None:
            text_col, label_col = _detect_columns(row)

        if row[label_col] != args.source_clean_label:
            continue

        text = normalize_text(str(row[text_col]))
        if text in seen or not _is_good_sentence(text):
            continue

        seen.add(text)
        clean_rows.append(text)
        for m in DEVANAGARI_WORD_RE.finditer(text):
            word_counts[m.group(0)] += 1

        pbar.update(1)
        if len(clean_rows) >= args.target:
            break
    pbar.close()

    pool_path = DATA_DIR / "clean_pool.parquet"
    vocab_path = DATA_DIR / "valid_words.json"

    pd.DataFrame({"text": clean_rows}).to_parquet(pool_path, index=False)
    valid_words = sorted(w for w, c in word_counts.items() if c >= args.min_word_freq)
    vocab_path.write_text(json.dumps(valid_words, ensure_ascii=False), encoding="utf-8")

    print(f"Saved {len(clean_rows)} clean sentences -> {pool_path}")
    print(f"Saved {len(valid_words)} valid words -> {vocab_path}")


def _build_split(
    sentences: list[str],
    valid_words: set[str],
    rng: random.Random,
) -> pd.DataFrame:
    mid = len(sentences) // 2
    true_part = sentences[:mid]
    cand_false = sentences[mid:]

    rows = [
        {"text": s, "label": 1, "error_type": "clean", "clean_text": s}
        for s in true_part
    ]

    false_rows = []
    for s in cand_false:
        res = inject_spelling_error(s, valid_words=valid_words, rng=rng)
        if res is None:
            continue
        corrupted, err_type = res
        false_rows.append(
            {"text": corrupted, "label": 0, "error_type": err_type, "clean_text": s}
        )

    # Keep classes balanced if some candidates could not be mutated
    n = min(len(rows), len(false_rows))
    balanced = rows[:n] + false_rows[:n]
    rng.shuffle(balanced)
    return pd.DataFrame(balanced)


def cmd_build(args: argparse.Namespace) -> None:
    pool_path = DATA_DIR / "clean_pool.parquet"
    vocab_path = DATA_DIR / "valid_words.json"

    df = pd.read_parquet(pool_path)
    sentences = df["text"].tolist()
    if args.size and args.size < len(sentences):
        sentences = sentences[: args.size]

    valid_words = set(json.loads(vocab_path.read_text(encoding="utf-8")))
    rng = random.Random(args.seed)
    rng.shuffle(sentences)

    n = len(sentences)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": sentences[:n_train],
        "val": sentences[n_train : n_train + n_val],
        "test": sentences[n_train + n_val :],
    }

    split_dfs = {}
    for name, sents in splits.items():
        split_df = _build_split(sents, valid_words=valid_words, rng=rng)
        out_path = DATA_DIR / f"{name}.parquet"
        split_df.to_parquet(out_path, index=False)
        split_dfs[name] = split_df
        counts = split_df["label"].value_counts().to_dict()
        print(f"{name}: {len(split_df)} rows (labels={counts}) -> {out_path}")

    # Sanity checks
    train_base = set(split_dfs["train"]["clean_text"])
    val_base = set(split_dfs["val"]["clean_text"])
    test_base = set(split_dfs["test"]["clean_text"])
    assert not (train_base & val_base), "Overlap between train and val!"
    assert not (train_base & test_base), "Overlap between train and test!"
    assert not (val_base & test_base), "Overlap between val and test!"

    for name, sdf in split_dfs.items():
        bad = sdf[(sdf["label"] == 0) & (sdf["text"] == sdf["clean_text"])]
        assert len(bad) == 0, f"{name} has label==0 rows identical to clean_text!"

    print("\nSample injected spelling errors (from train):")
    sample_false = split_dfs["train"][split_dfs["train"]["label"] == 0].head(10)
    for _, row in sample_false.iterrows():
        print(f"  [{row['error_type']}] {row['clean_text']}  -->  {row['text']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare true vs spelling-error Nepali subset.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Stream a small sample to check columns and labels.")
    p_ins.add_argument("--dataset", default=DEFAULT_DATASET)
    p_ins.add_argument("--split", default="train")
    p_ins.add_argument("--limit", type=int, default=100)

    p_col = sub.add_parser("collect", help="Stream and save clean (no-error) sentences.")
    p_col.add_argument("--dataset", default=DEFAULT_DATASET)
    p_col.add_argument("--split", default="train")
    p_col.add_argument("--target", type=int, default=20000)
    p_col.add_argument("--source-clean-label", type=int, default=0)
    p_col.add_argument("--min-word-freq", type=int, default=1)
    p_col.add_argument("--text-col", default=None)
    p_col.add_argument("--label-col", default=None)

    p_bld = sub.add_parser("build", help="Split clean pool and inject spelling errors.")
    p_bld.add_argument("--size", type=int, default=None, help="Optional max clean sentences to use.")
    p_bld.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "inspect":
        cmd_inspect(args)
    elif args.command == "collect":
        cmd_collect(args)
    elif args.command == "build":
        cmd_build(args)


if __name__ == "__main__":
    main()
