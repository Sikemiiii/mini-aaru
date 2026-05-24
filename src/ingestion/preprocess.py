"""
preprocess.py — Clean, deduplicate, and compute per-user behavioral stats.

This turns the raw unified DataFrame into:
  1. A cleaned reviews file (data/processed/unified.parquet)
  2. A per-user stats file (data/processed/user_stats.parquet)

Per-user stats are what the persona builder uses.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"


# ─── TEXT CLEANING ─────────────────────────────────────────────────────────

_WHITESPACE = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+")
_HTML = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text


def preprocess_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and deduplicate the unified reviews DataFrame.
    """
    print(f"[PREPROCESS] Input: {len(df):,} rows")

    # Basic type coercion
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").clip(1, 5)
    df["review_text"] = df["review_text"].fillna("").astype(str).apply(clean_text)

    # Drop rows with missing critical fields
    df = df.dropna(subset=["user_id", "item_id", "rating"])
    df = df[df["review_text"].str.len() >= 10]

    # Deduplicate: same user + item keeps highest-rated review
    df = (
        df.sort_values("rating", ascending=False)
        .drop_duplicates(subset=["user_id", "item_id"], keep="first")
        .reset_index(drop=True)
    )

    print(f"[PREPROCESS] After cleaning: {len(df):,} rows")
    return df


# ─── PER-USER STATS ────────────────────────────────────────────────────────

def compute_user_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-user behavioral stats used by the persona builder.

    Returns a DataFrame with columns:
        user_id, review_count, avg_rating, rating_std,
        top_categories, source_domains, vocab_richness,
        avg_review_len, cold_start
    """
    print("[STATS] Computing per-user stats...")

    # Rating stats
    rating_stats = df.groupby("user_id").agg(
        review_count=("rating", "count"),
        avg_rating=("rating", "mean"),
        rating_std=("rating", "std"),
    ).reset_index()
    rating_stats["rating_std"] = rating_stats["rating_std"].fillna(0.0)

    # Rating style: generous / critical / neutral
    def _rating_style(avg: float, std: float) -> str:
        if avg >= 4.2:
            return "generous"
        elif avg <= 3.0:
            return "critical"
        else:
            return "neutral"

    rating_stats["rating_style"] = rating_stats.apply(
        lambda r: _rating_style(r["avg_rating"], r["rating_std"]), axis=1
    )

    # Source domains per user
    domain_agg = (
        df.groupby("user_id")["domain"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .reset_index()
        .rename(columns={"domain": "source_domains"})
    )

    # Average review length + vocab richness
    df["_words"] = df["review_text"].str.split()
    df["_word_count"] = df["_words"].apply(len)
    df["_unique_words"] = df["_words"].apply(lambda w: len(set(w)))

    text_stats = df.groupby("user_id").agg(
        avg_review_len=("_word_count", "mean"),
        vocab_richness=("_unique_words", "mean"),
    ).reset_index()

    # Vocab style: formal / casual / pidgin-aware
    def _vocab_style(richness: float, avg_len: float) -> str:
        # Heuristic: high richness + long reviews → formal
        if richness > 60 and avg_len > 80:
            return "formal"
        elif avg_len < 30:
            return "casual"
        else:
            return "casual"   # default; nigerian_context layer will refine

    text_stats["vocab_style"] = text_stats.apply(
        lambda r: _vocab_style(r["vocab_richness"], r["avg_review_len"]), axis=1
    )

    # Top categories from metadata
    def _top_categories(group) -> list[str]:
        cats = []
        for m in group:
            if isinstance(m, dict):
                c = m.get("category") or m.get("shelves") or []
                if isinstance(c, str) and c:
                    cats.append(c.lower())
                elif isinstance(c, list):
                    cats.extend([s.lower() for s in c if s])
        from collections import Counter
        top = [k for k, _ in Counter(cats).most_common(5)]
        return top or ["general"]

    meta_agg = (
        df.groupby("user_id")["metadata"]
        .apply(_top_categories)
        .reset_index()
        .rename(columns={"metadata": "top_categories"})
    )

    # Cold-start flag: fewer than 5 reviews
    rating_stats["cold_start"] = rating_stats["review_count"] < 5

    # Merge everything
    user_stats = (
        rating_stats
        .merge(domain_agg, on="user_id", how="left")
        .merge(text_stats[["user_id", "avg_review_len", "vocab_richness", "vocab_style"]], on="user_id", how="left")
        .merge(meta_agg, on="user_id", how="left")
    )

    # Cleanup temp columns
    df.drop(columns=["_words", "_word_count", "_unique_words"], inplace=True, errors="ignore")

    print(f"[STATS] Built stats for {len(user_stats):,} unique users.")
    return user_stats


def run_pipeline(input_path: Path | None = None, output_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full preprocessing pipeline. Returns (clean_reviews, user_stats)."""
    from src.ingestion.loaders import load_unified, save_unified, OUTPUT_PATH

    if input_path is None:
        input_path = OUTPUT_PATH

    df_raw = load_unified(input_path)
    df_clean = preprocess_reviews(df_raw)
    save_unified(df_clean, output_dir / "unified.parquet")

    user_stats = compute_user_stats(df_clean)
    user_stats.to_parquet(output_dir / "user_stats.parquet", index=False)
    print(f"[PIPELINE] Saved user_stats → {output_dir / 'user_stats.parquet'}")

    return df_clean, user_stats


if __name__ == "__main__":
    run_pipeline()
