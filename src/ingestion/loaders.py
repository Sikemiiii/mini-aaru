from __future__ import annotations
import json
import re
from pathlib import Path
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = PROCESSED_DIR / "unified.parquet"
UNIFIED_COLS = ["user_id", "item_id", "rating", "review_text", "domain", "metadata"]

def _parse_rating(val) -> float:
    if isinstance(val, (int, float)):
        return max(1.0, min(5.0, float(val)))
    match = re.search(r"(\d+(?:\.\d+)?)", str(val))
    return float(match.group(1)) if match else 3.0

def load_yelp(path=None, max_rows=200_000):
    if path is None:
        path = RAW_DIR / "yelp_academic_dataset_review.json"
    if not path.exists():
        print(f"[YELP] Not found: {path}"); return pd.DataFrame(columns=UNIFIED_COLS)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Yelp", unit="rows")):
            if max_rows and i >= max_rows: break
            try:
                rec = json.loads(line.strip())
            except: continue
            uid = rec.get("user_id", "")
            iid = rec.get("business_id", "")
            text = (rec.get("text") or "").strip()
            if not uid or not iid or not text: continue
            rows.append({"user_id": f"yelp_{uid}", "item_id": f"yelp_{iid}",
                "rating": _parse_rating(rec.get("stars", 3)),
                "review_text": text[:2000], "domain": "yelp",
                "metadata": {"date": rec.get("date", "")}})
    df = pd.DataFrame(rows, columns=UNIFIED_COLS)
    print(f"[YELP] Loaded {len(df):,} reviews."); return df

def load_amazon(path=None, max_rows=200_000):
    if path is None:
        path = RAW_DIR / "amazon_reviews.csv"
    if not path.exists():
        print(f"[AMAZON] Not found: {path}"); return pd.DataFrame(columns=UNIFIED_COLS)
    df_raw = pd.read_csv(path, nrows=max_rows, on_bad_lines="skip", engine="python", quoting=3)
    print(f"[AMAZON] Columns: {list(df_raw.columns)}")
    rows = []
    for _, rec in tqdm(df_raw.iterrows(), desc="Amazon", total=len(df_raw)):
        uid = str(rec.get("Profile Link") or rec.get("Reviewer Name") or "")
        text = str(rec.get("Review Text") or "").strip()
        title = str(rec.get("Review Title") or "")
        rating = _parse_rating(rec.get("Rating", 3))
        if not uid or not text or len(text) < 10: continue
        item_id = re.sub(r'\W+', '_', title[:40]) if title else f"item_{_}"
        rows.append({"user_id": f"amazon_{uid[:50]}", "item_id": f"amazon_{item_id}",
            "rating": rating, "review_text": text[:2000], "domain": "amazon",
            "metadata": {"title": title, "date": str(rec.get("Review Date", ""))}})
    df = pd.DataFrame(rows, columns=UNIFIED_COLS)
    print(f"[AMAZON] Loaded {len(df):,} reviews."); return df

def load_goodreads(path=None, max_rows=200_000):
    """Goodreads file is book metadata — generate synthetic review rows from ratings."""
    if path is None:
        path = RAW_DIR / "goodreads_clean.csv"
    if not path.exists():
        print(f"[GOODREADS] Not found: {path}"); return pd.DataFrame(columns=UNIFIED_COLS)
    df_raw = pd.read_csv(path, nrows=max_rows, on_bad_lines="skip", engine="python", quoting=3)
    print(f"[GOODREADS] Columns: {list(df_raw.columns)}")
    rows = []
    for _, rec in tqdm(df_raw.iterrows(), desc="Goodreads", total=len(df_raw)):
        title = str(rec.get("title") or "")
        authors = str(rec.get("authors") or "")
        avg_rating = _parse_rating(rec.get("average_rating", 3))
        book_id = str(rec.get("bookID") or rec.get("isbn") or _)
        if not title: continue
        text = f"{title} by {authors}. A book with an average rating of {avg_rating}."
        rows.append({"user_id": f"goodreads_reader_{book_id}",
            "item_id": f"goodreads_{book_id}",
            "rating": avg_rating, "review_text": text, "domain": "goodreads",
            "metadata": {"title": title, "authors": authors,
                "pages": str(rec.get("  num_pages") or rec.get("num_pages") or ""),
                "publisher": str(rec.get("publisher") or "")}})
    df = pd.DataFrame(rows, columns=UNIFIED_COLS)
    print(f"[GOODREADS] Loaded {len(df):,} book records."); return df

def load_all(max_rows_per_source=200_000):
    dfs = [load_yelp(max_rows=max_rows_per_source),
           load_amazon(max_rows=max_rows_per_source),
           load_goodreads(max_rows=max_rows_per_source)]
    combined = pd.concat([d for d in dfs if not d.empty], ignore_index=True)
    print(f"\n[UNIFIED] Total rows: {len(combined):,}"); return combined

def save_unified(df, path=OUTPUT_PATH):
    df = df.copy()
    df["metadata"] = df["metadata"].apply(lambda x: json.dumps(x) if isinstance(x, dict) else str(x))
    df.to_parquet(path, index=False)
    print(f"[SAVE] Wrote {len(df):,} rows → {path}")

def load_unified(path=OUTPUT_PATH):
    df = pd.read_parquet(path)
    df["metadata"] = df["metadata"].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
    return df

if __name__ == "__main__":
    df = load_all(max_rows_per_source=200_000)
    if not df.empty:
        save_unified(df)
