#!/usr/bin/env python
"""
run_pipeline.py — Person A's master build script.

Run this to:
  1. Load all three datasets → unified.parquet
  2. Preprocess + compute user stats
  3. Build sample personas
  4. Test the review simulator

Usage:
    python run_pipeline.py              # full pipeline
    python run_pipeline.py --sample     # small sample (dev mode)
    python run_pipeline.py --persona USER_ID  # build one persona
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent


def run_data_pipeline(sample: bool = False):
    from src.ingestion.loaders import load_all, save_unified
    from src.ingestion.preprocess import preprocess_reviews, compute_user_stats

    max_rows = 5_000 if sample else 200_000
    print(f"\n{'='*50}")
    print(f"STEP 1 — Loading datasets (max {max_rows:,} per source)")
    print('='*50)
    df_raw = load_all(max_rows_per_source=max_rows)

    if df_raw.empty:
        print("\n⚠️  No data found. Place your dataset files in data/raw/:")
        print("   - yelp_academic_dataset_review.json")
        print("   - amazon_reviews.jsonl  (or any Amazon category file)")
        print("   - goodreads_reviews.jsonl")
        return None, None

    print(f"\n{'='*50}")
    print("STEP 2 — Preprocessing")
    print('='*50)
    df_clean = preprocess_reviews(df_raw)
    save_unified(df_clean, ROOT / "data" / "processed" / "unified.parquet")

    user_stats = compute_user_stats(df_clean)
    user_stats.to_parquet(ROOT / "data" / "processed" / "user_stats.parquet", index=False)

    print(f"\n✅ Pipeline complete.")
    print(f"   Reviews: {len(df_clean):,}")
    print(f"   Unique users: {len(user_stats):,}")

    return df_clean, user_stats


def build_sample_personas(n: int = 5):
    from src.persona.builder import PersonaBuilder

    print(f"\n{'='*50}")
    print(f"STEP 3 — Building {n} sample personas")
    print('='*50)

    builder = PersonaBuilder()
    stats = builder._get_user_stats()

    # Pick warm users (>= 5 reviews)
    warm_users = stats["user_id"].sample(min(n, len(stats))).tolist()

    personas = []
    for uid in warm_users:
        p = builder.build(uid)
        print(f"\n  [{uid}]")
        print(f"    avg_rating={p.avg_rating:.1f}, style={p.rating_style}")
        print(f"    vocab={p.vocab_style}, nigerian={p.nigerian_context}")
        print(f"    categories={p.top_categories}")
        personas.append(p)

    # Save to JSONL for Person B
    out = ROOT / "data" / "processed" / "sample_personas.jsonl"
    builder.export_jsonl(personas, out)
    return personas


def test_simulator(persona=None):
    from src.agents.review_simulator import ReviewSimulatorAgent
    from src.schemas import SimulateReviewRequest, UserPersona

    print(f"\n{'='*50}")
    print("STEP 4 — Test Review Simulator")
    print('='*50)

    if persona is None:
        # Use a mock persona for testing
        persona = UserPersona(
            user_id="test_user_001",
            avg_rating=4.1,
            rating_style="generous",
            vocab_style="pidgin-aware",
            top_categories=["food", "restaurants", "local"],
            source_domains=["yelp"],
            nigerian_context=True,
            cold_start=False,
        )

    req = SimulateReviewRequest(
        persona=persona,
        item_id="test_item_001",
        item_name="Mama Cass Restaurant",
        item_description="A popular Lagos restaurant known for pepper soup, Nigerian classics, and weekend owambe vibes.",
        item_category="food",
        item_metadata={"location": "Victoria Island, Lagos", "price_range": "₦₦₦"},
    )

    agent = ReviewSimulatorAgent()
    print(f"\nSimulating review for: {req.item_name}")
    print(f"User: {persona.user_id} | style: {persona.vocab_style} | nigerian: {persona.nigerian_context}")

    result = agent.simulate(req)
    print(f"\n  ⭐ Predicted rating: {result.predicted_rating}")
    print(f"  📝 Review:\n{result.review_text}")
    print(f"  🎯 Confidence: {result.confidence:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Mini-Aaru pipeline runner")
    parser.add_argument("--sample", action="store_true", help="Use small sample (dev mode)")
    parser.add_argument("--persona", type=str, help="Build persona for specific user_id")
    parser.add_argument("--skip-data", action="store_true", help="Skip data loading (use existing parquet)")
    parser.add_argument("--test-only", action="store_true", help="Just run simulator test")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("⚠️  ANTHROPIC_API_KEY not set. Copy .env.example to .env and fill it in.")
        print("   export ANTHROPIC_API_KEY=sk-ant-...")
        return

    if args.test_only:
        test_simulator()
        return

    if args.persona:
        from src.persona.builder import PersonaBuilder
        b = PersonaBuilder()
        p = b.build(args.persona)
        print(json.dumps(p.model_dump(), indent=2))
        return

    personas = None

    if not args.skip_data:
        df, stats = run_data_pipeline(sample=args.sample)
        if df is not None:
            personas = build_sample_personas(n=3)

    if personas:
        test_simulator(persona=personas[0])
    else:
        test_simulator()

    print(f"\n{'='*50}")
    print("🎉 Done! Next steps:")
    print("  1. cp .env.example .env  && fill in your API key")
    print("  2. Place datasets in data/raw/")
    print("  3. python run_pipeline.py --sample   # test with small data")
    print("  4. uvicorn api.main:app --reload      # run the API")
    print("  5. docker compose up                  # containerise")
    print('='*50)


if __name__ == "__main__":
    main()
