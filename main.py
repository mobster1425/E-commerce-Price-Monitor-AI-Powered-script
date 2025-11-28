"""
Main orchestration module for the Intelligent Price Monitor.
New Flow: JSON Target Products → eBay Search → Matcher → Verifier → Report
"""

import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

from config import (
    GOOGLE_API_KEY,
    SIMILARITY_THRESHOLD,
    API_DELAY,
    OUTPUT_FILE,
    DATA_DIR
)
from scraper import (
    Product,
    load_target_products_from_json,
    load_target_products_from_dict,
    search_ebay_for_products,
    EbayScraper
)
from matcher import get_embedding, calculate_similarity
from visual_verifier import verify_images


@dataclass
class PriceIntelligence:
    """Complete intelligence report for a product match."""
    target_title: str
    target_price: float
    target_image_url: str
    target_stock: str
    competitor_title: str
    competitor_price: float
    competitor_image_url: str
    competitor_stock: str
    competitor_url: str
    similarity_score: float
    visual_match: bool
    visual_explanation: str
    price_difference: float
    is_undercut: bool


def print_header(text: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f" {text}")
    print("=" * 70)


def print_subheader(text: str) -> None:
    """Print a formatted subheader."""
    print("\n" + "-" * 50)
    print(f" {text}")
    print("-" * 50)


def print_alert(message: str) -> None:
    """Print an alert message."""
    print(f"\n  >>> {message}")


def find_best_match(
    target: Product,
    competitors: list[Product],
    threshold: float = SIMILARITY_THRESHOLD
) -> Optional[tuple[Product, float]]:
    """
    Find the best matching competitor for a target product.

    Args:
        target: Target product
        competitors: List of competitor products from eBay
        threshold: Minimum similarity threshold

    Returns:
        Tuple of (best_competitor, similarity_score) or None
    """
    print(f"\n    Generating embedding for target...")
    target_embedding = get_embedding(target.title)
    if target_embedding is None:
        print("    Failed to generate target embedding")
        return None

    best_match = None
    best_score = 0.0

    print(f"    Comparing with {len(competitors)} eBay results...")
    for i, competitor in enumerate(competitors):
        # Rate limiting
        if i > 0:
            time.sleep(API_DELAY)

        comp_embedding = get_embedding(competitor.title)
        if comp_embedding is None:
            continue

        similarity = calculate_similarity(target_embedding, comp_embedding)
        print(f"      [{i+1}] {competitor.title[:40]}... = {similarity:.1%}")

        if similarity >= threshold and similarity > best_score:
            best_score = similarity
            best_match = competitor

    if best_match:
        return (best_match, best_score)
    return None


def run_pipeline(
    target_products: list[Product],
    max_ebay_results: int = 5,
    skip_visual_verification: bool = False
) -> list[PriceIntelligence]:
    """
    Run the complete price monitoring pipeline.

    New Flow:
    1. For each target product, search eBay (top N results)
    2. Embed target + eBay results, find best semantic match
    3. Visual verification on best match
    4. Generate intelligence report

    Args:
        target_products: List of target products (from JSON)
        max_ebay_results: Max eBay results per target
        skip_visual_verification: Skip visual verification

    Returns:
        List of PriceIntelligence reports
    """
    results: list[PriceIntelligence] = []

    # Phase 1: Search eBay for each target product
    print_header("PHASE 1: eBay Search")

    print(f"\nSearching eBay for {len(target_products)} target products...")
    print(f"Getting top {max_ebay_results} results per product...")

    ebay_results = search_ebay_for_products(target_products, max_ebay_results)

    # Phase 2 & 3: Semantic Matching + Visual Verification per product
    print_header("PHASE 2 & 3: Semantic Matching + Visual Verification")

    for i, target in enumerate(target_products):
        print_subheader(f"Target {i+1}/{len(target_products)}: {target.title[:50]}...")
        print(f"  Target Price: ${target.price:.2f}")

        # Get eBay results for this target
        competitors = ebay_results.get(target.title, [])
        if not competitors:
            print("  No eBay results found. Skipping...")
            continue

        # Find best semantic match
        print("\n  [Semantic Matching]")
        match_result = find_best_match(target, competitors, SIMILARITY_THRESHOLD)

        if not match_result:
            print("  No match above threshold. Skipping...")
            continue

        best_competitor, similarity_score = match_result
        print(f"\n  BEST MATCH: {best_competitor.title[:50]}...")
        print(f"  Similarity: {similarity_score:.1%}")
        print(f"  eBay Price: ${best_competitor.price:.2f}")

        # Visual verification
        print("\n  [Visual Verification]")
        visual_match = False
        visual_explanation = "Skipped"

        if skip_visual_verification:
            print("  Skipped (placeholder images)")
            visual_match = True
            visual_explanation = "Visual verification skipped"
        elif not target.image_url or not best_competitor.image_url:
            print("  Skipped (missing image URLs)")
            visual_match = True
            visual_explanation = "No images available"
        else:
            print(f"  Comparing images...")
            print(f"    Target:     {target.image_url[:50]}...")
            print(f"    Competitor: {best_competitor.image_url[:50]}...")

            visual_match, visual_explanation = verify_images(
                target.image_url,
                best_competitor.image_url
            )
            status = "MATCH" if visual_match else "NO MATCH"
            print(f"  Result: {status}")
            print(f"  Explanation: {visual_explanation[:100]}...")

        # Calculate price difference
        price_diff = target.price - best_competitor.price
        is_undercut = price_diff > 0

        # Create intelligence report
        intel = PriceIntelligence(
            target_title=target.title,
            target_price=target.price,
            target_image_url=target.image_url,
            target_stock=target.stock_status,
            competitor_title=best_competitor.title,
            competitor_price=best_competitor.price,
            competitor_image_url=best_competitor.image_url,
            competitor_stock=best_competitor.stock_status,
            competitor_url=best_competitor.source_url,
            similarity_score=similarity_score,
            visual_match=visual_match,
            visual_explanation=visual_explanation,
            price_difference=price_diff,
            is_undercut=is_undercut
        )
        results.append(intel)

        # Alert for undercuts
        if is_undercut:
            print_alert(f"UNDERCUT: eBay is ${price_diff:.2f} cheaper!")

    return results


def generate_report(
    intelligence: list[PriceIntelligence],
    output_file: str = OUTPUT_FILE
) -> None:
    """Generate CSV report from intelligence data."""
    if not intelligence:
        print("\nNo data to generate report.")
        return

    data = []
    for intel in intelligence:
        data.append({
            "Target Product": intel.target_title,
            "Target Price": f"${intel.target_price:.2f}",
            "Target Stock": intel.target_stock,
            "eBay Product": intel.competitor_title,
            "eBay Price": f"${intel.competitor_price:.2f}",
            "eBay Condition": intel.competitor_stock,
            "eBay URL": intel.competitor_url,
            "Similarity": f"{intel.similarity_score:.1%}",
            "Visual Match": "Yes" if intel.visual_match else "No",
            "Price Diff": f"${intel.price_difference:.2f}",
            "Undercut": "YES" if intel.is_undercut else "No"
        })

    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"\nReport saved to: {output_file}")


def print_summary(intelligence: list[PriceIntelligence]) -> None:
    """Print summary of findings with alerts."""
    print_header("PHASE 4: Price Intelligence Summary")

    if not intelligence:
        print("\nNo matches to report.")
        return

    undercuts = [i for i in intelligence if i.is_undercut]
    visual_confirmed = [i for i in intelligence if i.visual_match]

    print(f"\n  Total Products Analyzed: {len(intelligence)}")
    print(f"  Matches Found:           {len(intelligence)}")
    print(f"  Visually Confirmed:      {len(visual_confirmed)}")
    print(f"  Price Undercuts:         {len(undercuts)}")

    if undercuts:
        print_header("UNDERCUT ALERTS")

        for intel in undercuts:
            print(f"\n  Product: {intel.target_title[:60]}...")
            print(f"  Your Price:  ${intel.target_price:.2f}")
            print(f"  eBay Price:  ${intel.competitor_price:.2f}")
            print(f"  Difference:  ${intel.price_difference:.2f}")
            print(f"  Similarity:  {intel.similarity_score:.1%}")
            print(f"  Visual:      {'Confirmed' if intel.visual_match else 'Not Confirmed'}")
            print(f"  eBay Link:   {intel.competitor_url[:70]}...")

            if intel.visual_match:
                print_alert(f"CONFIRMED UNDERCUT: eBay is ${intel.price_difference:.2f} cheaper!")


def main() -> None:
    """Main entry point."""
    print("\n")
    print("=" * 70)
    print("   INTELLIGENT E-COMMERCE PRICE MONITOR")
    print("   Powered by Google Gemini + eBay Search")
    print("=" * 70)
    print(f"\n  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Check API key
    if not GOOGLE_API_KEY:
        print("\n  ERROR: GOOGLE_API_KEY not set in .env file")
        return

    # Load target products from JSON
    json_path = os.path.join(DATA_DIR, "target_products.json")

    if os.path.exists(json_path):
        print(f"\n  Loading targets from: {json_path}")
        target_products = load_target_products_from_json(json_path)
    else:
        print(f"\n  JSON not found at {json_path}")
        print("  Using sample data for demo...")

        # Sample data for testing
        sample_data = [
            {
                "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
                "price": 349.99,
                "image_url": "https://m.media-amazon.com/images/I/61vJtKbAssL._AC_SL1500_.jpg",
                "stock_status": "In Stock",
                "source_url": "https://mystore.com/sony-xm5"
            },
            {
                "title": "Apple AirPods Pro 2nd Generation",
                "price": 249.00,
                "image_url": "https://m.media-amazon.com/images/I/61SUj2aKoEL._AC_SL1500_.jpg",
                "stock_status": "In Stock",
                "source_url": "https://mystore.com/airpods-pro-2"
            }
        ]
        target_products = load_target_products_from_dict(sample_data)

    if not target_products:
        print("\n  ERROR: No target products loaded.")
        return

    print(f"\n  Loaded {len(target_products)} target products:")
    for p in target_products:
        print(f"    - {p.title[:50]}... @ ${p.price:.2f}")

    # Run pipeline
    intelligence = run_pipeline(
        target_products,
        max_ebay_results=5,
        skip_visual_verification=False  # Set True if images aren't available
    )

    # Generate report
    generate_report(intelligence)

    # Print summary
    print_summary(intelligence)

    print("\n" + "=" * 70)
    print(f"   Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
