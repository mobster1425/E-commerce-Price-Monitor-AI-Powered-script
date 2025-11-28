"""
Main orchestration module for the Intelligent Price Monitor.
New Flow: JSON Target Products -> eBay Search -> Matcher -> Verifier -> Report
"""

import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd
from colorama import init, Fore, Back, Style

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

# Initialize colorama for cross-platform color support
init(autoreset=True)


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


# ============================================================================
# COLORFUL PRINT FUNCTIONS
# ============================================================================

def print_banner() -> None:
    """Print the application banner."""
    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * 80)
    print(Fore.CYAN + Style.BRIGHT + "   " + Back.BLUE + Fore.WHITE + " INTELLIGENT E-COMMERCE PRICE MONITOR " + Style.RESET_ALL)
    print(Fore.CYAN + Style.BRIGHT + "   Powered by Google Gemini AI + eBay Search")
    print(Fore.CYAN + Style.BRIGHT + "=" * 80)


def print_phase_header(phase_num: int, title: str) -> None:
    """Print a colorful phase header."""
    print()
    print(Fore.YELLOW + Style.BRIGHT + "=" * 80)
    print(Fore.YELLOW + Style.BRIGHT + f"  PHASE {phase_num}: {title}")
    print(Fore.YELLOW + Style.BRIGHT + "=" * 80)


def print_product_header(index: int, total: int, title: str) -> None:
    """Print a colorful product header."""
    print()
    print(Fore.MAGENTA + Style.BRIGHT + "-" * 80)
    print(Fore.MAGENTA + Style.BRIGHT + f"  TARGET {index}/{total}")
    print(Fore.WHITE + Style.BRIGHT + f"  {title}")
    print(Fore.MAGENTA + Style.BRIGHT + "-" * 80)


def print_success(message: str) -> None:
    """Print a success message in green."""
    print(Fore.GREEN + Style.BRIGHT + f"  {message}")


def print_info(message: str) -> None:
    """Print an info message in cyan."""
    print(Fore.CYAN + f"  {message}")


def print_warning(message: str) -> None:
    """Print a warning message in yellow."""
    print(Fore.YELLOW + f"  {message}")


def print_error(message: str) -> None:
    """Print an error message in red."""
    print(Fore.RED + Style.BRIGHT + f"  {message}")


def print_alert(message: str) -> None:
    """Print a prominent alert."""
    print()
    print(Fore.RED + Style.BRIGHT + Back.WHITE + f"  >>> {message} <<<  " + Style.RESET_ALL)
    print()


def print_undercut_alert(price_diff: float, confirmed: bool) -> None:
    """Print a prominent undercut alert."""
    print()
    if confirmed:
        print(Fore.WHITE + Back.RED + Style.BRIGHT + f"  !!! CONFIRMED UNDERCUT: eBay is ${price_diff:.2f} CHEAPER !!!  " + Style.RESET_ALL)
    else:
        print(Fore.BLACK + Back.YELLOW + Style.BRIGHT + f"  >>> POTENTIAL UNDERCUT: eBay is ${price_diff:.2f} cheaper <<<  " + Style.RESET_ALL)
    print()


def print_section(title: str) -> None:
    """Print a section title."""
    print()
    print(Fore.BLUE + Style.BRIGHT + f"  [{title}]")


def print_match_result(index: int, title: str, score: float) -> None:
    """Print a match result with color based on score."""
    if score >= 0.95:
        color = Fore.GREEN + Style.BRIGHT
        indicator = "EXCELLENT"
    elif score >= 0.90:
        color = Fore.GREEN
        indicator = "GOOD"
    elif score >= 0.85:
        color = Fore.YELLOW
        indicator = "FAIR"
    else:
        color = Fore.RED
        indicator = "LOW"

    print(color + f"      [{index}] {score:.1%} ({indicator}) - {title}")


# ============================================================================
# CORE PIPELINE FUNCTIONS
# ============================================================================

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
    print_info("Generating embedding for target product...")
    target_embedding = get_embedding(target.title)
    if target_embedding is None:
        print_error("Failed to generate target embedding")
        return None

    best_match = None
    best_score = 0.0

    print_info(f"Comparing against {len(competitors)} eBay listings...")
    print()

    for i, competitor in enumerate(competitors):
        # Rate limiting
        if i > 0:
            time.sleep(API_DELAY)

        comp_embedding = get_embedding(competitor.title)
        if comp_embedding is None:
            print_warning(f"      [{i+1}] Failed to embed: {competitor.title}")
            continue

        similarity = calculate_similarity(target_embedding, comp_embedding)
        print_match_result(i+1, competitor.title, similarity)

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
    print_phase_header(1, "eBay COMPETITOR SEARCH")

    print_info(f"Searching eBay for {len(target_products)} target products")
    print_info(f"Fetching top {max_ebay_results} results per product")
    print()

    ebay_results = search_ebay_for_products(target_products, max_ebay_results)

    # Phase 2 & 3: Semantic Matching + Visual Verification per product
    print_phase_header(2, "SEMANTIC MATCHING (Gemini Embeddings)")
    print_info("Using Google Gemini AI to find semantically similar products")
    print_info(f"Similarity threshold: {SIMILARITY_THRESHOLD:.0%}")

    for i, target in enumerate(target_products):
        print_product_header(i+1, len(target_products), target.title)

        print(Fore.WHITE + f"  Your Store Price: " + Fore.GREEN + Style.BRIGHT + f"${target.price:.2f}")
        print(Fore.WHITE + f"  Stock Status: {target.stock_status}")
        print(Fore.WHITE + f"  Image URL: {target.image_url}")

        # Get eBay results for this target
        competitors = ebay_results.get(target.title, [])
        if not competitors:
            print_warning("No eBay results found for this product. Skipping...")
            continue

        # Find best semantic match
        print_section("SEMANTIC MATCHING")
        match_result = find_best_match(target, competitors, SIMILARITY_THRESHOLD)

        if not match_result:
            print_warning(f"No match found above {SIMILARITY_THRESHOLD:.0%} threshold. Skipping...")
            continue

        best_competitor, similarity_score = match_result

        print()
        print(Fore.GREEN + Style.BRIGHT + "  " + "=" * 60)
        print(Fore.GREEN + Style.BRIGHT + f"  BEST MATCH FOUND!")
        print(Fore.GREEN + Style.BRIGHT + "  " + "=" * 60)
        print(Fore.WHITE + f"  Product: {best_competitor.title}")
        print(Fore.WHITE + f"  eBay Price: " + Fore.YELLOW + Style.BRIGHT + f"${best_competitor.price:.2f}")
        print(Fore.WHITE + f"  Similarity Score: " + Fore.CYAN + Style.BRIGHT + f"{similarity_score:.1%}")
        print(Fore.WHITE + f"  Condition: {best_competitor.stock_status}")
        print(Fore.WHITE + f"  eBay URL: {best_competitor.source_url}")

        # Visual verification
        print_section("VISUAL VERIFICATION (Gemini Vision AI)")
        visual_match = False
        visual_explanation = "Skipped"

        if skip_visual_verification:
            print_warning("Visual verification skipped (disabled)")
            visual_match = True
            visual_explanation = "Visual verification skipped"
        elif not target.image_url or not best_competitor.image_url:
            print_warning("Visual verification skipped (missing image URLs)")
            visual_match = True
            visual_explanation = "No images available"
        else:
            print_info("Comparing product images using AI vision analysis...")
            print(Fore.WHITE + f"  Target Image:     {target.image_url}")
            print(Fore.WHITE + f"  Competitor Image: {best_competitor.image_url}")
            print()

            visual_match, visual_explanation = verify_images(
                target.image_url,
                best_competitor.image_url
            )

            if visual_match:
                print(Fore.GREEN + Style.BRIGHT + f"  Visual Result: MATCH CONFIRMED")
                print(Fore.GREEN + f"  AI Analysis: {visual_explanation}")
            else:
                print(Fore.RED + Style.BRIGHT + f"  Visual Result: NO MATCH")
                print(Fore.RED + f"  AI Analysis: {visual_explanation}")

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
            print_undercut_alert(price_diff, visual_match)

    return results


def generate_report(
    intelligence: list[PriceIntelligence],
    output_file: str = OUTPUT_FILE
) -> None:
    """Generate CSV report from intelligence data."""
    if not intelligence:
        print_warning("No data to generate report.")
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
    print_success(f"Report saved to: {output_file}")


def print_summary(intelligence: list[PriceIntelligence]) -> None:
    """Print summary of findings with alerts."""
    print_phase_header(4, "PRICE INTELLIGENCE SUMMARY")

    if not intelligence:
        print_warning("No matches to report.")
        return

    undercuts = [i for i in intelligence if i.is_undercut]
    visual_confirmed = [i for i in intelligence if i.visual_match]
    confirmed_undercuts = [i for i in intelligence if i.is_undercut and i.visual_match]

    print()
    print(Fore.WHITE + Style.BRIGHT + "  " + "-" * 40)
    print(Fore.WHITE + Style.BRIGHT + "  ANALYSIS STATISTICS")
    print(Fore.WHITE + Style.BRIGHT + "  " + "-" * 40)
    print(Fore.CYAN + f"  Total Products Analyzed:    {len(intelligence)}")
    print(Fore.CYAN + f"  Semantic Matches Found:     {len(intelligence)}")
    print(Fore.GREEN + f"  Visually Confirmed:         {len(visual_confirmed)}")
    print(Fore.YELLOW + f"  Price Undercuts Detected:   {len(undercuts)}")
    print(Fore.RED + Style.BRIGHT + f"  Confirmed Undercuts:        {len(confirmed_undercuts)}")
    print()

    if undercuts:
        print(Fore.RED + Style.BRIGHT + "=" * 80)
        print(Fore.RED + Style.BRIGHT + "  UNDERCUT ALERTS - ACTION REQUIRED")
        print(Fore.RED + Style.BRIGHT + "=" * 80)

        for idx, intel in enumerate(undercuts, 1):
            print()
            print(Fore.WHITE + Style.BRIGHT + f"  [{idx}] " + Fore.YELLOW + Style.BRIGHT + intel.target_title)
            print(Fore.WHITE + "  " + "-" * 70)
            print(Fore.WHITE + f"  Your Store Price:   " + Fore.GREEN + Style.BRIGHT + f"${intel.target_price:.2f}")
            print(Fore.WHITE + f"  eBay Price:         " + Fore.RED + Style.BRIGHT + f"${intel.competitor_price:.2f}")
            print(Fore.WHITE + f"  Price Difference:   " + Fore.RED + Style.BRIGHT + f"${intel.price_difference:.2f}")
            print(Fore.WHITE + f"  Similarity Score:   " + Fore.CYAN + f"{intel.similarity_score:.1%}")

            if intel.visual_match:
                print(Fore.WHITE + f"  Visual Verification:" + Fore.GREEN + Style.BRIGHT + " CONFIRMED (Same Product)")
            else:
                print(Fore.WHITE + f"  Visual Verification:" + Fore.YELLOW + " NOT CONFIRMED (May be different variant)")

            print(Fore.WHITE + f"  eBay Listing:       " + Fore.BLUE + intel.competitor_url)
            print(Fore.WHITE + f"  eBay Condition:     {intel.competitor_stock}")

            if intel.visual_match:
                print()
                print(Fore.WHITE + Back.RED + Style.BRIGHT + f"  >>> CONFIRMED: eBay is ${intel.price_difference:.2f} CHEAPER! <<<  " + Style.RESET_ALL)
    else:
        print()
        print(Fore.GREEN + Style.BRIGHT + "  No price undercuts detected. Your prices are competitive!")


def main() -> None:
    """Main entry point."""
    print_banner()

    print()
    print(Fore.WHITE + f"  Started: " + Fore.CYAN + Style.BRIGHT + datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print(Fore.WHITE + f"  Similarity Threshold: " + Fore.CYAN + f"{SIMILARITY_THRESHOLD:.0%}")
    print(Fore.WHITE + f"  API Rate Limit Delay: " + Fore.CYAN + f"{API_DELAY} seconds")

    # Check API key
    if not GOOGLE_API_KEY:
        print_error("GOOGLE_API_KEY not set in .env file")
        print_error("Please create a .env file with your Google Gemini API key")
        return

    print_success("Google Gemini API key loaded")

    # Load target products from JSON
    json_path = os.path.join(DATA_DIR, "target_products.json")

    if os.path.exists(json_path):
        print()
        print_info(f"Loading targets from: {json_path}")
        target_products = load_target_products_from_json(json_path)
    else:
        print_warning(f"JSON not found at {json_path}")
        print_warning("Using sample data for demonstration...")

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
        print_error("No target products loaded.")
        return

    print()
    print(Fore.GREEN + Style.BRIGHT + f"  Loaded {len(target_products)} target products:")
    print()
    for idx, p in enumerate(target_products, 1):
        print(Fore.WHITE + f"    [{idx}] " + Fore.CYAN + p.title)
        print(Fore.WHITE + f"        Price: " + Fore.GREEN + f"${p.price:.2f}" + Fore.WHITE + f" | Stock: {p.stock_status}")

    # Run pipeline
    intelligence = run_pipeline(
        target_products,
        max_ebay_results=5,
        skip_visual_verification=False  # Set True if images aren't available
    )

    # Generate report
    print_phase_header(3, "REPORT GENERATION")
    generate_report(intelligence)

    # Print summary
    print_summary(intelligence)

    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * 80)
    print(Fore.WHITE + f"  Completed: " + Fore.GREEN + Style.BRIGHT + datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print(Fore.CYAN + Style.BRIGHT + "=" * 80)
    print()


if __name__ == "__main__":
    main()
