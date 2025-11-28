"""
Semantic Matcher using Gemini Embeddings.
Matches product titles using cosine similarity on text embeddings.
"""

import time
from dataclasses import dataclass
from typing import Optional

import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from config import GOOGLE_API_KEY, EMBEDDING_MODEL, SIMILARITY_THRESHOLD, API_DELAY
from scraper import Product


# Configure Gemini API
genai.configure(api_key=GOOGLE_API_KEY)


@dataclass
class ProductMatch:
    """Represents a match between target and competitor products."""
    target_product: Product
    competitor_product: Product
    similarity_score: float


def get_embedding(text: str) -> Optional[list[float]]:
    """
    Generate embedding vector for text using Gemini.

    Args:
        text: The text to embed

    Returns:
        List of floats representing the embedding vector, or None if failed
    """
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="semantic_similarity"
        )
        return result["embedding"]
    except Exception as e:
        print(f"Error generating embedding for '{text[:50]}...': {e}")
        return None


def get_embeddings_batch(texts: list[str]) -> list[Optional[list[float]]]:
    """
    Generate embeddings for multiple texts with rate limiting.

    Args:
        texts: List of texts to embed

    Returns:
        List of embedding vectors (or None for failed ones)
    """
    embeddings = []
    for i, text in enumerate(texts):
        embedding = get_embedding(text)
        embeddings.append(embedding)

        # Rate limiting to avoid 429 errors
        if i < len(texts) - 1:
            time.sleep(API_DELAY)

    return embeddings


def calculate_similarity(embedding_a: list[float], embedding_b: list[float]) -> float:
    """
    Calculate cosine similarity between two embeddings.

    Args:
        embedding_a: First embedding vector
        embedding_b: Second embedding vector

    Returns:
        Similarity score between 0 and 1
    """
    vec_a = np.array(embedding_a).reshape(1, -1)
    vec_b = np.array(embedding_b).reshape(1, -1)
    return float(cosine_similarity(vec_a, vec_b)[0][0])


def find_matches(
    target_products: list[Product],
    competitor_products: list[Product],
    threshold: float = SIMILARITY_THRESHOLD
) -> list[ProductMatch]:
    """
    Find matching products between target and competitor lists.

    Args:
        target_products: List of products from target store
        competitor_products: List of products from competitor
        threshold: Minimum similarity score to consider a match

    Returns:
        List of ProductMatch objects above threshold
    """
    matches = []

    # Generate embeddings for all target product titles
    print("Generating embeddings for target products...")
    target_titles = [p.title for p in target_products]
    target_embeddings = get_embeddings_batch(target_titles)

    # Generate embeddings for all competitor product titles
    print("Generating embeddings for competitor products...")
    competitor_titles = [p.title for p in competitor_products]
    competitor_embeddings = get_embeddings_batch(competitor_titles)

    # Compare each target with each competitor
    print("Calculating similarity scores...")
    for i, target in enumerate(target_products):
        target_emb = target_embeddings[i]
        if target_emb is None:
            continue

        best_match: Optional[ProductMatch] = None
        best_score = 0.0

        for j, competitor in enumerate(competitor_products):
            comp_emb = competitor_embeddings[j]
            if comp_emb is None:
                continue

            similarity = calculate_similarity(target_emb, comp_emb)

            if similarity >= threshold and similarity > best_score:
                best_score = similarity
                best_match = ProductMatch(
                    target_product=target,
                    competitor_product=competitor,
                    similarity_score=similarity
                )

        if best_match:
            matches.append(best_match)
            print(f"  Match found: '{target.title[:40]}...' <-> "
                  f"'{best_match.competitor_product.title[:40]}...' "
                  f"(score: {best_match.similarity_score:.3f})")

    return matches


def match_products_matrix(
    target_products: list[Product],
    competitor_products: list[Product]
) -> list[tuple[Product, Product, float]]:
    """
    Generate full similarity matrix between all products.
    Returns all pairs sorted by similarity (useful for analysis).

    Args:
        target_products: List of products from target store
        competitor_products: List of products from competitor

    Returns:
        List of tuples (target, competitor, score) sorted by score descending
    """
    all_matches = []

    # Generate all embeddings
    print("Generating embeddings for all products...")
    target_embeddings = get_embeddings_batch([p.title for p in target_products])
    competitor_embeddings = get_embeddings_batch([p.title for p in competitor_products])

    # Calculate all pairs
    for i, target in enumerate(target_products):
        target_emb = target_embeddings[i]
        if target_emb is None:
            continue

        for j, competitor in enumerate(competitor_products):
            comp_emb = competitor_embeddings[j]
            if comp_emb is None:
                continue

            similarity = calculate_similarity(target_emb, comp_emb)
            all_matches.append((target, competitor, similarity))

    # Sort by similarity descending
    all_matches.sort(key=lambda x: x[2], reverse=True)
    return all_matches


if __name__ == "__main__":
    from scraper import scrape_from_local_files

    print("=" * 60)
    print("Phase 2: Semantic Matcher Test")
    print("=" * 60)

    # Check if API key is configured
    if not GOOGLE_API_KEY:
        print("ERROR: GOOGLE_API_KEY not set in .env file")
        print("Please add your Gemini API key to .env:")
        print("  GOOGLE_API_KEY=your_api_key_here")
        exit(1)

    # Scrape test products
    print("\nScraping local HTML files...")
    target_files = ["target_product_1.html", "target_product_2.html"]
    competitor_files = ["competitor_product_1.html", "competitor_product_2.html"]

    target_products = scrape_from_local_files(target_files)
    competitor_products = scrape_from_local_files(competitor_files)

    print(f"\nTarget products: {len(target_products)}")
    for p in target_products:
        print(f"  - {p.title} (${p.price:.2f})")

    print(f"\nCompetitor products: {len(competitor_products)}")
    for p in competitor_products:
        print(f"  - {p.title} (${p.price:.2f})")

    # Find matches
    print("\n" + "=" * 60)
    print("Finding semantic matches (threshold: {:.0%})...".format(SIMILARITY_THRESHOLD))
    print("=" * 60)

    matches = find_matches(target_products, competitor_products)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    if matches:
        for match in matches:
            print(f"\nMATCH (similarity: {match.similarity_score:.1%})")
            print(f"  Target:     {match.target_product.title}")
            print(f"              ${match.target_product.price:.2f}")
            print(f"  Competitor: {match.competitor_product.title}")
            print(f"              ${match.competitor_product.price:.2f}")

            price_diff = match.target_product.price - match.competitor_product.price
            if price_diff > 0:
                print(f"  >>> UNDERCUT by ${price_diff:.2f}!")
    else:
        print("No matches found above threshold.")
