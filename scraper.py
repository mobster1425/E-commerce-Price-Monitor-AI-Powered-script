"""
Data Collection Scraper using Playwright.
- Loads target products from JSON
- Searches eBay for competitor products
"""

import json
import re
import os
import urllib.parse
from dataclasses import dataclass, asdict
from typing import Optional

from playwright.sync_api import sync_playwright, Page, Browser

from config import SCRAPER_TIMEOUT, HEADLESS_MODE, DATA_DIR


@dataclass
class Product:
    """Represents a product."""
    title: str
    price: float
    image_url: str
    stock_status: str
    source_url: str


# ============================================================================
# TARGET PRODUCTS (JSON INPUT)
# ============================================================================

def load_target_products_from_json(json_path: str) -> list[Product]:
    """
    Load target products from a JSON file.

    Expected JSON format:
    [
        {
            "title": "Sony WH-1000XM5 Wireless Headphones",
            "price": 349.99,
            "image_url": "https://example.com/image.jpg",
            "stock_status": "In Stock",
            "source_url": "https://mystore.com/product/123"
        },
        ...
    ]

    Args:
        json_path: Path to JSON file

    Returns:
        List of Product objects
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        products = []
        for item in data:
            product = Product(
                title=item.get("title", "Unknown"),
                price=float(item.get("price", 0)),
                image_url=item.get("image_url", ""),
                stock_status=item.get("stock_status", "Unknown"),
                source_url=item.get("source_url", "")
            )
            products.append(product)

        return products
    except Exception as e:
        print(f"Error loading JSON from {json_path}: {e}")
        return []


def load_target_products_from_dict(data: list[dict]) -> list[Product]:
    """
    Load target products from a list of dictionaries.

    Args:
        data: List of product dictionaries

    Returns:
        List of Product objects
    """
    products = []
    for item in data:
        product = Product(
            title=item.get("title", "Unknown"),
            price=float(item.get("price", 0)),
            image_url=item.get("image_url", ""),
            stock_status=item.get("stock_status", "Unknown"),
            source_url=item.get("source_url", "")
        )
        products.append(product)
    return products


# ============================================================================
# EBAY SEARCH (COMPETITOR PRODUCTS)
# ============================================================================

class EbayScraper:
    """Scraper for searching and extracting products from eBay."""

    EBAY_SEARCH_URL = "https://www.ebay.com/sch/i.html?_nkw={query}&_sacat=0"

    def __init__(self, headless: bool = HEADLESS_MODE) -> None:
        self.headless = headless
        self._browser: Optional[Browser] = None
        self._playwright = None

    def __enter__(self) -> "EbayScraper":
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage"
            ]
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def _extract_price(self, price_text: str) -> float:
        """Extract numeric price from text."""
        if not price_text:
            return 0.0
        # Remove currency symbols and extract first number
        cleaned = re.sub(r"[^\d.]", "", price_text.split()[0] if price_text else "0")
        try:
            return float(cleaned)
        except ValueError:
            return 0.0

    def search_ebay(
        self,
        query: str,
        max_results: int = 5
    ) -> list[Product]:
        """
        Search eBay for products matching the query.

        Args:
            query: Search query (product title)
            max_results: Maximum number of results to return

        Returns:
            List of Product objects from eBay
        """
        if not self._browser:
            raise RuntimeError("Scraper not initialized. Use 'with' context manager.")

        products = []
        page = self._browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )

        try:
            # Build search URL
            encoded_query = urllib.parse.quote(query)
            search_url = self.EBAY_SEARCH_URL.format(query=encoded_query)

            print(f"    Searching eBay: {query[:50]}...")
            page.goto(search_url, timeout=SCRAPER_TIMEOUT, wait_until="domcontentloaded")

            # Wait for search results container
            page.wait_for_selector(".srp-results, .s-item, [class*='srp']", timeout=15000)

            # Scroll to load lazy content (like project-1)
            page.evaluate("""
                async () => {
                    const scrollStep = 400;
                    for (let i = 0; i < 8; i++) {
                        window.scrollBy(0, scrollStep);
                        await new Promise(r => setTimeout(r, 500));
                    }
                    window.scrollTo(0, 0);
                }
            """)

            # Wait after scrolling
            page.wait_for_timeout(3000)

            # Debug: Check what elements exist on page
            debug_info = page.evaluate("""
                () => {
                    const sItems = document.querySelectorAll('.s-item');
                    const srpResults = document.querySelectorAll('.srp-results');
                    const allItems = document.querySelectorAll('[class*="s-item"]');
                    return {
                        sItemCount: sItems.length,
                        srpResultsCount: srpResults.length,
                        allItemsCount: allItems.length,
                        bodyText: document.body.innerText.substring(0, 300)
                    };
                }
            """)
            print(f"      Debug: .s-item={debug_info['sItemCount']}, .srp-results={debug_info['srpResultsCount']}, all={debug_info['allItemsCount']}")

            # Use JavaScript to extract product data directly
            items_data = page.evaluate("""
                () => {
                    const items = [];
                    // Try multiple selector strategies
                    let productElements = document.querySelectorAll('.s-item');

                    // If no .s-item, try list items
                    if (productElements.length === 0) {
                        productElements = document.querySelectorAll('li[class*="s-item"]');
                    }

                    // If still nothing, try broader selectors
                    if (productElements.length === 0) {
                        productElements = document.querySelectorAll('[data-viewport]');
                    }

                    productElements.forEach((el, index) => {
                        // Skip first item (usually placeholder)
                        if (index === 0) return;

                        const titleEl = el.querySelector('.s-item__title, [class*="title"]');
                        const priceEl = el.querySelector('.s-item__price, [class*="price"]');
                        const imageEl = el.querySelector('.s-item__image-wrapper img, .s-item__image img, img');
                        const linkEl = el.querySelector('.s-item__link, a[href*="itm"]');
                        const conditionEl = el.querySelector('.SECONDARY_INFO, [class*="subtitle"], [class*="condition"]');

                        const title = titleEl ? titleEl.innerText.trim() : '';
                        const price = priceEl ? priceEl.innerText.trim() : '0';
                        const image = imageEl ? (imageEl.src || imageEl.dataset.src || '') : '';
                        const link = linkEl ? linkEl.href : '';
                        const condition = conditionEl ? conditionEl.innerText.trim() : 'Unknown';

                        // Skip placeholder items
                        if (title && title.toLowerCase() !== 'shop on ebay' && title !== '') {
                            items.push({ title, price, image, link, condition });
                        }
                    });

                    return items;
                }
            """)

            print(f"      Found {len(items_data)} items via JS")

            # Convert to Product objects
            for item_data in items_data[:max_results]:
                try:
                    price = self._extract_price(item_data.get("price", "0"))

                    product = Product(
                        title=item_data.get("title", "Unknown"),
                        price=price,
                        image_url=item_data.get("image", ""),
                        stock_status=item_data.get("condition", "Unknown"),
                        source_url=item_data.get("link", "")
                    )
                    products.append(product)
                except Exception as e:
                    continue

            print(f"      Extracted {len(products)} products")

        except Exception as e:
            print(f"    Error searching eBay for '{query[:30]}...': {e}")

        finally:
            page.close()

        return products

    def search_for_target_products(
        self,
        target_products: list[Product],
        max_results_per_product: int = 5
    ) -> dict[str, list[Product]]:
        """
        Search eBay for each target product.

        Args:
            target_products: List of target products to search for
            max_results_per_product: Max eBay results per target product

        Returns:
            Dict mapping target product title to list of eBay products
        """
        results = {}

        for i, target in enumerate(target_products):
            print(f"\n  [{i + 1}/{len(target_products)}] Searching for: {target.title[:50]}...")

            ebay_products = self.search_ebay(
                query=target.title,
                max_results=max_results_per_product
            )

            results[target.title] = ebay_products

        return results


def search_ebay_for_products(
    target_products: list[Product],
    max_results: int = 5
) -> dict[str, list[Product]]:
    """
    Convenience function to search eBay for all target products.

    Args:
        target_products: List of target products
        max_results: Max results per search

    Returns:
        Dict mapping target title to list of eBay competitors
    """
    with EbayScraper() as scraper:
        return scraper.search_for_target_products(target_products, max_results)


# ============================================================================
# LEGACY SUPPORT (Local HTML files)
# ============================================================================

class PriceScraper:
    """Playwright-based scraper for e-commerce product data."""

    def __init__(self, headless: bool = HEADLESS_MODE) -> None:
        self.headless = headless
        self._browser: Optional[Browser] = None
        self._playwright = None

    def __enter__(self) -> "PriceScraper":
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def _extract_price(self, price_text: str) -> float:
        """Extract numeric price from text."""
        if not price_text:
            return 0.0
        cleaned = re.sub(r"[^\d.]", "", price_text)
        try:
            return float(cleaned)
        except ValueError:
            return 0.0

    def _scrape_page(self, page: Page, url: str, selectors: dict) -> Optional[Product]:
        """Scrape a single page using provided CSS selectors."""
        try:
            page.goto(url, timeout=SCRAPER_TIMEOUT, wait_until="domcontentloaded")

            title_elem = page.query_selector(selectors.get("title", "h1"))
            title = title_elem.inner_text().strip() if title_elem else "Unknown"

            price_elem = page.query_selector(selectors.get("price", ".price"))
            price_text = price_elem.inner_text().strip() if price_elem else "0"
            price = self._extract_price(price_text)

            image_elem = page.query_selector(selectors.get("image", "img"))
            image_url = ""
            if image_elem:
                image_url = image_elem.get_attribute("src") or ""

            stock_elem = page.query_selector(selectors.get("stock", ".stock"))
            stock_status = "In Stock"
            if stock_elem:
                stock_status = stock_elem.inner_text().strip()

            return Product(
                title=title,
                price=price,
                image_url=image_url,
                stock_status=stock_status,
                source_url=url
            )

        except Exception as e:
            print(f"Error scraping {url}: {e}")
            return None

    def scrape_local_html(self, filename: str, selectors: dict) -> Optional[Product]:
        """Scrape a local HTML file from the data directory."""
        if not self._browser:
            raise RuntimeError("Scraper not initialized.")

        filepath = os.path.abspath(os.path.join(DATA_DIR, filename))
        if not os.path.exists(filepath):
            print(f"File not found: {filepath}")
            return None

        file_url = f"file://{filepath}"
        page = self._browser.new_page()
        try:
            return self._scrape_page(page, file_url, selectors)
        finally:
            page.close()


SELECTOR_PRESETS: dict[str, dict] = {
    "generic": {
        "title": "h1",
        "price": ".price",
        "image": "img.product-image",
        "stock": ".stock-status"
    }
}


def scrape_from_local_files(filenames: list[str], site_type: str = "generic") -> list[Product]:
    """Scrape from local HTML files (legacy support)."""
    selectors = SELECTOR_PRESETS.get(site_type, SELECTOR_PRESETS["generic"])
    products = []
    with PriceScraper() as scraper:
        for filename in filenames:
            product = scraper.scrape_local_html(filename, selectors)
            if product:
                products.append(product)
    return products


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Scraper Test")
    print("=" * 60)

    # Test 1: Load from JSON
    json_path = os.path.join(DATA_DIR, "target_products.json")
    if os.path.exists(json_path):
        print("\n1. Loading target products from JSON...")
        targets = load_target_products_from_json(json_path)
        for p in targets:
            print(f"   - {p.title[:50]}... @ ${p.price:.2f}")
    else:
        print(f"\n1. No JSON file found at {json_path}")
        print("   Creating sample JSON...")

        sample_targets = [
            {
                "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
                "price": 349.99,
                "image_url": "https://example.com/sony-xm5.jpg",
                "stock_status": "In Stock",
                "source_url": "https://mystore.com/sony-xm5"
            }
        ]
        targets = load_target_products_from_dict(sample_targets)

    # Test 2: Search eBay
    if targets:
        print("\n2. Searching eBay for competitors...")
        with EbayScraper() as scraper:
            for target in targets[:1]:  # Test with first product only
                results = scraper.search_ebay(target.title, max_results=3)
                print(f"\n   eBay results for '{target.title[:40]}...':")
                for r in results:
                    print(f"     - {r.title[:50]}... @ ${r.price:.2f}")
