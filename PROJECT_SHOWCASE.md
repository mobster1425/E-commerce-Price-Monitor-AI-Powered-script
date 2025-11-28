# AI-Powered E-commerce Price Monitor

## Project Overview

Built a production-ready **Python automation tool** that monitors competitor prices on eBay using **AI (Google Gemini)**. The system searches eBay for matching products, uses **semantic embeddings** to find the best matches (even with different wording), and **AI vision** to visually confirm products are identical before alerting on price undercuts.

**Output:** A `price_intelligence_report.csv` with confirmed competitor undercuts and actionable pricing insights.

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.12** | Runtime environment |
| **Playwright** | Headless browser automation, eBay scraping |
| **Google Gemini Embeddings** | Semantic text matching (gemini-embedding-001) |
| **Google Gemini Vision** | Visual product verification (gemini-2.5-flash) |
| **scikit-learn** | Cosine similarity calculations |
| **Pandas** | Data processing and CSV export |
| **Pillow** | Image handling and Base64 encoding |
| **python-dotenv** | Environment variable management |

---

## Key Features

### 1. JSON-Based Product Input
- Load your store's products from a simple JSON file
- Flexible schema: title, price, image_url, stock_status
- Easy integration with existing inventory systems

### 2. Intelligent eBay Search
- Automated search using product titles as queries
- Playwright with anti-bot measures (custom user agent, stealth mode)
- Scrolling to load lazy content
- Extracts top 5 results per product: title, price, image, URL, condition

### 3. Semantic Product Matching (AI Embeddings)
- Converts product titles to 768-dimensional vectors using Gemini
- Calculates cosine similarity between your products and eBay listings
- Finds matches even with different wording:
  - "Sony WH-1000XM5 Wireless Noise Canceling Headphones"
  - "SONY WH-1000XM5 Wireless Noise-Canceling Over-the-Ear"
  - **= 95% match!**
- Configurable threshold (default: 85%)

### 4. Visual Verification (AI Vision)
- Downloads and Base64-encodes product images
- Sends both images to Gemini Vision for comparison
- Asks: "Are these the exact same product model?"
- Prevents false positives (e.g., same name but different color/variant)
- Returns YES/NO with explanation

### 5. Price Intelligence Alerts
- Calculates price difference between your store and eBay
- Flags undercuts: "eBay is $200.01 cheaper!"
- Generates CSV report with all data points
- Console alerts for confirmed undercuts

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT: target_products.json                   │
│        Your products: title, price, image_url                    │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Phase 1: eBay Search                          │
│  Playwright → Search eBay → Extract Top 5 Results per Product   │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Phase 2: Semantic Matching                       │
│  Gemini Embeddings → Cosine Similarity → Find Best Match (>85%) │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Phase 3: Visual Verification                     │
│  Gemini Vision → Compare Images → Confirm Same Product (YES/NO) │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Phase 4: Price Intelligence                     │
│  Calculate Undercuts → Generate Alerts → Export CSV Report       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
price-monitor-gemini/
├── config.py              # API keys, model settings, thresholds
├── scraper.py             # Playwright eBay scraping + JSON loader
├── matcher.py             # Gemini Embeddings + cosine similarity
├── visual_verifier.py     # Gemini Vision + Base64 image encoding
├── main.py                # Pipeline orchestration
├── data/
│   └── target_products.json   # Your products (input)
├── price_intelligence_report.csv  # Output report
├── requirements.txt       # Python dependencies
├── .env                   # API key (GOOGLE_API_KEY)
└── progress.md            # Development progress tracker
```

---

## Sample Input

### target_products.json

```json
[
    {
        "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
        "price": 349.99,
        "image_url": "https://m.media-amazon.com/images/I/61vJtKbAssL._AC_SL1500_.jpg"
    },
    {
        "title": "Apple AirPods Pro 2nd Generation with MagSafe Case",
        "price": 249.00,
        "image_url": "https://m.media-amazon.com/images/I/61SUj2aKoEL._AC_SL1500_.jpg"
    }
]
```

---

## Sample Output

### Console Output

```
======================================================================
 UNDERCUT ALERTS
======================================================================

  Product: Sony WH-1000XM5 Wireless Noise Canceling Headphones
  Your Price:  $349.99
  eBay Price:  $149.98
  Difference:  $200.01
  Similarity:  95.0%
  Visual:      Confirmed
  eBay Link:   https://www.ebay.com/itm/175901103805

  >>> CONFIRMED UNDERCUT: eBay is $200.01 cheaper!

  Product: Apple AirPods Pro 2nd Generation with MagSafe Case
  Your Price:  $249.00
  eBay Price:  $149.99
  Difference:  $99.01
  Similarity:  95.0%
  Visual:      Confirmed

  >>> CONFIRMED UNDERCUT: eBay is $99.01 cheaper!
```

### CSV Export (price_intelligence_report.csv)

| Target Product | Target Price | eBay Product | eBay Price | Similarity | Visual Match | Undercut |
|----------------|--------------|--------------|------------|------------|--------------|----------|
| Sony WH-1000XM5 Wireless... | $349.99 | SONY WH-1000XM5 Wireless... | $149.98 | 95.0% | Yes | YES |
| Apple AirPods Pro 2nd Gen... | $249.00 | Apple AirPods Pro 2nd Gen... | $149.99 | 95.0% | Yes | YES |
| Bose QuietComfort Ultra... | $429.00 | BOSE QuietComfort Ultra... | $215.00 | 91.9% | No | YES |

---

## AI Analysis Examples

### Semantic Matching Output

```
Target: "Sony WH-1000XM5 Wireless Noise Canceling Headphones"

eBay Results + Similarity Scores:
  [1] WH-1000XM5 Wireless Industry Leading Noi... = 93.5%
  [2] Genuine Sony WH-1000XM5/L Wireless Noise... = 93.3%
  [3] Sony WH-1000XM5/B Wireless Industry Lead... = 94.9%
  [4] Sony - WH1000XM5 Wireless Noise-Cancelin... = 93.3%
  [5] SONY WH-1000XM5 Wireless Noise-Canceling... = 95.0% ← BEST MATCH
```

### Visual Verification Output

```
Comparing images...
  Target:     https://m.media-amazon.com/images/I/61vJtKbAssL._AC_SL1500_.jpg
  Competitor: https://i.ebayimg.com/images/g/OWoAAOSwGrxjQv1Q/s-l1600.jpg

Gemini Vision Response:
  "YES. The images show the exact same product model and color variant,
   with only minor differences in angle and lighting."

Result: MATCH ✓
```

### False Positive Prevention

```
Target: "Bose QuietComfort Ultra Headphones" (over-ear)
eBay Match: "BOSE QuietComfort Ultra True Wireless" (earbuds)

Semantic Similarity: 91.9% (above threshold)

Gemini Vision Response:
  "NO. Image 1 shows Bose QuietComfort over-ear headphones,
   while Image 2 shows the packaging for Bose QuietComfort earbuds."

Result: NO MATCH ✗ (correctly rejected!)
```

---

## Technical Highlights

### Anti-Bot Measures
```python
browser = playwright.chromium.launch(
    args=[
        "--disable-blink-features=AutomationControlled",
        "--no-sandbox"
    ]
)
page = browser.new_page(
    user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)..."
)
```

### Lazy Content Loading
```python
# Scroll to trigger lazy loading (like infinite scroll)
page.evaluate("""
    async () => {
        for (let i = 0; i < 8; i++) {
            window.scrollBy(0, 400);
            await new Promise(r => setTimeout(r, 500));
        }
    }
""")
```

### Base64 Image Encoding for Vision API
```python
def image_to_base64(image: Image) -> dict:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return {
        "mime_type": "image/jpeg",
        "data": base64.b64encode(buffer.read()).decode("utf-8")
    }
```

### Rate Limiting
```python
API_DELAY = 4  # seconds between Gemini API calls
# Prevents 429 (rate limit) errors on free tier
```

---

## Configuration

### config.py

```python
# Gemini Models
EMBEDDING_MODEL = "models/gemini-embedding-001"
VISION_MODEL = "gemini-2.5-flash"

# Matching Settings
SIMILARITY_THRESHOLD = 0.85  # 85% minimum match

# Rate Limiting
API_DELAY = 4  # seconds between API calls
```

---

## Skills Demonstrated

- **Web Scraping & Automation** (Playwright, JavaScript evaluation, lazy loading)
- **AI/LLM Integration** (Google Gemini Embeddings + Vision)
- **Vector Similarity Search** (Embeddings, cosine similarity)
- **Computer Vision** (Image comparison, Base64 encoding)
- **Python** (Type hints, dataclasses, async patterns)
- **Data Processing** (Pandas, JSON, CSV export)
- **API Design** (Rate limiting, error handling, retry logic)

---

## Results

- **3 products analyzed** in test run
- **2 confirmed undercuts** detected with visual verification
- **1 false positive prevented** by vision AI (headphones vs. earbuds)
- **Automated monitoring** replacing hours of manual price checking
- **Actionable intelligence** for competitive pricing decisions

---

## Use Cases

- **E-commerce Sellers:** Monitor if competitors are undercutting your prices
- **Retailers:** Track price parity across marketplaces
- **Brands:** Identify unauthorized resellers selling below MAP
- **Arbitrage:** Find price discrepancies between platforms

---

## How to Run

```bash
# 1. Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
playwright install chromium

# 2. Configure
echo "GOOGLE_API_KEY=your_key_here" > .env

# 3. Add your products
# Edit data/target_products.json

# 4. Run
python main.py
```

---

*Built with Python, Playwright, and Google Gemini AI (Embeddings + Vision)*
