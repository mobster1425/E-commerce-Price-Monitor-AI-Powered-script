"""
Visual Verification using Gemini Vision.
Compares product images to verify they are the same item.
Uses Base64 encoding to send images to Gemini.
"""

import base64
import io
import time
from typing import Optional

import requests
import google.generativeai as genai
from PIL import Image

from config import GOOGLE_API_KEY, VISION_MODEL, API_DELAY


# Configure Gemini API
genai.configure(api_key=GOOGLE_API_KEY)

# Safety settings to allow product images (knives, swimwear, etc.)
SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]

# Verification prompt
VERIFICATION_PROMPT = """Look at these two product images.
Do they show the exact same product model (same brand, same model, same variant)?
Minor differences in angle, lighting, or background are acceptable.
Answer strictly 'YES' or 'NO', followed by a brief explanation."""


def image_to_base64(image: Image.Image, format: str = "JPEG") -> dict:
    """
    Convert PIL Image to base64-encoded dict for Gemini API.

    Args:
        image: PIL Image object
        format: Image format (JPEG, PNG)

    Returns:
        Dict with mime_type and base64 data
    """
    # Convert to RGB if necessary (JPEG doesn't support transparency)
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    # Save image to bytes buffer
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    buffer.seek(0)

    # Encode to base64
    base64_data = base64.b64encode(buffer.read()).decode("utf-8")

    mime_type = f"image/{format.lower()}"

    return {
        "mime_type": mime_type,
        "data": base64_data
    }


def download_image_as_base64(url: str, timeout: int = 10) -> Optional[dict]:
    """
    Download an image from URL and return as base64-encoded dict.

    Args:
        url: Image URL to download
        timeout: Request timeout in seconds

    Returns:
        Dict with mime_type and base64 data, or None if download fails
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()

        # Open image and convert to base64
        image = Image.open(io.BytesIO(response.content))
        return image_to_base64(image)

    except Exception as e:
        print(f"Error downloading image from {url}: {e}")
        return None


def load_local_image_as_base64(filepath: str) -> Optional[dict]:
    """
    Load an image from local filesystem and return as base64-encoded dict.

    Args:
        filepath: Path to the image file

    Returns:
        Dict with mime_type and base64 data, or None if loading fails
    """
    try:
        image = Image.open(filepath)
        return image_to_base64(image)
    except Exception as e:
        print(f"Error loading image from {filepath}: {e}")
        return None


def get_image_as_base64(source: str | Image.Image) -> Optional[dict]:
    """
    Get image as base64 from URL, filepath, or PIL Image.

    Args:
        source: URL, filepath, or PIL Image

    Returns:
        Dict with mime_type and base64 data, or None if failed
    """
    if isinstance(source, Image.Image):
        return image_to_base64(source)
    elif isinstance(source, str):
        if source.startswith(("http://", "https://")):
            return download_image_as_base64(source)
        else:
            return load_local_image_as_base64(source)
    return None


def verify_images(
    image_a: str | Image.Image,
    image_b: str | Image.Image
) -> tuple[bool, str]:
    """
    Compare two product images using Gemini Vision with base64 encoding.

    Args:
        image_a: URL, filepath, or PIL Image of first product
        image_b: URL, filepath, or PIL Image of second product

    Returns:
        Tuple of (is_same_product: bool, explanation: str)
    """
    # Convert images to base64
    img_a_base64 = get_image_as_base64(image_a)
    img_b_base64 = get_image_as_base64(image_b)

    # Check if images loaded successfully
    if img_a_base64 is None or img_b_base64 is None:
        return False, "Failed to load one or both images"

    try:
        # Initialize Gemini Vision model
        model = genai.GenerativeModel(VISION_MODEL)

        # Build content with base64 images
        content = [
            VERIFICATION_PROMPT,
            {
                "inline_data": img_a_base64
            },
            {
                "inline_data": img_b_base64
            }
        ]

        # Send to Gemini
        response = model.generate_content(
            content,
            safety_settings=SAFETY_SETTINGS
        )

        # Parse response
        answer_text = response.text.strip().upper()
        is_same = answer_text.startswith("YES")

        return is_same, response.text.strip()

    except Exception as e:
        print(f"Error during visual verification: {e}")
        return False, f"Verification failed: {str(e)}"


def verify_image_urls(url_a: str, url_b: str) -> tuple[bool, str]:
    """
    Convenience function to verify two image URLs.

    Args:
        url_a: URL of first product image
        url_b: URL of second product image

    Returns:
        Tuple of (is_same_product: bool, explanation: str)
    """
    return verify_images(url_a, url_b)


def batch_verify(
    image_pairs: list[tuple[str, str]]
) -> list[tuple[bool, str]]:
    """
    Verify multiple image pairs with rate limiting.

    Args:
        image_pairs: List of (image_a, image_b) tuples (URLs or filepaths)

    Returns:
        List of (is_same, explanation) tuples
    """
    results = []
    for i, (img_a, img_b) in enumerate(image_pairs):
        print(f"Verifying pair {i + 1}/{len(image_pairs)}...")
        result = verify_images(img_a, img_b)
        results.append(result)

        # Rate limiting
        if i < len(image_pairs) - 1:
            time.sleep(API_DELAY)

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 3: Visual Verification Test")
    print("=" * 60)

    # Check if API key is configured
    if not GOOGLE_API_KEY:
        print("ERROR: GOOGLE_API_KEY not set in .env file")
        exit(1)

    print(f"\nUsing model: {VISION_MODEL}")
    print("Using: Base64 encoding for images")
    print("\nNote: This test requires actual image URLs to work properly.")
    print("The sample HTML files use placeholder URLs (example.com).")
    print("\nTo test with real images, you can:")
    print("1. Update the HTML files with real product image URLs")
    print("2. Or run a manual test with real URLs like this:")
    print("")
    print("  from visual_verifier import verify_image_urls")
    print("  result = verify_image_urls('https://real-url-1.jpg', 'https://real-url-2.jpg')")
    print("  print(result)")
    print("")

    # Demo with placeholder (will fail gracefully)
    print("-" * 60)
    print("Demo test with placeholder URLs (expected to fail):")
    print("-" * 60)

    test_url_a = "https://example.com/images/sony-wh1000xm5-black.jpg"
    test_url_b = "https://example.com/images/sony-xm5-blk.jpg"

    is_same, explanation = verify_images(test_url_a, test_url_b)
    print(f"\nResult: {'SAME PRODUCT' if is_same else 'DIFFERENT/FAILED'}")
    print(f"Explanation: {explanation}")
