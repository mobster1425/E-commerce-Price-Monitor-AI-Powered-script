"""
Configuration module for the Price Monitor application.
Handles API keys and application settings.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Configuration
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# Gemini Model Settings
EMBEDDING_MODEL: str = "models/gemini-embedding-001"
VISION_MODEL: str = "gemini-2.5-flash"

# Matching Settings
SIMILARITY_THRESHOLD: float = 0.85

# Rate Limiting (seconds between API calls)
API_DELAY: int = 4

# Scraper Settings
SCRAPER_TIMEOUT: int = 30000  # milliseconds
HEADLESS_MODE: bool = False  # Set to True for production

# File Paths
DATA_DIR: str = "data"
OUTPUT_FILE: str = "price_intelligence_report.csv"
