import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys
CORE_API_KEY = os.getenv("CORE_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Important Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOADS_DIR = os.path.join(BASE_DIR, "downloads")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

# Model Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHAT_MODEL = "gemini-2.5-flash"

# Similarity thresholds
RELEVANCE_THRESHOLD = 0.65

# Chunking Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# API Settings
CORE_API_BASE_URL = "https://api.core.ac.uk/v3"
