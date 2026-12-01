import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve .env relative to this file so startup works from any working directory.
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_FILE)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
CHROMA_PATH = os.getenv("CHROMA_PATH")
PDF_PATH = os.getenv("PDF_PATH")
BASE_DIR = os.getenv("BASE_DIR")

if not GROQ_API_KEY:
    raise ValueError(f"GROQ_API_KEY is not set. Check {ENV_FILE}")

if not GROQ_MODEL:
    raise ValueError("GROQ_MODEL is not set in the environment variables.")

if not EMBEDDING_MODEL:
    raise ValueError("EMBEDDING_MODEL is not set in the environment variables.")

if not CHROMA_PATH:
    raise ValueError("CHROMA_PATH is not set in the environment variables.")

if not PDF_PATH:
    raise ValueError("PDF_PATH is not set in the environment variables.")
