from pathlib import Path

# root directory of the project
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

# .env file path
ENV_PATH = ROOT_DIR / ".env"

# data directory path
DATA_DIR = ROOT_DIR / "data"
KEYWORDS_DATA_PATH = DATA_DIR / "iptc_media_topics_with_synonyms.json"

# prompts directory path
PROMPTS_DIR = ROOT_DIR / "app" / "llm" / "prompts"