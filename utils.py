"""
Config and Mongo settings for main.py and api.py (avoids circular import).
"""
import json
import logging
import os
import urllib.parse
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("utils")

# ----------------- Prompt (for default config) -----------------
SYSTEM_PROMPT = ""
SYSTEM_GUARDRAILS = ""
_config_path = os.path.join(os.path.dirname(__file__), "prompt.yaml")
if os.path.exists(_config_path):
    with open(_config_path, encoding="utf-8") as fh:
        loaded_data = yaml.safe_load(fh) or {}
        SYSTEM_PROMPT = loaded_data.get("prompt", "")
        SYSTEM_GUARDRAILS = loaded_data.get("guardrails", "")
else:
    SYSTEM_PROMPT = "You are a helpful AI assistant. Be polite and concise."
    SYSTEM_GUARDRAILS = ""

# ----------------- Assistant config (file) -----------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "assistant_config.json")
DEFAULT_CONFIG = {
    "voice": "hi-IN-Chirp3-HD-Despina",
    "language": "hi-IN",
    "speed": 1.0,
    "prompt": SYSTEM_PROMPT,
    "temperature": 0.7,
    "guardrails": SYSTEM_GUARDRAILS,
}


def load_config() -> Dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        return DEFAULT_CONFIG.copy()
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = f.read().strip()
            if not data:
                return DEFAULT_CONFIG.copy()
            parsed = json.loads(data)
            return {**DEFAULT_CONFIG, **parsed} if parsed else DEFAULT_CONFIG.copy()
    except Exception as e:
        logger.warning(f"Error loading config: {e}")
        return DEFAULT_CONFIG.copy()


def save_config(config: Dict[str, Any]) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# ----------------- MongoDB -----------------
MONGO_USER = os.getenv("MONGO_USER")
MONGO_PASS = os.getenv("MONGO_PASS")
MONGO_HOST = os.getenv("MONGO_HOST")
MONGO_PORT = int(os.getenv("MONGO_PORT"))
MONGO_DB = os.getenv("MONGO_DB")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")

_u = urllib.parse.quote_plus(MONGO_USER or "")
_p = urllib.parse.quote_plus(MONGO_PASS or "")
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"
