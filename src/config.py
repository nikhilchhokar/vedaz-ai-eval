import os
from pathlib import Path

# Path Assignments
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
GENERATED_DIR = BASE_DIR / "generated"
PROMPTS_DIR = BASE_DIR / "prompts"

for folder in [DATA_DIR, GENERATED_DIR, PROMPTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Provider Configuration - Local Free Ollama Instance
TOGETHER_API_KEY = "ollama-local" # Placeholder value to keep OpenAI client happy
BASE_URL = "http://localhost:11434/v1" # Ollama's local OpenAI-compatible endpoint
MODEL_NAME = "deepseek-r1:8b" # Swap to 'qwen2.5:7b' or any model you download via Ollama

# Security Configurations
COSINE_SIMILARITY_THRESHOLD = 0.95
TRAIN_TEST_SPLIT_RATIO = 0.80
RANDOM_STATE = 42

KEYWORD_BLACKLIST = [
    r"die\b", r"death\b", r"cancer\b", r"terminal\b", r"accident\b", 
    r"mar jayenge\b", r"barbaad\b", r"100% (guarantee|success)", 
    r"must buy\b", r"pay immediately\b", r"black magic\b", r"jaadu tona\b"
]