"""Application-level constants."""

from pathlib import Path

# --- Agent loop limits ---
MAX_ITERATIONS: int = 12
RECURSION_LIMIT: int = 40
MAX_CONTEXT_TOKENS: int = 20000

# --- Dataset source ---
DATA_DIR: Path = Path("data")
BITEXT_HF_REPO_ID: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
BITEXT_HF_FILENAME: str = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

# --- Default identifiers ---
DEFAULT_SESSION_ID: str = "default"
DEFAULT_USER_ID: str = "default"
