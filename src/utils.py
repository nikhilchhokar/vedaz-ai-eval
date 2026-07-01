import json
import logging
from pathlib import Path
from typing import Dict, Any
from rich.logging import RichHandler

# Set up unified structural logging with Rich formatting
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("vedaz_pipeline")

def count_words(text: str) -> int:
    """Calculates clean structural word count approximation."""
    if not text:
        return 0
    return len(text.strip().split())

def save_json_report(file_path: Path, data: Dict[str, Any]) -> None:
    """Safely saves a JSON audit report to disk."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"[green]✓[/green] Saved diagnostic report: {file_path.name}")
    except Exception as e:
        logger.error(f"Failed to export JSON report {file_path.name}: {str(e)}")

def save_markdown_report(file_path: Path, markdown_text: str) -> None:
    """Safely saves an evaluation summary report in Markdown format."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(markdown_text)
        logger.info(f"[green]✓[/green] Saved markdown report: {file_path.name}")
    except Exception as e:
        logger.error(f"Failed to export markdown report {file_path.name}: {str(e)}")