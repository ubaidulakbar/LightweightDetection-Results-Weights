import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent / 'splits'
REFERENCE = json.loads((SPLITS / 'reference_metrics.json').read_text(encoding='utf8'))
