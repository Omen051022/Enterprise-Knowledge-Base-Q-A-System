import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.pipeline import build_index

if __name__ == "__main__":
    items = build_index()
    print(f"indexed chunks: {len(items)}")
