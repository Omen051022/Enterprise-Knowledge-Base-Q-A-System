import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.pipeline import agent_answer

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]).strip() or "退款政策是什么？"
    result = agent_answer(q)
    print(json.dumps(result, ensure_ascii=False, indent=2))
