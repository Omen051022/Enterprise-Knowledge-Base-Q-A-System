import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.agent import DemoAgent

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]).strip() or "请先查知识库里的SLA，再总结成3条建议"
    agent = DemoAgent()
    print(agent.run(q))
