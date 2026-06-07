from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.agent import CoordinatorAgent, DemoAgent
from rag_agent.long_memory import list_memories
from rag_agent.memory import GLOBAL_MEMORY
from rag_agent.multi_agent import OrchestratorAgent
from rag_agent.pipeline import agent_answer, agent_answer_stream, agent_answer_tool_stream, local_tool_test_runtime, warmup_runtime, warmup_runtime_local

app = FastAPI(title="RAG Agent Demo API", version="0.1.0")
app.mount("/assets", StaticFiles(directory=str(ROOT / "assets")), name="assets")


@app.on_event("startup")
async def warmup_app() -> None:
    try:
        warmup_runtime_local()
    except Exception:
        pass


class AskRequest(BaseModel):
    question: str
    session_id: str = "demo-session"


DEMO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>企业制度问答助手</title>
  <style>
    body {
      font-family: "Microsoft YaHei", sans-serif;
      margin: 0;
      color:#1f2937;
      background:
        linear-gradient(rgba(10, 22, 45, 0.58), rgba(10, 22, 45, 0.58)),
        url('/assets/bg.jpg') center center / cover fixed no-repeat;
    }
    .topbar { background:#0f172a; color:#e2e8f0; padding:14px 22px; font-weight:700; letter-spacing:.5px; }
    .layout { display:grid; grid-template-columns: 320px 1fr; gap:16px; padding:16px; max-width:1320px; margin:0 auto; }
    .panel { background:white; border-radius:12px; box-shadow:0 8px 24px rgba(0,0,0,.05); }
    .sidebar { padding:14px; }
    .main { padding:18px; }
    h1 { margin:0; font-size:28px; }
    .hint { color:#475569; margin:8px 0 12px 0; }
    .k { font-size:13px; color:#64748b; margin-top:10px; margin-bottom:6px; }
    .tag { display:inline-block; margin:4px 6px 0 0; padding:6px 10px; border-radius:999px; background:#e2e8f0; color:#0f172a; font-size:12px; cursor:pointer; }
    .tag:hover { background:#cbd5e1; }
    .chat-list { margin-top:10px; border:1px solid #e2e8f0; border-radius:10px; max-height:260px; overflow:auto; background:#fff; }
    .chat-item { padding:8px 10px; border-bottom:1px solid #eef2f7; cursor:pointer; }
    .chat-item:last-child { border-bottom:none; }
    .chat-item.active { background:#e0ecff; }
    .chat-title { font-size:13px; font-weight:700; color:#1e293b; }
    .chat-sub { font-size:11px; color:#64748b; margin-top:2px; }
    .mini-row { display:grid; grid-template-columns: 1fr 1fr; gap:8px; margin-top:8px; }
    .btn-mini { width:100%; margin:0; padding:8px 10px; font-size:12px; border:none; border-radius:8px; cursor:pointer; }
    .btn-new { background:#0ea5e9; color:#fff; }
    .btn-del { background:#ef4444; color:#fff; }
    textarea, input { width:100%; padding:10px; border:1px solid #cbd5e1; border-radius:8px; }
    .toolbar { margin-top:10px; }
    button { margin-top:8px; margin-right:8px; padding:10px 14px; border:none; border-radius:8px; background:#1d4ed8; color:white; cursor:pointer; }
    button.secondary { background:#334155; }
    pre { white-space:pre-wrap; word-break:break-word; background:#0b1220; color:#e5e7eb; padding:12px; border-radius:8px; min-height:130px; }
    .row { display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-top:10px; }
    .row3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:12px; margin-top:10px; }
    .card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px; }
    .muted { color:#64748b; font-size:12px; }
  </style>
</head>
<body>
  <div class="topbar">企业内网 · 制度与流程问答系统</div>
  <div class="layout">
    <div class="panel sidebar">
      <div class="k">任务对话列表</div>
      <input id="newTask" placeholder="输入新任务，例如：采购审批流程咨询" />
      <div class="mini-row">
        <button class="btn-mini btn-new" onclick="newChat()">新建对话</button>
        <button class="btn-mini btn-del" onclick="deleteChat()">删除当前</button>
      </div>
      <div id="chatList" class="chat-list"></div>
      <div class="k">制度分类</div>
      <div><span class="tag" onclick="preset('财务报销流程是什么？')">财务报销</span></div>
      <div><span class="tag" onclick="preset('差旅报销上限是多少？')">差旅制度</span></div>
      <div><span class="tag" onclick="preset('P1故障响应时限是多少？')">SLA规范</span></div>
      <div><span class="tag" onclick="preset('退款申请条件是什么？')">售后政策</span></div>
      <div class="k">会话设置</div>
      <input id="sid" value="hr-policy-session-001" />
      <div class="muted">使用同一个会话ID可演示多轮记忆。</div>
    </div>
    <div class="panel main">
      <h1>企业内部制度问答助手</h1>
      <p class="hint">面向员工制度咨询场景，支持来源追溯、流式响应、MCP 工具调用、Agent 决策与多智能体协作。若当前没有 HF 账号或 token，推荐使用“本地测试流式”。</p>
      <textarea id="q">差旅报销上限是多少？超过后如何处理？</textarea>
      <div class="toolbar">
        <button onclick="ask()">制度问答</button>
        <button onclick="streamAsk()">流式回复</button>
        <button class="secondary" onclick="agentToolStream()">Agent工具流式(HF)</button>
        <button class="secondary" onclick="agentToolTest()">本地测试流式(无需HF)</button>
        <button class="secondary" onclick="agentRun()">单Agent编排</button>
        <button class="secondary" onclick="multiAgentRun()">多Agent协作</button>
      </div>
      <div class="k">回答结果</div>
      <pre id="out"></pre>
      <div class="row3">
        <div class="card">
          <h4>引用来源（命中片段）</h4>
          <pre id="hits"></pre>
        </div>
        <div class="card">
          <h4>执行轨迹 / Prompt预览</h4>
          <pre id="prompt"></pre>
        </div>
        <div class="card">
          <h4>长期记忆（SQLite）</h4>
          <pre id="longmem"></pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    const out = document.getElementById('out');
    const hits = document.getElementById('hits');
    const promptEl = document.getElementById('prompt');
    const longmemEl = document.getElementById('longmem');
    const qEl = document.getElementById('q');
    const sidEl = document.getElementById('sid');
    const newTaskEl = document.getElementById('newTask');
    const chatListEl = document.getElementById('chatList');
    const getSessionId = () => (sidEl.value || 'demo-session').trim();
    const CHAT_KEY = 'policy_chat_sessions_v1';
    let chats = [];
    let activeChatId = '';

    function loadChats() {
      const raw = localStorage.getItem(CHAT_KEY);
      chats = raw ? JSON.parse(raw) : [];
      if (!chats.length) {
        const seed = {
          id: 'chat-' + Date.now(),
          title: '差旅报销咨询',
          session_id: 'hr-policy-session-001',
          default_question: '差旅报销上限是多少？超过后如何处理？'
        };
        chats.push(seed);
      }
      if (!activeChatId || !chats.find(c => c.id === activeChatId)) {
        activeChatId = chats[0].id;
      }
      persistChats();
      renderChats();
      applyActiveChat();
    }

    function persistChats() {
      localStorage.setItem(CHAT_KEY, JSON.stringify(chats));
    }

    function renderChats() {
      chatListEl.innerHTML = '';
      chats.forEach(c => {
        const div = document.createElement('div');
        div.className = 'chat-item' + (c.id === activeChatId ? ' active' : '');
        div.onclick = () => selectChat(c.id);
        div.innerHTML = `
          <div class="chat-title">${c.title}</div>
          <div class="chat-sub">session: ${c.session_id}</div>
          <div class="chat-sub">任务: ${c.default_question.slice(0, 34)}</div>
        `;
        chatListEl.appendChild(div);
      });
    }

    function selectChat(id) {
      activeChatId = id;
      renderChats();
      applyActiveChat();
    }

    function applyActiveChat() {
      const c = chats.find(x => x.id === activeChatId);
      if (!c) return;
      sidEl.value = c.session_id;
      qEl.value = c.default_question;
      out.textContent = '';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';
      refreshLongMemory();
    }

    function newChat() {
      const task = (newTaskEl.value || '').trim();
      if (!task) {
        alert('请先输入任务名称');
        newTaskEl.focus();
        return;
      }
      const id = 'chat-' + Date.now();
      const session = 'session-' + Date.now();
      chats.unshift({
        id,
        title: task,
        session_id: session,
        default_question: `请根据公司制度回答：${task}`
      });
      activeChatId = id;
      persistChats();
      renderChats();
      applyActiveChat();
      newTaskEl.value = '';
      out.textContent = `已创建新会话：${task}`;
    }

    function deleteChat() {
      if (chats.length <= 1) {
        alert('至少保留一个对话');
        return;
      }
      chats = chats.filter(c => c.id !== activeChatId);
      activeChatId = chats[0].id;
      persistChats();
      renderChats();
      applyActiveChat();
    }

    function preset(text) {
      qEl.value = text;
      const c = chats.find(x => x.id === activeChatId);
      if (c) {
        c.default_question = text;
        persistChats();
        renderChats();
      }
    }

    async function ask() {
      out.textContent = '请求中...';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';
      const r = await fetch('/api/rag/ask', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value})
      });
      const j = await r.json();
      if (!r.ok) { out.textContent = JSON.stringify(j, null, 2); return; }
      out.textContent = j.answer || '';
      hits.textContent = JSON.stringify((j.hits || []).map(x => ({
        chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
      })), null, 2);
      promptEl.textContent = j.prompt_preview || '';
    }

    async function streamAsk() {
      out.textContent = '';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';

      const queue = [];
      let renderTimer = null;
      const flush = () => {
        const step = 3; // 每帧输出字符数，可调大/调小
        if (queue.length === 0) {
          renderTimer = null;
          return;
        }
        out.textContent += queue.splice(0, step).join('');
        renderTimer = requestAnimationFrame(flush);
      };
      const enqueueText = (text) => {
        for (const ch of text) queue.push(ch);
        if (!renderTimer) renderTimer = requestAnimationFrame(flush);
      };

      const r = await fetch('/api/rag/ask/stream', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value})
      });
      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\\n\\n');
        buffer = parts.pop();
        for (const part of parts) {
          const line = part.split('\\n').find(x => x.startsWith('data: '));
          if (!line) continue;
          try {
            const evt = JSON.parse(line.slice(6));
            if (evt.type === 'delta') enqueueText(evt.text || '');
            if (evt.type === 'error') enqueueText('\\n[ERROR] ' + evt.message);
          } catch {}
        }
      }
    }

    async function agentToolStream() {
      out.textContent = '';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';

      const timeline = [];
      const pendingTimeline = [];
      let timelineTimer = null;
      let answerText = '';
      let statusText = '请求中...';
      const renderTimeline = () => {
        promptEl.textContent = JSON.stringify(timeline.slice(-50), null, 2);
      };
      const pumpTimeline = () => {
        if (timelineTimer) return;
        const step = () => {
          if (pendingTimeline.length === 0) {
            timelineTimer = null;
            return;
          }
          timeline.push(pendingTimeline.shift());
          renderTimeline();
          timelineTimer = setTimeout(step, 140);
        };
        timelineTimer = setTimeout(step, 0);
      };

      const r = await fetch('/api/agent/run_stream', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value, session_id:getSessionId()})
      });
      if (!r.ok || !r.body) {
        out.textContent = JSON.stringify(await r.json(), null, 2);
        return;
      }

      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      const nextFrame = () => new Promise(requestAnimationFrame);
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\\n\\n');
        buffer = parts.pop();
        for (const part of parts) {
          const line = part.split('\\n').find(x => x.startsWith('data: '));
          if (!line) continue;
          try {
            const evt = JSON.parse(line.slice(6));
            pendingTimeline.push(evt);
            pumpTimeline();
            if (evt.type === 'status') {
              statusText = evt.message || statusText;
              out.textContent = statusText + (answerText ? '\\n\\n' + answerText : '');
            }
            if (evt.type === 'meta') {
              hits.textContent = JSON.stringify((evt.hits || []).map(x => ({
                chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
              })), null, 2);
              if (evt.stage === 'prepared') {
                statusText = '已完成准备，正在进入工具调用 / 推理阶段...';
                out.textContent = statusText;
              }
            }
            if (evt.type === 'text_delta') {
              answerText += (evt.text || '');
              out.textContent = answerText;
            }
            if (evt.type === 'final') {
              answerText = evt.text || answerText;
              out.textContent = answerText;
              hits.textContent = JSON.stringify((evt.hits || []).map(x => ({
                chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
              })), null, 2);
              await refreshLongMemory();
            }
            if (evt.type === 'done') {
              out.textContent = answerText || '处理完成';
            }
            if (evt.type === 'error') {
              out.textContent = '\\n[ERROR] ' + (evt.message || 'unknown error');
            }
          } catch {}
          await nextFrame();
        }
      }
    }

    async function agentToolTest() {
      out.textContent = '';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';

      const timeline = [];
      const pendingTimeline = [];
      let timelineTimer = null;
      let answerText = '';
      let statusText = '请求中...';
      const renderTimeline = () => {
        promptEl.textContent = JSON.stringify(timeline.slice(-50), null, 2);
      };
      const pumpTimeline = () => {
        if (timelineTimer) return;
        const step = () => {
          if (pendingTimeline.length === 0) {
            timelineTimer = null;
            return;
          }
          timeline.push(pendingTimeline.shift());
          renderTimeline();
          timelineTimer = setTimeout(step, 140);
        };
        timelineTimer = setTimeout(step, 0);
      };

      const r = await fetch('/api/agent/run_stream_test', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value, session_id:getSessionId()})
      });
      if (!r.ok || !r.body) {
        out.textContent = JSON.stringify(await r.json(), null, 2);
        return;
      }

      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      const nextFrame = () => new Promise(requestAnimationFrame);
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\\n\\n');
        buffer = parts.pop();
        for (const part of parts) {
          const line = part.split('\\n').find(x => x.startsWith('data: '));
          if (!line) continue;
          try {
            const evt = JSON.parse(line.slice(6));
            pendingTimeline.push(evt);
            pumpTimeline();
            if (evt.type === 'status') {
              statusText = evt.message || statusText;
              out.textContent = statusText + (answerText ? '\\n\\n' + answerText : '');
            }
            if (evt.type === 'meta') {
              hits.textContent = JSON.stringify((evt.hits || []).map(x => ({
                chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
              })), null, 2);
              if (evt.stage === 'prepared') {
                statusText = '已完成本地准备，正在进入工具调用 / 推理阶段...';
                out.textContent = statusText;
              }
            }
            if (evt.type === 'text_delta') {
              answerText += (evt.text || '');
              out.textContent = answerText;
            }
            if (evt.type === 'final') {
              answerText = evt.text || answerText;
              out.textContent = answerText;
              hits.textContent = JSON.stringify((evt.hits || []).map(x => ({
                chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
              })), null, 2);
            }
            if (evt.type === 'done') {
              out.textContent = answerText || '处理完成';
            }
            if (evt.type === 'error') {
              out.textContent = '\\n[ERROR] ' + (evt.message || 'unknown error');
            }
          } catch {}
          await nextFrame();
        }
      }
    }

    async function agentRun() {
      out.textContent = '请求中...';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';
      const r = await fetch('/api/agent/run', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value, session_id:getSessionId()})
      });
      const j = await r.json();
      out.textContent = j.output || JSON.stringify(j, null, 2);
      await refreshLongMemory();
    }

    async function multiAgentRun() {
      out.textContent = '请求中...';
      hits.textContent = '';
      promptEl.textContent = '';
      longmemEl.textContent = '';
      const r = await fetch('/api/agent/run_multi', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value, session_id:getSessionId()})
      });
      const j = await r.json();
      if (!r.ok) { out.textContent = JSON.stringify(j, null, 2); return; }
      out.textContent = j.final_answer || '';
      hits.textContent = JSON.stringify((j.artifacts?.hits || []).map(x => ({
        chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
      })), null, 2);
      promptEl.textContent = JSON.stringify({trace: j.traces, verification: j.artifacts?.verification, memory: j.artifacts?.memory_preview}, null, 2);
      await refreshLongMemory();
    }

    async function refreshLongMemory() {
      const sid = getSessionId();
      const r = await fetch(`/api/agent/long_memory/${encodeURIComponent(sid)}`);
      const j = await r.json();
      if (!r.ok) { longmemEl.textContent = JSON.stringify(j, null, 2); return; }
      const recs = (j.records || []).slice(0, 8).map(x => ({
        id: x.id, role: x.role, summary: x.summary, created_at: x.created_at
      }));
      longmemEl.textContent = JSON.stringify(recs, null, 2);
    }
  </script>
  <script>loadChats();</script>
</body>
</html>
"""


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    return DEMO_HTML


@app.post("/api/rag/ask")
def ask(req: AskRequest):
    try:
        result = agent_answer(req.question)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/rag/ask/stream")
async def ask_stream(req: AskRequest):
    async def event_gen() -> AsyncIterator[str]:
        try:
            for delta in agent_answer_stream(req.question):
                payload = {"type": "delta", "text": delta}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: {\"type\":\"done\"}\n\n"
        except Exception as e:
            payload = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/agent/run_stream")
async def agent_run_stream(req: AskRequest):
    async def event_gen() -> AsyncIterator[str]:
        try:
            for evt in agent_answer_tool_stream(req.question):
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
        except Exception as e:
            payload = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/agent/run_stream_test")
async def agent_run_stream_test(req: AskRequest):
    async def event_gen() -> AsyncIterator[str]:
        try:
            for evt in local_tool_test_runtime(req.question):
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
        except Exception as e:
            payload = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/agent/run")
def agent_run(req: AskRequest):
    try:
        agent = DemoAgent()
        result = agent.run(req.question, session_id=req.session_id)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/agent/run_multi")
def agent_run_multi(req: AskRequest):
    try:
        orchestrator = OrchestratorAgent()
        result = orchestrator.run(req.question, session_id=req.session_id)
        return JSONResponse(
            {
                "session_id": result.session_id,
                "final_answer": result.final_answer,
                "traces": [t.__dict__ for t in result.traces],
                "artifacts": result.artifacts,
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/mcp/tools/list")
def mcp_list_tools():
    """MCP tools/list - enumerate available tools."""
    try:
        agent = CoordinatorAgent()
        return JSONResponse({"tools": agent.mcp.list_tools()})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/mcp/tools/call")
def mcp_call_tool(req: dict):
    """MCP tools/call - invoke a tool by name."""
    try:
        agent = CoordinatorAgent()
        name = req.get("name", "")
        arguments = req.get("arguments", {})
        return JSONResponse(agent.mcp.call_tool(name, arguments))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/agent/memory/{session_id}")
def agent_memory(session_id: str):
    turns = [t.__dict__ for t in GLOBAL_MEMORY.get(session_id)]
    return JSONResponse({"session_id": session_id, "turns": turns})


@app.get("/api/agent/long_memory/{session_id}")
def agent_long_memory(session_id: str):
    recs = [r.__dict__ for r in list_memories(session_id, limit=50)]
    return JSONResponse({"session_id": session_id, "records": recs})

