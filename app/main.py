import os, glob, uuid, json, requests
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

app = FastAPI(title="Enterprise Local RAG Chatbot")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
COLLECTION = "company_docs"
LOG_PATH = os.getenv("LOG_PATH", "/app/data/questions.jsonl")

def log_question(question, top_score, answer):
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "question": question, "top_score": top_score, "answer": answer}
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        print("log error:", e)

qdrant = QdrantClient(url=QDRANT_URL)

def get_embedding(text: str):
    res = requests.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text}, timeout=60)
    res.raise_for_status()
    return res.json()["embedding"]

class QueryRequest(BaseModel):
    question: str

@app.post("/ingest")
def ingest_docs():
    files = glob.glob("/app/docs/*.txt")
    if not files:
        return {"status": "no files found in /app/docs"}
    sample_vec = get_embedding("test")
    qdrant.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=len(sample_vec), distance=Distance.COSINE),
    )
    points = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f.read().splitlines():
                if line.strip():
                    vec = get_embedding(line.strip())
                    points.append(PointStruct(id=str(uuid.uuid4()), vector=vec, payload={"text": line.strip(), "source": os.path.basename(path)}))
    qdrant.upsert(collection_name=COLLECTION, points=points)
    return {"status": "indexed", "chunks": len(points)}

@app.post("/ask")
def ask_question(req: QueryRequest):
    q_vec = get_embedding(req.question)
    hits = qdrant.search(collection_name=COLLECTION, query_vector=q_vec, limit=3)
    context = "\n".join([h.payload["text"] for h in hits])
    prompt = f"Answer the question using ONLY the context below. Be concise.\n\nContext:\n{context}\n\nQuestion: {req.question}\nAnswer:"
    res = requests.post(f"{OLLAMA_URL}/api/generate", json={"model": LLM_MODEL, "prompt": prompt, "stream": False}, timeout=60)
    res.raise_for_status()
    answer = res.json()["response"]
    top_score = round(hits[0].score, 3) if hits else 0.0
    log_question(req.question, top_score, answer)
    return {"answer": answer, "sources": [h.payload for h in hits], "top_score": top_score}

@app.get("/", response_class=HTMLResponse)
def home():
    return """<!DOCTYPE html>
<html>
<head><title>Enterprise Local RAG Chatbot</title></head>
<body style="font-family:sans-serif;max-width:650px;margin:40px auto;">
<h2>Enterprise Local RAG Chatbot (Docker + Qdrant + Ollama)</h2>
<button id="idxBtn" style="padding:8px;">1. Index Documents (/docs)</button><br><br>
<input id="q" style="width:75%;padding:8px;" value="What is the remote work policy?"/>
<button id="askBtn" style="padding:8px;">Ask</button>
<pre id="out" style="background:#f4f4f4;padding:15px;margin-top:20px;white-space:pre-wrap;">Ready.</pre>
<script>
document.getElementById('idxBtn').onclick = async function() {
  document.getElementById('out').innerText = 'Indexing documents...';
  const r = await fetch('/ingest', {method:'POST'});
  const d = await r.json();
  document.getElementById('out').innerText = JSON.stringify(d, null, 2);
};
document.getElementById('askBtn').onclick = async function() {
  const out = document.getElementById('out');
  const NL = String.fromCharCode(10);
  const t0 = Date.now();
  const timer = setInterval(function() {
    out.innerText = 'Thinking... ' + Math.round((Date.now() - t0) / 1000) + 's';
  }, 1000);
  try {
    const q = document.getElementById('q').value;
    const r = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q})
    });
    const text = await r.text();
    clearInterval(timer);
    if (!r.ok) {
      out.innerText = 'Server error ' + r.status + NL + text;
      return;
    }
    const d = JSON.parse(text);
    const src = d.sources.map(function(s) { return '- ' + s.source + ': ' + s.text; }).join(NL);
    out.innerText = 'Answer:' + NL + d.answer + NL + NL + 'Sources:' + NL + src + NL + NL + 'Top score: ' + d.top_score + NL + 'Time: ' + Math.round((Date.now() - t0) / 1000) + 's';
  } catch (e) {
    clearInterval(timer);
    out.innerText = 'Request failed: ' + e;
  }
};
</script>
</body>
</html>"""
