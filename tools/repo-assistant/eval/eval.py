
import yaml, os
from chromadb import Client
from chromadb.config import Settings
import requests

CFG_PATH = os.environ.get("RAG_CONFIG", "rag_config.yaml")
import yaml as y

cfg = y.safe_load(open(CFG_PATH,'r',encoding='utf-8'))

 def embed(q):
    r = requests.post("http://localhost:11434/api/embeddings", json={"model": cfg['models']['embed'], "input": [q]})
    r.raise_for_status()
    return r.json()['data'][0]['embedding']

db = Client(Settings(is_persistent=True, persist_directory="vector_store"))
col = db.get_collection("repo")

cases = yaml.safe_load(open("eval/questions.example.yaml",'r',encoding='utf-8'))

hits = 0
for c in cases:
    e = embed(c['q'])
    res = col.query(query_embeddings=[e], n_results=cfg['retrieval']['top_k'])
    paths = [m['path'] for m in res['metadatas'][0]]
    ok = any(any(exp in p for p in paths) for exp in c['expect_paths'])
    hits += 1 if ok else 0
    print(f"Q: {c['q']}\n hit: {ok} -> {paths[:3]}\n")

print(f"hit@{cfg['retrieval']['top_k']}: {hits}/{len(cases)}")