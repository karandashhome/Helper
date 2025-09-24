# build_index.py
import os, glob, hashlib, json, fnmatch, sys
from typing import Dict, List
import yaml, requests
from rich import print
from rich.progress import Progress

from chromadb import Client
from chromadb.config import Settings

from splitters import language_from_ext, make_chunks

CFG_PATH = os.environ.get("RAG_CONFIG", "rag_config.yaml")

def load_cfg():
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def persist_dir_from_cfg(cfg: dict) -> str:
    storage = cfg.get('storage', {}) or {}
    pd = storage.get('persist_directory') or 'vector_store'
    return pd

def get_embed_model(cfg: dict) -> str:
    retr_models = (cfg.get('retrieval', {}) or {}).get('models', {}) or {}
    return retr_models.get('embed') or cfg.get('models', {}).get('embed') or 'nomic-embed-text'

def _check_ollama_server():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        r.raise_for_status()
        return r.json()
    except Exception:
        print("[red]Ollama не доступна. Запусти: ollama serve[/red]")
        sys.exit(1)

def _ensure_model_available(model: str, tags_json: dict):
    try:
        names = [m.get('name') for m in (tags_json or {}).get('models', tags_json or [])]
    except Exception:
        names = []
    if model not in names:
        print(f"[red]Модель '{model}' не найдена в Ollama. Установи: ollama pull {model}[/red]")
        sys.exit(1)

def should_include(path: str, cfg) -> bool:
    rel = os.path.relpath(path, cfg['index']['repo_root'])
    if rel.startswith('..'):
        return False
    for pat in cfg['index']['exclude_globs']:
        if fnmatch.fnmatch(rel, pat):
            return False
    if os.path.getsize(path) == 0:
        return False
    ext = path.rsplit('.',1)[-1].lower() if '.' in path else ''
    if ext not in cfg['index']['include_exts']:
        return False
    if cfg['index']['include_globs']:
        ok = any(fnmatch.fnmatch(rel, pat) for pat in cfg['index']['include_globs'])
        if not ok:
            return False
    return True

def iter_files(cfg):
    root = cfg['index']['repo_root']
    for path in glob.iglob(os.path.join(root, '**', '*'), recursive=True):
        if not os.path.isfile(path):
            continue
        if should_include(path, cfg):
            yield path

def file_hash(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        while True:
            b = f.read(1024*1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def ollama_embed(texts: List[str], model: str) -> List[List[float]]:
    """Получить эмбеддинги через Ollama, совместимо с разными версиями API.

    Поддерживает ответы вида:
    - { "embedding": [...] } — одиночный
    - { "data": [{"embedding": [...]}, ...] } — батч (openai-стиль)
    - { "embeddings": [[...], ...] } — батч (ollama-стиль)
    """
    out: List[List[float]] = []
    for text in texts:
        r = requests.post("http://localhost:11434/api/embeddings", json={"model": model, "prompt": text})
        r.raise_for_status()
        js = r.json()
        if isinstance(js, dict) and 'embedding' in js:
            out.append(js['embedding'])
        elif isinstance(js, dict) and 'data' in js:
            out.extend([d.get('embedding') for d in js['data'] if 'embedding' in d])
        elif isinstance(js, dict) and 'embeddings' in js:
            out.extend(js['embeddings'])
        else:
            raise RuntimeError(f"Unexpected embeddings response: {js!r}")
    return out

def main():
    cfg = load_cfg()
    persist_dir = persist_dir_from_cfg(cfg)
    tags = _check_ollama_server()
    embed_model = get_embed_model(cfg)
    _ensure_model_available(embed_model, tags)
    os.makedirs(persist_dir, exist_ok=True)

    db = Client(Settings(is_persistent=True, persist_directory=persist_dir))
    col = db.get_or_create_collection("repo")

    meta_path = cfg['index']['hash_meta']
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    meta: Dict[str,str] = {}
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path,'r',encoding='utf-8'))
        except Exception:
            meta = {}

    to_upsert_ids, to_upsert_docs, to_upsert_meta = [], [], []
    changed_files = 0

    with Progress() as progress:
        task = progress.add_task("Индексация файлов", total=None)
        for p in iter_files(cfg):
            h = file_hash(p)
            if meta.get(p) == h:
                continue
            changed_files += 1
            with open(p,'r',encoding='utf-8',errors='ignore') as f:
                txt = f.read()
            lang = language_from_ext(p)
            for ch in make_chunks(txt, p, lang,
                                  target=cfg['chunking']['target_chars'],
                                  min_len=cfg['chunking']['min_chars'],
                                  max_len=cfg['chunking']['max_chars'],
                                  overlap=cfg['chunking']['overlap_chars']):
                uid_raw = f"{ch['path']}:{ch['start_line']}-{ch['end_line']}:{hashlib.md5(ch['text'].encode()).hexdigest()}"
                uid = hashlib.sha1(uid_raw.encode()).hexdigest()
                to_upsert_ids.append(uid)
                to_upsert_docs.append(ch['text'])
                to_upsert_meta.append({
                    'path': ch['path'],
                    'start': ch['start_line'],
                    'end': ch['end_line'],
                    'language': ch['language']
                })
            meta[p] = h
            progress.advance(task)

    if to_upsert_ids:
        print(f"[cyan]Embedding {len(to_upsert_ids)} chunks from {changed_files} changed files…[/cyan]")
        embs = []
        B = 64
        for i in range(0, len(to_upsert_docs), B):
            batch = to_upsert_docs[i:i+B]
            embs.extend(ollama_embed(batch, embed_model))
        col.add(ids=to_upsert_ids, documents=to_upsert_docs, metadatas=to_upsert_meta, embeddings=embs)
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[green]Upserted {len(to_upsert_ids)} chunks into Chroma collection 'repo'.[/green]")
    else:
        print("[yellow]No changes detected. Nothing to embed or upsert.[/yellow]")

if __name__ == '__main__':
    sys.exit(main())