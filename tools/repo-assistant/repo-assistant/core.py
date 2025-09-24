# tools/repo-assistant/repo_assistant/core.py
# Минимальное ядро RAG-функций под MCP.
# Зависит от существующих файлов: rag_config.yaml, splitters.py

from __future__ import annotations
import os, sys, json, fnmatch, glob, hashlib, textwrap
from pathlib import Path
from typing import Dict, List, Tuple

import yaml, requests
from chromadb import Client
from chromadb.config import Settings

# Локальные утилиты
# splitters.py уже есть в твоём проекте — используем его API
try:
    from ..splitters import language_from_ext, make_chunks  # type: ignore
except Exception:
    # если модуль не как пакет, подключаем родительскую папку
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from splitters import language_from_ext, make_chunks  # type: ignore

CFG_PATH = os.environ.get("RAG_CONFIG", str(Path(__file__).resolve().parent.parent / "rag_config.yaml"))

# -------------------------
# Конфиг
# -------------------------

def load_cfg() -> dict:
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def _persist_dir_from_cfg(cfg: dict) -> str:
    storage = cfg.get('storage', {}) or {}
    pd = storage.get('persist_directory') or 'vector_store'
    return str(Path(pd).resolve())

# -------------------------
# Вспомогательные
# -------------------------

def _hash_bytes(b: bytes) -> str:
    h = hashlib.sha256(); h.update(b); return h.hexdigest()

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return ''

def _match_any(path: str, patterns: List[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)

# Ollama embeddings / chat

def ollama_embed(texts: List[str], model: str) -> List[List[float]]:
    """Совместимость с разными форматами ответа Ollama для embeddings."""
    outs: List[List[float]] = []
    for t in texts:
        r = requests.post("http://localhost:11434/api/embeddings", json={"model": model, "prompt": t})
        r.raise_for_status()
        js = r.json()
        if isinstance(js, dict) and 'embedding' in js:
            outs.append(js['embedding'])
        elif isinstance(js, dict) and 'data' in js:
            outs.extend([d.get('embedding') for d in js['data'] if 'embedding' in d])
        elif isinstance(js, dict) and 'embeddings' in js:
            outs.extend(js['embeddings'])
        else:
            raise RuntimeError(f"Unexpected embeddings response: {js!r}")
    return outs

def ollama_chat(prompt: str, model: str, num_ctx: int, temperature: float) -> str:
    r = requests.post("http://localhost:11434/api/chat", json={
        "model": model,
        "options": {"num_ctx": num_ctx, "temperature": temperature},
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    })
    r.raise_for_status()
    data = r.json()
    # Совместимость с разными форматами ответов Ollama
    if isinstance(data, dict) and 'message' in data and isinstance(data['message'], dict):
        return data['message'].get('content', '')
    if isinstance(data, dict) and 'response' in data:
        return data['response']
    return str(data)

# -------------------------
# Публичное API ядра
# -------------------------

def index_repo(root: str, cfg_path: str | None = None) -> Dict:
    """
    Строит/обновляет Chroma-коллекцию 'repo' и файл метаданных хэшей.
    Возвращает краткий отчёт.
    """
    global CFG_PATH
    if cfg_path:
        CFG_PATH = cfg_path
    cfg = load_cfg()

    idx = cfg.get('index', {})
    repo_root = Path(root).resolve()

    include_exts = set(str(e).lstrip('.') for e in idx.get('include_exts', []))
    include_globs = idx.get('include_globs', [])
    exclude_globs = idx.get('exclude_globs', [])
    max_file_mb = float(idx.get('max_file_mb', 2))
    meta_path = Path(idx.get('hash_meta', 'vector_store/meta.json'))
    chunking = cfg.get('chunking', {})

    # Подготовка списка файлов
    candidates: List[Path] = []
    if include_globs:
        for pat in include_globs:
            for p in repo_root.glob(pat):
                if p.is_file():
                    candidates.append(p)
                else:
                    candidates.extend(list(p.rglob('*')))
    else:
        candidates = list(repo_root.rglob('*'))

    files: List[Path] = []
    for p in candidates:
        if not p.is_file():
            continue
        rel = str(p.relative_to(repo_root))
        if exclude_globs and _match_any(rel, exclude_globs):
            continue
        if include_exts and p.suffix.lstrip('.').lower() not in include_exts:
            continue
        files.append(p)

    files = sorted(set(files))

    # Загрузка/инициализация метаданных хэшей
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    else:
        meta = {"files": {}, "chunks": {}}

    # Инициализация Chroma
    persist_dir = _persist_dir_from_cfg(cfg)
    db = Client(Settings(is_persistent=True, persist_directory=persist_dir))
    try:
        col = db.get_collection('repo')
    except Exception:
        col = db.get_or_create_collection('repo')

    to_upsert_ids: List[str] = []
    to_upsert_docs: List[str] = []
    to_upsert_meta: List[dict] = []

    # Проход по файлам → чанки
    total_chunks = 0
    changed_files = 0

    for path in files:
        rel = str(path.relative_to(repo_root))
        text = _read_text(path)
        size_mb = (len(text.encode('utf-8')) / (1024*1024)) if text else 0

        file_hash = _hash_bytes(text.encode('utf-8')) if text else ''
        prev_hash = meta.get('files', {}).get(rel)
        if prev_hash == file_hash:
            continue  # файл не изменился, пропускаем

        changed_files += 1
        lang = language_from_ext(path.suffix.lstrip('.').lower())

        # Генерация чанков (см. API в splitters.make_chunks)
        chunks_dicts = list(make_chunks(
            text,
            rel,
            lang,
            target=int(chunking.get('target_chars', 1200)),
            min_len=int(chunking.get('min_chars', 600)),
            max_len=int(chunking.get('max_chars', 2000)),
            overlap=int(chunking.get('overlap_chars', 150)),
        ))

        for ch in chunks_dicts:
            start, end, chunk_text = ch['start_line'], ch['end_line'], ch['text']
            cid_raw = f"{rel}:{start}-{end}:{_hash_bytes(chunk_text.encode('utf-8'))[:8]}"
            cid = _hash_bytes(cid_raw.encode('utf-8'))
            to_upsert_ids.append(cid)
            to_upsert_docs.append(chunk_text)
            to_upsert_meta.append({
                'path': rel,
                'start': start,
                'end': end,
                'language': lang,
            })
            meta.setdefault('chunks', {})[cid] = {
                'path': rel, 'start': start, 'end': end, 'language': lang
            }
            total_chunks += 1

        # Сохраняем хэш файла
        meta.setdefault('files', {})[rel] = file_hash

    # Апсерт только если есть новые/изменённые чанки
    upserted = 0
    if to_upsert_ids:
        embed_model = (
            (cfg.get('retrieval', {}) or {}).get('models', {}) and (cfg.get('retrieval', {}) or {}).get('models', {}).get('embed')
        ) or cfg.get('models', {}).get('embed') or 'nomic-embed-text'
        # батчим эмбеддинги
        embs: List[List[float]] = []
        B = 64
        for i in range(0, len(to_upsert_docs), B):
            batch = to_upsert_docs[i:i+B]
            embs.extend(ollama_embed(batch, embed_model))
        col.add(ids=to_upsert_ids, documents=to_upsert_docs, metadatas=to_upsert_meta, embeddings=embs)
        db.persist()
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        upserted = len(to_upsert_ids)

    return {
        'indexed_files': len(files),
        'changed_files': changed_files,
        'upserted_chunks': upserted,
        'collection': 'repo',
    }


def search_repo(query: str, top_k: int = 6, cfg_path: str | None = None) -> List[dict]:
    global CFG_PATH
    if cfg_path:
        CFG_PATH = cfg_path
    cfg = load_cfg()

    persist_dir = _persist_dir_from_cfg(cfg)
    db = Client(Settings(is_persistent=True, persist_directory=persist_dir))
    col = db.get_collection('repo')

    embed_model = (
        (cfg.get('retrieval', {}) or {}).get('models', {}) and (cfg.get('retrieval', {}) or {}).get('models', {}).get('embed')
    ) or cfg.get('models', {}).get('embed') or 'nomic-embed-text'
    q_emb = ollama_embed([query], embed_model)[0]

    n = int(top_k or cfg.get('retrieval', {}).get('top_k', 6))
    res = col.query(query_embeddings=[q_emb], n_results=n)

    hits = []
    for i in range(len(res['ids'][0])):
        hits.append({
            'id': res['ids'][0][i],
            'doc': res['documents'][0][i],
            'meta': res['metadatas'][0][i]
        })
    return hits


def _build_prompt(q: str, ctxs: List[dict]) -> str:
    ctx_strs = []
    for c in ctxs:
        m = c['meta']
        header = f"{m['path']}:{m['start']+1}-{m['end']+1}"
        ctx_strs.append(f"### {header}\n{c['doc']}")
    ctx_block = "\n\n".join(ctx_strs)
    policy = (
        "Ты — ассистент по тестовой документации и сценариям (CSV + Gherkin). "
        "Отвечай коротко и по делу, строго на русском, основываясь только на контексте.\n\n"
        "Правила:\n"
        "1) Отвечай ТОЛЬКО по фактам из контекста. Если данных не хватает — явно скажи, что в контексте это не найдено, и укажи, какой файл/строки открыть.\n"
        "2) Если указан идентификатор теста (семь цифр), фокусируйся на context/tests/<id>.md и паре CSV/feature.\n"
        "3) Для подсчётов (шаги, SQL, топики) — сначала посчитай, потом дай число и список. PRE — предусловия; MAIN — основная часть.\n"
        "4) Форматируй: SQL — блоками кода; топики — списком; поля — списком.\n"
        "5) Всегда добавляй 'Основание' со ссылками вида /…/context/tests/<id>.md:строки-строки.\n"
        "6) Не выдумывай; при расхождениях CSV vs feature — укажи.\n"
        "7) При неоднозначности — коротко уточни вопрос."
    )
    return f"{policy}\n\n[КОНТЕКСТ]\n{ctx_block}\n\n[ВОПРОС]\n{q}"


def answer(query: str, top_k: int = 6, cfg_path: str | None = None) -> Dict:
    global CFG_PATH
    if cfg_path:
        CFG_PATH = cfg_path
    cfg = load_cfg()

    ctxs = search_repo(query, top_k=top_k, cfg_path=CFG_PATH)

    prompt = _build_prompt(query, ctxs)

    chat_model = cfg.get('models', {}).get('chat', 'llama3.1:8b-instruct')
    num_ctx = int(cfg.get('models', {}).get('num_ctx', 8192))
    temperature = float(cfg.get('models', {}).get('temperature', 0.2))

    text = ollama_chat(prompt, chat_model, num_ctx, temperature)

    return {
        'answer': text,
        'chunks': [
            {
                'path': c['meta']['path'],
                'start': c['meta']['start'],
                'end': c['meta']['end'],
                'id': c['id'],
            } for c in ctxs
        ]
    }