Ди — RAG‑ассистент по коду: пошаговый гайд (Mac M1 + Ollama)

Цель: локальный помощник по большому репозиторию. Индексирует код/доки, отвечает на вопросы, ссылается на файлы/строки, может предлагать правки. Работает на одном Mac с M1 через Ollama.

⸻

Что ты получишь
	•	Готовую структуру проекта repo-assistant/ (может жить внутри твоего основного репо «Ди» в папке tools/repo-assistant/).
	•	Скрипт индексации (умная нарезка + эмбеддинги через Ollama).
	•	Скрипт вопросов/ответов (топ‑K поиск → промпт → ответ от локальной модели Ollama).
	•	Конфиг, чек‑листы, eval‑скелет и рабочий Git‑ритуал.

⸻

Требования
	•	Mac с M1 (8–16 GB RAM подойдёт).
	•	Homebrew и Python 3.10+.
	•	GitHub/или другой git‑remote (по желанию).

Проверка версий:

python3 --version
brew --version || echo "(если нет brew — см. ниже)"

Установка Homebrew (если нет):

/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

Установка Ollama:

brew install ollama
ollama serve   # запустить сервис (можно в отдельном терминале)

Скачиваем модели:

ollama pull llama3.1:8b-instruct
ollama pull nomic-embed-text


⸻

Шаг 0 — Создаём скелет проекта

Рекомендуемый путь: внутри твоего основного репозитория «Ди» завести подпапку tools/repo-assistant/.

# в корне твоего основного репо
mkdir -p tools/repo-assistant/{scripts,vector_store,logs,eval}
cd tools/repo-assistant

# python venv
python3 -m venv .venv
source .venv/bin/activate

# файлы
touch README.md PROGRESS.md requirements.txt rag_config.yaml \
      build_index.py ask.py splitters.py eval/eval.py eval/questions.example.yaml \
      scripts/rag .gitignore

.gitignore (минимум):

# Python
.venv/
__pycache__/
*.pyc

# Project
vector_store/
logs/
.env
.DS_Store

requirements.txt (пинованные версии для стабильного API):

chromadb==0.4.24
faiss-cpu==1.7.4
pyyaml==6.0.1
rich==13.7.1
requests==2.32.3
tiktoken==0.7.0

Устанавливаем зависимости:

pip install -r requirements.txt


⸻

Шаг 1 — Конфигурация

rag_config.yaml — единая точка правды.

# rag_config.yaml
# Пути и маски — подправь под свой проект «Ди»
index:
  repo_root: "../../"           # путь до корня твоего большого проекта
  include_exts: [py, ts, tsx, js, jsx, go, rs, java, kt, cs, cpp, c, h, sql, md, markdown, yml, yaml, json]
  include_globs:
    - "src/**"
    - "app/**"
    - "packages/**"
    - "docs/**"
  exclude_globs:
    - ".git/**"
    - "**/node_modules/**"
    - "**/dist/**"
    - "**/build/**"
    - "**/__pycache__/**"
    - "**/.venv/**"
    - "**/.env"
    - "**/*.min.*"
    - "**/*.lock"
  max_file_mb: 2            # крупные файлы сильнее дробим
  hash_meta: "vector_store/meta.json"

chunking:
  target_chars: 1200
  min_chars: 600
  max_chars: 2000
  overlap_chars: 150

retrieval:
  top_k: 6

models:
  embed: "nomic-embed-text"
  chat:  "llama3.1:8b-instruct"
  num_ctx: 8192
  temperature: 0.2

PROGRESS.md — чек‑лист (обновляй по мере движения):

- [ ] 0. Окружение и модели Ollama
- [ ] 1. Индексация «в лоб»
- [ ] 2. Базовый Q&A (RAG)
- [ ] 3. Умный сплиттер подключён
- [ ] 4. Инкрементальная индексация
- [ ] 5. Тюнинг качества (k, размеры, игноры)
- [ ] 6. Мини‑eval
- [ ] 7. Git‑хуки/CLI удобства


⸻

Шаг 2 — Сплиттер (умная нарезка)

splitters.py — простые, но работающие эвристики (Python/TS/JS/MD) + фоллбек по длине.

# splitters.py
import re
from typing import List, Tuple

DEFAULT_TARGET = 1200
MIN_CHUNK = 600
MAX_CHUNK = 2000
OVERLAP = 150

PY_DEF_RE = re.compile(r'^(class|def)\s+[A-Za-z_][A-Za-z0-9_]*', re.M)
TS_FUNC_RE = re.compile(r'^(export\s+)?(async\s+)?(function\s+[A-Za-z_][A-Za-z0-9_]*|class\s+[A-Za-z_][A-Za-z0-9_]*|const\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*\()', re.M)
MD_H_RE = re.compile(r'^(#{1,3})\s+\S+', re.M)

EXT2LANG = {
    'py':'python','ts':'ts','tsx':'ts','js':'js','jsx':'js',
    'go':'go','java':'java','kt':'kt','cs':'cs','rs':'rs',
    'c':'c','h':'c','cpp':'cpp','hpp':'cpp','cc':'cpp',
    'sql':'sql','md':'md','markdown':'md','yml':'yaml','yaml':'yaml','json':'json'
}

def language_from_ext(path: str) -> str:
    ext = path.lower().rsplit('.', 1)[-1] if '.' in path else ''
    return EXT2LANG.get(ext, 'other')

def _blocks_from_matches(text: str, lines: List[str], rx) -> List[Tuple[int,int]]:
    idxs = [m.start() for m in rx.finditer(text)]
    if not idxs:
        return []
    # pos->line
    pos = 0
    pos2line = []
    for i, ln in enumerate(lines):
        pos2line.append((pos, i))
        pos += len(ln) + 1
    def p2l(p):
        last = 0
        for pp, li in pos2line:
            if pp <= p: last = li
            else: break
        return last
    starts = sorted(set(p2l(p) for p in idxs))
    out = []
    for i, s in enumerate(starts):
        e = (starts[i+1]-1) if i+1 < len(starts) else len(lines)-1
        out.append((s, e))
    return out

def find_blocks(text: str, lang: str) -> List[Tuple[int,int]]:
    lines = text.splitlines()
    if lang == 'python':
        b = _blocks_from_matches(text, lines, PY_DEF_RE)
    elif lang in ('ts','js'):
        b = _blocks_from_matches(text, lines, TS_FUNC_RE)
    elif lang == 'md':
        b = _blocks_from_matches(text, lines, MD_H_RE)
    else:
        b = []
    return b or [(0, len(lines)-1)]

def slice_by_length(lines: List[str], s: int, e: int,
                    target=DEFAULT_TARGET, min_len=MIN_CHUNK, max_len=MAX_CHUNK, overlap=OVERLAP):
    text = "\n".join(lines[s:e+1])
    if len(text) <= max_len:
        yield (s, e)
        return
    # мягкие точки: пустая строка, return, закрывающая скобка на линии
    soft = [m.start() for m in re.finditer(r'\n\s*\n|return\b|^\s*}\s*$', text, flags=re.M)]
    soft = [0] + soft + [len(text)]
    i = 0
    while i < len(soft)-1:
        j = i + 1
        while j < len(soft) and (soft[j]-soft[i]) < target:
            j += 1
        if j >= len(soft):
            j = len(soft)-1
        pre_lines = text[:soft[i]].count("\n")
        sub_lines = text[soft[i]:soft[j]].count("\n")
        ns = s + pre_lines
        ne = ns + sub_lines
        # overlap по линиям назад
        if ns > s:
            back = 3  # ~несколько строк перекрытия
            ns = max(s, ns - back)
        yield (ns, ne)
        i = j

def make_chunks(text: str, path: str, lang: str,
                target=DEFAULT_TARGET, min_len=MIN_CHUNK, max_len=MAX_CHUNK, overlap=OVERLAP):
    lines = text.splitlines()
    for (s, e) in find_blocks(text, lang):
        for (ns, ne) in slice_by_length(lines, s, e, target, min_len, max_len, overlap):
            chunk = "\n".join(lines[ns:ne+1])
            yield {
                "path": path,
                "language": lang,
                "start_line": ns,
                "end_line": ne,
                "text": chunk,
            }


⸻

Шаг 3 — Индексация (с эмбеддингами через Ollama)

build_index.py

# build_index.py
import os, glob, hashlib, json, fnmatch, sys
from typing import Dict, List
import yaml, requests
from rich import print

from chromadb import Client
from chromadb.config import Settings

from splitters import language_from_ext, make_chunks

CFG_PATH = os.environ.get("RAG_CONFIG", "rag_config.yaml")

def load_cfg():
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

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
    r = requests.post("http://localhost:11434/api/embeddings", json={"model": model, "input": texts})
    r.raise_for_status()
    return [d['embedding'] for d in r.json()['data']]

def main():
    cfg = load_cfg()
    os.makedirs('vector_store', exist_ok=True)

    db = Client(Settings(is_persistent=True, persist_directory="vector_store"))
    col = db.get_or_create_collection("repo")

    meta_path = cfg['index']['hash_meta']
    meta: Dict[str,str] = {}
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path,'r',encoding='utf-8'))
        except Exception:
            meta = {}

    to_upsert_ids, to_upsert_docs, to_upsert_meta = [], [], []
    changed_files = 0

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

    if to_upsert_ids:
        print(f"[cyan]Embedding {len(to_upsert_ids)} chunks from {changed_files} changed files…[/cyan]")
        embs = []
        B = 64
        for i in range(0, len(to_upsert_docs), B):
            batch = to_upsert_docs[i:i+B]
            embs.extend(ollama_embed(batch, cfg['models']['embed']))
        col.upsert(ids=to_upsert_ids, documents=to_upsert_docs, metadatas=to_upsert_meta, embeddings=embs)
        db.persist()
        json.dump(meta, open(meta_path,'w',encoding='utf-8'))
        print(f"[green]Indexed {len(to_upsert_ids)} chunks.\nPersisted to vector_store/[/green]")
    else:
        print("[yellow]No changes. Index is up to date.[/yellow]")

if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("[red]Ollama is not running. Start it with: ollama serve[/red]")
        sys.exit(1)


⸻

Шаг 4 — Q&A (поиск → промпт → ответ)

ask.py

# ask.py
import os, textwrap
import yaml, requests
from rich import print
from chromadb import Client
from chromadb.config import Settings

CFG_PATH = os.environ.get("RAG_CONFIG", "rag_config.yaml")

def load_cfg():
    with open(CFG_PATH,'r',encoding='utf-8') as f:
        return yaml.safe_load(f)

def ollama_embed(texts, model):
    r = requests.post("http://localhost:11434/api/embeddings", json={"model": model, "input": texts})
    r.raise_for_status()
    return [d['embedding'] for d in r.json()['data']]

def ollama_chat(prompt: str, model: str, num_ctx: int, temperature: float) -> str:
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": model,
        "prompt": prompt,
        "options": {"num_ctx": num_ctx, "temperature": temperature},
        "stream": False
    })
    r.raise_for_status()
    return r.json()['response']

def build_prompt(question: str, contexts):
    header = (
        "Ты помощник по коду проекта. Отвечай кратко и по делу. "
        "Если ответа нет в контексте — прямо скажи это и предложи где посмотреть.\n"
        "Когда предлагаешь правки — давай минимальный дифф."
    )
    ctx = "\n\n".join(
        f"[{i+1}] {c['meta']['path']}:{c['meta']['start']+1}-{c['meta']['end']+1}\n{c['doc']}"
        for i, c in enumerate(contexts)
    )
    return f"{header}\n\nВопрос: {question}\n\nКонтекст:\n{ctx}\n\nОтвет:"

def main():
    cfg = load_cfg()
    q = os.environ.get("Q") or input("Вопрос: ")

    db = Client(Settings(is_persistent=True, persist_directory="vector_store"))
    col = db.get_collection("repo")

    q_emb = ollama_embed([q], cfg['models']['embed'])[0]
    res = col.query(query_embeddings=[q_emb], n_results=cfg['retrieval']['top_k'])

    ctxs = []
    for i in range(len(res['ids'][0])):
        ctxs.append({
            'id': res['ids'][0][i],
            'doc': res['documents'][0][i],
            'meta': res['metadatas'][0][i]
        })

    prompt = build_prompt(q, ctxs)
    answer = ollama_chat(prompt, cfg['models']['chat'], cfg['models']['num_ctx'], cfg['models']['temperature'])

    print("\n[bold]=== CONTEXT ===[/bold]")
    for c in ctxs:
        print(f"- {c['meta']['path']}:{c['meta']['start']+1}-{c['meta']['end']+1}")
    print("\n[bold]=== ANSWER ===[/bold]\n")
    print(textwrap.fill(answer, 100))

if __name__ == '__main__':
    main()


⸻

Шаг 5 — CLI‑обёртка

scripts/rag (сделаем удобные команды):

#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
export RAG_CONFIG="${HERE}/rag_config.yaml"

cmd=${1:-help}
shift || true

case "$cmd" in
  index)
    source "${HERE}/.venv/bin/activate" && python "${HERE}/build_index.py" ;;
  ask)
    Q="$*" source "${HERE}/.venv/bin/activate" && python "${HERE}/ask.py" ;;
  help|*)
    echo "Usage: scripts/rag index | scripts/rag ask \"вопрос\"" ;;
 esac

Сделать исполняемым:

chmod +x scripts/rag


⸻

Шаг 6 — Первый прогон

# из tools/repo-assistant
source .venv/bin/activate
./scripts/rag index
./scripts/rag ask "Где инициализируется подключение к БД и как добавить ретраи?"

Ожидаешь список контекстов (пути/строки) и осмысленный ответ.

⸻

Шаг 7 — Git: «не путаться»

Инициализация (если это отдельный репозиторий):

git init
git checkout -b main

git add .
git commit -m "feat: scaffold repo-assistant with RAG MVP"
# добавь origin при желании
# git remote add origin git@github.com:<you>/repo-assistant.git
# git push -u origin main

Работа по шагам (ветка на шаг):

git checkout -b feat/indexing
# правки …
git add -A && git commit -m "feat(index): initial indexer with Ollama embeddings"
git checkout main && git merge --no-ff feat/indexing -m "merge: indexing"

Теги для «контрольных точек» (по желанию):

git tag v0.1-mvp && git push --tags


⸻

Шаг 8 — Импорт кода из «Ди» (zip/папка)

Если в другом чате у тебя есть заготовки оболочки нейросети:
	1.	Скопируй или распакуй в tools/di-shell/:

mkdir -p ../di-shell
unzip /путь/к/zip -d ../di-shell   # или просто скопируй папку

	2.	Если хочешь индексировать и эти файлы — добавь путь в rag_config.yaml (например, include_globs: ["src/**", "tools/di-shell/**", …]).
	3.	Перезапусти индексатор: ./scripts/rag index.

Ничего «магического»: это просто ещё одна папка с кодом, которую мы включаем в индекс. Если там есть README/ADR — это даже плюс.

⸻

Шаг 9 — Мини‑eval (чтобы видеть прогресс)

eval/questions.example.yaml:

- q: "Где создаётся HTTP‑клиент?"
  expect_paths: ["src/http/client.py", "packages/core/http.ts"]
- q: "Как добавить новый эндпоинт /health?"
  expect_paths: ["src/api/routes.py", "src/api/health.py"]

eval/eval.py (очень простой hit@k):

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

Запуск:

python eval/eval.py


⸻

Тюнинг и советы
	•	Размер кусочков: начни с 1200/150 (target/overlap). Если ответы «мыльные» — мельче (1000). Если не хватает связности — крупнее (1500).
	•	top_k: 4–8. Слишком большой k добавляет шум.
	•	Project profile: добавь project_profile.md (версии, структура, гайды) и включи в индекс — качество заметно растёт.
	•	Осторожно с секретами: добавляй .env, ключи и приватные конфиги в exclude_globs.
	•	Производительность M1: если памяти мало — снизь models.num_ctx до 4096 и/или выбери 7B модель.

⸻

Частые ошибки
	•	ConnectionError к Ollama → запусти ollama serve в отдельном окне.
	•	ModuleNotFoundError на Chroma → активируй venv: source .venv/bin/activate.
	•	Индекс не обновляется → удали vector_store/ и meta.json, запусти индексацию заново.
	•	Ответы «уверенные, но не по теме» → уменьши top_k, поправь игноры, убедись что repo_root верный.

⸻

Дальше по желанию
	•	Более точный сплиттер (tree-sitter/AST).
	•	Ссылки, открывающие IDE: печатай repo://path#Lstart-Lend → маленький скрипт, который вызывает code -g path:line (VSCode) или pycharm://.
	•	Инструменты (advanced): дать модели функции «прочитай файл X», «запусти тесты», «построй call‑graph». Это уже следующий этап.

⸻

Быстрый чек‑лист запуска (сводка)

cd tools/repo-assistant
source .venv/bin/activate
ollama serve &                      # если не работает демоном
ollama pull llama3.1:8b-instruct
ollama pull nomic-embed-text
pip install -r requirements.txt
./scripts/rag index
./scripts/rag ask "как добавить новый обработчик ошибок?"

Готово — у тебя есть MVP. Дальше двигаемся по чек‑листу в PROGRESS.md.