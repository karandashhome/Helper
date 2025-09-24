# ask.py
import os, textwrap, re, csv
from pathlib import Path
import yaml, requests
from rich import print
from rich.console import Console
from rich.table import Table
from chromadb import Client
from chromadb.config import Settings

CFG_PATH = os.environ.get("RAG_CONFIG", "rag_config.yaml")

def load_cfg():
    with open(CFG_PATH,'r',encoding='utf-8') as f:
        return yaml.safe_load(f)

def _check_ollama_server():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        r.raise_for_status()
        return r.json()
    except Exception:
        print("[red]Ollama не доступна. Запусти: ollama serve[/red]")
        raise SystemExit(1)

def ollama_embed(texts, model):
    outs = []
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

def ollama_chat(prompt: str, model: str, num_ctx: int, temperature: float, num_predict: int | None = None) -> str:
    # Унификация с core.py: используем /api/chat и приводим ответ к строке
    opts = {"num_ctx": num_ctx, "temperature": temperature}
    if num_predict is not None:
        opts["num_predict"] = int(num_predict)
    r = requests.post("http://localhost:11434/api/chat", json={
        "model": model,
        "options": opts,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    })
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict) and 'message' in data and isinstance(data['message'], dict):
        return data['message'].get('content', '')
    if isinstance(data, dict) and 'response' in data:
        return data['response']
    return str(data)

def build_prompt(question: str, contexts):
    policy = (
        "Ты — ассистент по тестовой документации и сценариям (CSV + Gherkin). "
        "Отвечай полно и по делу, строго на русском, основываясь только на контексте.\n\n"
        "Правила:\n"
        "1) Отвечай ТОЛЬКО по фактам из контекста. Если данных не хватает — явно скажи, что в контексте это не найдено, и укажи, какой файл/строки стоит открыть.\n"
        "2) Если в вопросе указан идентификатор теста (семь цифр), фокусируйся на файле context/tests/<id>.md и связанных данных из пары CSV/feature.\n"
        "3) Если вопрос про подсчет (кол-во шагов, SQL, топики) — сначала посчитай, затем дай число и список. PRE — предусловия (CSV [PRE], feature Предыстория), MAIN — основная часть.\n"
        "4) Структурируй: SQL — ПОЛНОСТЬЮ блоками кода; топики — списком; поля — списком.\n"
        "5) Всегда добавляй раздел 'Основание' со ссылками вида /…/context/tests/<id>.md:строки-строки.\n"
        "6) Не выдумывай. При расхождениях CSV vs feature — укажи.\n"
        "7) При неоднозначности — кратко уточни формулировку (1–2 предложения).\n\n"
        "Формат ответа: сначала 1–3 предложения-вывода; далее нужные списки/блоки; затем 'Основание'."
    )
    ctx = "\n\n".join(
        f"[{i+1}] {c['meta']['path']}:{c['meta']['start']+1}-{c['meta']['end']+1}\n{c['doc']}"
        for i, c in enumerate(contexts)
    )
    return f"{policy}\n\nВопрос: {question}\n\nКонтекст:\n{ctx}\n\nОтвет:"


def _extract_test_id(q: str) -> str | None:
    m = re.search(r"\b(\d{7})\b", q)
    return m.group(1) if m else None


def _count_steps_from_csv(repo_root: str, test_id: str) -> int | None:
    csv_path = Path(repo_root) / "makeContext" / "meta" / f"{test_id}.csv"
    if not csv_path.exists():
        return None


def _load_csv_rows(repo_root: str, test_id: str) -> list[dict] | None:
    csv_path = Path(repo_root) / "makeContext" / "meta" / f"{test_id}.csv"
    if not csv_path.exists():
        return None
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f, delimiter=';', quotechar='"')
        for r in reader:
            rows.append(r)
    return rows


def _read_feature(repo_root: str, test_id: str) -> str | None:
    p = Path(repo_root) / "makeContext" / "receive-and-process" / f"{test_id}.feature"
    if not p.exists():
        return None
    try:
        return p.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        return None


SQL_RX = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE)\b[\s\S]*?;?\s*$", re.I | re.M)


def _extract_sql_from_csv(rows: list[dict]) -> list[str]:
    out: list[str] = []
    fields = [
        'Test Script (Step-by-Step) - Step',
        'Test Script (Step-by-Step) - Test Data',
        'Test Script (Step-by-Step) - Expected Result',
    ]
    for r in rows:
        for k in fields:
            v = (r.get(k) or '').strip()
            if not v:
                continue
            # Грубый поиск SQL
            for m in SQL_RX.finditer(v):
                sql = m.group(0).strip()
                if sql and sql not in out:
                    out.append(sql)
    return out


def _extract_sql_from_feature(text: str | None) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    # Блоки в тройных кавычках
    for m in re.finditer(r'"""\n([\s\S]*?)\n"""', text):
        block = m.group(1)
        if re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", block, re.I):
            sql = block.strip()
            if sql and sql not in out:
                out.append(sql)
    return out


def _extract_kafka_topics_from_feature(text: str | None) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    # Ищем упоминания топиков и имён сообщений в кавычках
    for line in text.splitlines():
        if 'топик' in line.lower() or 'топика' in line.lower() or 'топик' in line:
            for m in re.finditer(r"'([^'\s]+)'", line):
                cand = m.group(1)
                if re.match(r"^[A-Z0-9_.:-]{3,}$", cand) and cand not in out:
                    out.append(cand)
    return out


def _extract_kafka_topics_from_csv(rows: list[dict]) -> list[str]:
    out: list[str] = []
    fields = [
        'Test Script (Step-by-Step) - Step',
        'Test Script (Step-by-Step) - Test Data',
        'Test Script (Step-by-Step) - Expected Result',
    ]
    for r in rows:
        for k in fields:
            v = (r.get(k) or '')
            if not v:
                continue
            if 'топик' in v.lower():
                for m in re.finditer(r"'([^'\s]+)'", v):
                    cand = m.group(1)
                    if re.match(r"^[A-Z0-9_.:-]{3,}$", cand) and cand not in out:
                        out.append(cand)
    return out


def _filter_steps(rows: list[dict], kind: str) -> list[str]:
    out: list[str] = []
    for r in rows:
        step = (r.get('Test Script (Step-by-Step) - Step') or '').strip()
        if not step:
            continue
        is_pre = step.startswith('[PRE')
        is_main = step.startswith('[MAIN') or step.startswith('[MAIN')
        if kind == 'pre' and is_pre:
            out.append(step)
        elif kind == 'main' and is_main:
            out.append(step)
    return out
    try:
        with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f, delimiter=';', quotechar='"')
            cnt = 0
            for row in reader:
                step = (row.get('Test Script (Step-by-Step) - Step') or '').strip()
                if not step:
                    continue
                if set(step) == {'-'}:
                    continue
                cnt += 1
            return cnt
    except Exception:
        return None


def _read_md(repo_root: str, test_id: str) -> tuple[str | None, str | None]:
    """
    Возвращает кортеж (полный_путь, текст) для context/tests/<id>.md, если существует.
    """
    p = Path(repo_root) / "context" / "tests" / f"{test_id}.md"
    if not p.exists():
        return (None, None)
    try:
        return (str(p), p.read_text(encoding='utf-8', errors='ignore'))
    except Exception:
        return (str(p), None)


def _extract_sql_from_md_with_spans(md_text: str | None) -> list[dict]:
    """
    Ищет непомеченные SQL-последовательности в Markdown по признаку начала строки с SELECT/INSERT/UPDATE/DELETE
    и собирает до пустой строки или окончания блока. Возвращает список {sql, start, end} (0-based индексы строк).
    """
    if not md_text:
        return []
    lines = md_text.splitlines()
    out: list[dict] = []
    i = 0
    start_rx = re.compile(r"^\s*(SELECT|INSERT|UPDATE|DELETE)\b", re.I)
    while i < len(lines):
        line = lines[i]
        if start_rx.search(line):
            s = i
            j = i
            # тянем до первой пустой строки или конца
            while j + 1 < len(lines):
                nxt = lines[j + 1]
                if not nxt.strip():
                    break
                # простая эвристика: пока продолжается SQL-конструкция
                if re.match(r"^\s*(FROM|WHERE|AND|OR|JOIN|LEFT|RIGHT|INNER|OUTER|GROUP|ORDER|LIMIT|OFFSET|UNION|,|\w+\.)", nxt, re.I) or not start_rx.search(nxt):
                    j += 1
                    continue
                else:
                    break
            chunk = "\n".join(lines[s:j + 1]).strip()
            if chunk:
                out.append({"sql": chunk, "start": s, "end": j})
            i = j + 1
            continue
        i += 1
    return out

def main():
    cfg = load_cfg()
    tags = _check_ollama_server()
    q = os.environ.get("Q") or input("Вопрос: ")

    # Спец-хендлер: подсчёт шагов из CSV
    test_id = _extract_test_id(q)
    if test_id and re.search(r"сколько\s+шагов", q, flags=re.I):
        repo_root = cfg['index']['repo_root']
        n = _count_steps_from_csv(repo_root, test_id)
        if n is not None:
            from rich import print as rprint
            rprint(f"[bold]ANSWER[/bold]\n\nВ тесте {test_id}: {n} шаг(ов) по данным CSV.")
            raise SystemExit(0)

    # Спец-хендлер: SQL из CSV+feature+MD
    if test_id and re.search(r"\b(sql|запрос|select|insert|update|delete)\b", q, flags=re.I):
        repo_root = cfg['index']['repo_root']
        rows = _load_csv_rows(repo_root, test_id) or []
        feat = _read_feature(repo_root, test_id)
        md_path, md_text = _read_md(repo_root, test_id)
        md_sql_spans = _extract_sql_from_md_with_spans(md_text)
        # Если в MD есть SQL — считаем их источником истины: выводим только их и в формате CODE REFERENCES
        if md_path and md_sql_spans:
            from rich import print as rprint
            rprint("[bold]ANSWER[/bold]\n")
            md_lines = (md_text or '').splitlines()
            for span in md_sql_spans:
                s1 = span['start'] + 1
                e1 = span['end'] + 1
                snippet = "\n".join(md_lines[span['start']:span['end']+1])
                # CODE REFERENCES блок
                rprint(f"```{s1}:{e1}:{md_path}\n{snippet}\n```")
            raise SystemExit(0)
        # Иначе — берём SQL из CSV/feature
        sql_texts = _extract_sql_from_csv(rows) + _extract_sql_from_feature(feat)
        # дедупликация по тексту, сохраняя порядок
        seen = set()
        dedup_sqls: list[str] = []
        for s in sql_texts:
            if s and s not in seen:
                seen.add(s)
                dedup_sqls.append(s)
        if dedup_sqls:
            from rich import print as rprint
            rprint("[bold]ANSWER[/bold]\n")
            for s in dedup_sqls:
                rprint("```sql\n" + s + "\n```")
            raise SystemExit(0)

    # Спец-хендлер: Kafka-топики
    if test_id and re.search(r"\b(kafka|топик|топики)\b", q, flags=re.I):
        repo_root = cfg['index']['repo_root']
        rows = _load_csv_rows(repo_root, test_id) or []
        feat = _read_feature(repo_root, test_id)
        topics = _extract_kafka_topics_from_csv(rows) + _extract_kafka_topics_from_feature(feat)
        topics = sorted(set(t for t in topics if t))
        if topics:
            from rich import print as rprint
            rprint("[bold]ANSWER[/bold]\n\nТопики:")
            for t in topics:
                rprint(f"- {t}")
            raise SystemExit(0)

    # Спец-хендлер: PRE/MAIN шаги
    if test_id and re.search(r"\b(pre|предуслов|main|основн)\b", q, flags=re.I):
        repo_root = cfg['index']['repo_root']
        rows = _load_csv_rows(repo_root, test_id) or []
        kind = 'pre' if re.search(r"pre|предуслов", q, flags=re.I) else 'main'
        steps = _filter_steps(rows, kind)
        if steps:
            from rich import print as rprint
            rprint(f"[bold]ANSWER[/bold]\n\nШаги {kind.upper()} ({len(steps)}):")
            for s in steps:
                rprint(f"- {s}")
            raise SystemExit(0)

    persist_dir = (cfg.get('storage', {}) or {}).get('persist_directory') or 'vector_store'
    db = Client(Settings(is_persistent=True, persist_directory=persist_dir))
    try:
        col = db.get_collection("repo")
    except Exception:
        print("[yellow]Коллекция 'repo' не найдена. Сначала запусти индексацию: ./scripts/rag index[/yellow]")
        raise SystemExit(1)

    embed_model = (
        (cfg.get('retrieval', {}) or {}).get('models', {}) and (cfg.get('retrieval', {}) or {}).get('models', {}).get('embed')
    ) or cfg.get('models', {}).get('embed')
    q_emb = ollama_embed([q], embed_model)[0]
    where = None
    # Если есть ID теста — ограничиваем поиск на конкретный файл контекста
    if test_id:
        repo_root = cfg['index']['repo_root']
        path = str(Path(repo_root) / "context" / "tests" / f"{test_id}.md")
        where = {"path": {"$eq": path}}
    res = col.query(query_embeddings=[q_emb], n_results=cfg['retrieval']['top_k'], where=where)

    ctxs = []
    for i in range(len(res['ids'][0])):
        ctxs.append({
            'id': res['ids'][0][i],
            'doc': res['documents'][0][i],
            'meta': res['metadatas'][0][i]
        })

    prompt = build_prompt(q, ctxs)
    answer = ollama_chat(
        prompt,
        cfg['models']['chat'],
        cfg['models']['num_ctx'],
        cfg['models']['temperature'],
        cfg['models'].get('num_predict')
    )

    console = Console()
    table = Table(title="CONTENTS", show_lines=False)
    table.add_column("#", style="cyan", width=4)
    table.add_column("Snippet", style="magenta")
    for i, c in enumerate(ctxs, start=1):
        table.add_row(str(i), f"{c['meta']['path']}:{c['meta']['start']+1}-{c['meta']['end']+1}")
    console.print(table)
    console.print("\n[bold]ANSWER[/bold]\n")
    console.print(textwrap.fill(answer, 100))

if __name__ == '__main__':
    main()