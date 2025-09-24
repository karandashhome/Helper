# tools/repo-assistant/mcp_server.py
# MCP-сервер поверх ядра (FastMCP — часть modelcontextprotocol)
from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any
from mcp.server.fastmcp import FastMCP  # type: ignore
from mcp import types as t  # type: ignore
import yaml  # type: ignore
# Если core.py лежит рядом, пробуем несколько вариантов импорта
try:
    from repo_assistant.core import (  # type: ignore
        index_repo as core_index,
        search_repo as core_search,
        answer as core_answer,
    )
except Exception:
    try:
        from .core import (  # type: ignore
            index_repo as core_index,
            search_repo as core_search,
            answer as core_answer,
        )
    except Exception:
        import sys
        sys.path.append(str(Path(__file__).resolve().parent))
        from core import (  # type: ignore
            index_repo as core_index,
            search_repo as core_search,
            answer as core_answer,
        )
mcp = FastMCP("repo-assistant")
@mcp.tool()
def index_repo(root: str, cfg_path: str = str(Path(__file__).resolve().parents[1] / "rag_config.yaml")) -> Dict:
    """Переиндексировать репозиторий и эмбеддинги."""
    return core_index(root=root, cfg_path=cfg_path)
@mcp.tool()
def search_repo(query: str, top_k: int = 6, cfg_path: str = str(Path(__file__).resolve().parents[1] / "rag_config.yaml")) -> List[Dict]:
    """Вернуть лучшие чанки под запрос."""
    return core_search(query=query, top_k=top_k, cfg_path=cfg_path)
@mcp.tool()
def answer(query: str, top_k: int = 6, cfg_path: str = str(Path(__file__).resolve().parents[1] / "rag_config.yaml")) -> Dict:
    """Сформировать ответ с опорой на найденные чанки."""
    return core_answer(query=query, top_k=top_k, cfg_path=cfg_path)
# Ресурсы: отдаём текст чанка по URI
@mcp.resource("repo://{path}#L{start}-L{end}")
def get_chunk(path: str, start: int, end: int):
    # Резолвим относительно repo_root из rag_config.yaml
    cfg_path = Path(__file__).resolve().parents[1] / "rag_config.yaml"
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        repo_root = Path(cfg['index']['repo_root']).resolve()
    except Exception:
        repo_root = Path(__file__).resolve().parents[2]
    p = (repo_root / path).resolve()
    try:
        lines = p.read_text(encoding='utf-8', errors='ignore').splitlines()
        snippet = "\n".join(lines[start:end+1])
    except Exception as e:
        snippet = f"<error reading {path}: {e}>"
    return t.TextResource(value=snippet, mimeType="text/plain")
if __name__ == "__main__":
    # Запуск как stdio-процесс: `python tools/repo-assistant/mcp_server.py stdio`
    mcp.run()