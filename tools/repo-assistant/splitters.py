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