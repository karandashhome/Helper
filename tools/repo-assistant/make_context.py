#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class CsvStep:
    step: str
    data: str
    expected: str


@dataclass
class TestMaterial:
    test_id: str
    title: str
    key: str
    csv_steps: List[CsvStep]
    feature_text: Optional[str]


def read_csv_material(csv_path: Path) -> TestMaterial:
    rows: List[dict] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f, delimiter=';', quotechar='"')
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")

    # В первой строке содержатся общие поля
    first = rows[0]
    title = (first.get('Name') or '').strip()
    key = (first.get('Key') or '').strip()
    test_id = (first.get('Номер теста в TestIT') or '').strip()

    csv_steps: List[CsvStep] = []
    for r in rows:
        step = (r.get('Test Script (Step-by-Step) - Step') or '').strip()
        data = (r.get('Test Script (Step-by-Step) - Test Data') or '').strip()
        expected = (r.get('Test Script (Step-by-Step) - Expected Result') or '').strip()
        if not (step or data or expected):
            continue
        csv_steps.append(CsvStep(step=step, data=data, expected=expected))

    return TestMaterial(
        test_id=test_id or csv_path.stem,
        title=title or csv_path.stem,
        key=key,
        csv_steps=csv_steps,
        feature_text=None,
    )


def read_feature_text(feature_path: Path) -> Optional[str]:
    try:
        text = feature_path.read_text(encoding='utf-8', errors='ignore')
        return text.strip() if text else None
    except Exception:
        return None


def material_to_markdown(m: TestMaterial) -> str:
    lines: List[str] = []
    lines.append(f"# Тест {m.test_id}: {m.title}")
    if m.key:
        lines.append("")
        lines.append(f"- Key: `{m.key}`")
        lines.append(f"- ExternalId: `{m.test_id}`")

    if m.feature_text:
        lines.append("")
        lines.append("## Gherkin")
        lines.append("")
        lines.append("```gherkin")
        lines.append(m.feature_text)
        lines.append("```")

    if m.csv_steps:
        lines.append("")
        lines.append("## Пошаговый сценарий (из CSV)")
        lines.append("")
        # Таблица может быть громоздкой, поэтому выводим блоками с заголовками шагов
        for i, s in enumerate(m.csv_steps, start=1):
            step_title = s.step or f"Шаг {i}"
            lines.append(f"### {step_title}")
            if s.data:
                lines.append("")
                lines.append("**Test Data**:")
                lines.append("")
                lines.append("```")
                lines.append(s.data)
                lines.append("```")
            if s.expected:
                lines.append("")
                lines.append("**Expected Result**:")
                lines.append("")
                lines.append("```")
                lines.append(s.expected)
                lines.append("```")
            lines.append("")

    # Подсказка для навигации
    lines.append("---")
    lines.append("Сгенерировано автоматически из пары CSV+feature в папке `makeContext`.\n")
    return "\n".join(lines)


def generate_all(meta_dir: Path, feature_dir: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = 0

    for csv_path in sorted(meta_dir.glob('*.csv')):
        if csv_path.name.startswith('.'):
            continue
        test_id = csv_path.stem
        feature_path = feature_dir / f"{test_id}.feature"

        try:
            material = read_csv_material(csv_path)
        except Exception as e:
            # Пропускаем проблемные файлы, но продолжаем
            sys.stderr.write(f"[warn] skip {csv_path.name}: {e}\n")
            continue

        material.feature_text = read_feature_text(feature_path)

        md = material_to_markdown(material)
        out_path = out_dir / f"{test_id}.md"
        out_path.write_text(md, encoding='utf-8')
        produced += 1

    return produced


def resolve_paths_from_repo_root(repo_root: Path) -> tuple[Path, Path, Path]:
    meta_dir = repo_root / 'makeContext' / 'meta'
    feature_dir = repo_root / 'makeContext' / 'receive-and-process'
    out_dir = repo_root / 'context' / 'tests'
    return meta_dir, feature_dir, out_dir


def main(argv: List[str]) -> int:
    # Определяем корень репозитория: на 2 уровня выше текущего файла
    repo_root = Path(__file__).resolve().parents[2]
    meta_dir, feature_dir, out_dir = resolve_paths_from_repo_root(repo_root)

    if not meta_dir.exists():
        sys.stderr.write(f"[error] meta dir not found: {meta_dir}\n")
        return 2
    if not feature_dir.exists():
        sys.stderr.write(f"[error] feature dir not found: {feature_dir}\n")
        return 2

    produced = generate_all(meta_dir, feature_dir, out_dir)
    print(f"Generated {produced} markdown files into {out_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))


