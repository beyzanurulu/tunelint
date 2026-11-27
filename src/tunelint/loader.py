"""JSONL okuma ve iki formatı ortak Example yapısına çevirme.

Talimat formatı: {"instruction", "input", "output"}
Sohbet formatı:  {"messages": [{"role", "content"}, ...]}

Sohbette prompt, son assistant mesajından önceki her şeydir; cevap son assistant
mesajıdır. Sohbet assistant ile bitmiyorsa cevap boş kalır (format kontrolü bunu
ayrıca raporlar).
"""

import json
from pathlib import Path

from .models import Example, Finding


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def to_example(line_no: int, record) -> Example:
    if not isinstance(record, dict):
        return Example(line_no, "", "", record)

    if "messages" in record:
        messages = record["messages"] if isinstance(record["messages"], list) else []
        messages = [m for m in messages if isinstance(m, dict)]
        if messages and messages[-1].get("role") == "assistant":
            context, response = messages[:-1], _text(messages[-1].get("content"))
        else:
            context, response = messages, ""
        prompt = "\n".join(_text(m.get("content")) for m in context)
        return Example(line_no, prompt, response, record)

    instruction = _text(record.get("instruction"))
    extra_input = _text(record.get("input"))
    prompt = f"{instruction}\n{extra_input}" if extra_input.strip() else instruction
    return Example(line_no, prompt, _text(record.get("output")), record)


def load_jsonl(path: str | Path) -> tuple[list[Example], list[Finding]]:
    """Dosyayı okur. Bozuk JSON satırlarını atlamaz, Finding olarak döndürür."""
    examples: list[Example] = []
    findings: list[Finding] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                findings.append(
                    Finding("format", "error", [line_no], f"Bozuk JSON: {e.msg}")
                )
                continue
            examples.append(to_example(line_no, record))
    return examples, findings
