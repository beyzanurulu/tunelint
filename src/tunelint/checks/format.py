"""format kontrolü: eksik alan, boş cevap, bozuk rol sırası."""

from ..models import Config, Example, Finding

CHECK = "format"
ROLES = {"system", "user", "assistant"}


def _is_str(value) -> bool:
    return isinstance(value, str)


def _chat_problems(messages) -> list[str]:
    if not isinstance(messages, list) or not messages:
        return ["'messages' boş veya liste değil"]
    if not all(isinstance(m, dict) and _is_str(m.get("content")) for m in messages):
        return ["Eksik alan: her mesajda metin 'content' olmalı"]
    roles = [m.get("role") for m in messages]
    if any(r not in ROLES for r in roles):
        return [f"Bilinmeyen rol: {sorted({str(r) for r in roles if r not in ROLES})}"]

    problems = []
    first_non_system = next((r for r in roles if r != "system"), None)
    if first_non_system == "assistant":
        problems.append("Rol sırası: sohbet assistant ile başlıyor")
    for a, b in zip(roles, roles[1:], strict=False):
        if a == b:
            problems.append(f"Rol sırası: art arda iki '{a}' mesajı")
            break
    if roles[-1] != "assistant":
        problems.append("Rol sırası: sohbet assistant ile bitmiyor")
    elif not messages[-1]["content"].strip():
        problems.append("Boş cevap")
    return problems


def _instruction_problems(record: dict) -> list[str]:
    missing = [k for k in ("instruction", "output") if not _is_str(record.get(k))]
    if missing:
        return [f"Eksik alan: {', '.join(missing)}"]
    if "input" in record and record["input"] is not None and not _is_str(record["input"]):
        return ["Eksik alan: 'input' metin değil"]
    if not record["output"].strip():
        return ["Boş cevap"]
    return []


def problems_for(ex: Example) -> list[str]:
    if not isinstance(ex.raw, dict):
        return ["Kayıt bir JSON nesnesi değil"]
    if ex.is_chat:
        return _chat_problems(ex.raw["messages"])
    return _instruction_problems(ex.raw)


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    findings = []
    for ex in train:
        for message in problems_for(ex):
            findings.append(Finding(CHECK, "error", [ex.id], message))
    return findings
