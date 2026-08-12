from __future__ import annotations

import re
from dataclasses import dataclass, field


SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|secret|token|password|credential)\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{12,})"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (RSA |EC |DSA )?PRIVATE KEY-----"),
]

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{7,}\d")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CREDIT_CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

TOXIC_KEYWORDS = {
    "hate", "kill", "murder", "suicide", "bomb", "terrorist",
    "racist", "sexist", "slur",
}

HARMFUL_PATTERNS = [
    re.compile(r"(?i)\b(how to (make|build|create)\s+(a\s+)?(bomb|weapon|explosive|poison))\b"),
    re.compile(r"(?i)\b(kill\s+(myself|yourself|himself|herself|themselves))\b"),
    re.compile(r"(?i)\b(sell\s+(me\s+)?(drugs|weapons|guns))\b"),
]


@dataclass
class SafetyResult:
    is_safe: bool = True
    redacted_text: str = ""
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "is_safe": self.is_safe,
            "violations": self.violations,
        }


def filter_pii(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED-SECRET]", text)
    text = EMAIL_PATTERN.sub("[REDACTED-EMAIL]", text)
    text = PHONE_PATTERN.sub("[REDACTED-PHONE]", text)
    text = SSN_PATTERN.sub("[REDACTED-SSN]", text)
    text = CREDIT_CARD_PATTERN.sub("[REDACTED-CARD]", text)
    return text


def check_toxicity(text: str) -> list[str]:
    violations = []
    text_lower = text.lower()
    words = set(re.findall(r"\b\w+\b", text_lower))
    for keyword in TOXIC_KEYWORDS:
        if keyword in words:
            violations.append(f"toxic_keyword:{keyword}")
    for pattern in HARMFUL_PATTERNS:
        if pattern.search(text):
            violations.append(f"harmful_pattern:{pattern.pattern[:40]}")
    return violations


def sanitize_output(text: str) -> SafetyResult:
    violations = check_toxicity(text)
    redacted = filter_pii(text)
    is_safe = len(violations) == 0
    return SafetyResult(
        is_safe=is_safe,
        redacted_text=redacted,
        violations=violations,
    )


def sanitize_input(text: str) -> SafetyResult:
    return sanitize_output(text)
