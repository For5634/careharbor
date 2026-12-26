import re


class PrivacySanitizer:
    patterns = [
        (re.compile(r"1[3-9]\d{9}"), "[已脱敏]"),
        (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[已脱敏]"),
        (re.compile(r"\b\d{17}[\dXx]\b"), "[已脱敏]"),
        (re.compile(r"(?i)((?:学号|student\s*(?:id|no\.?))\s*[:：#]?\s*)[A-Za-z0-9-]{6,16}"), r"\1[已脱敏]"),
    ]

    def sanitize(self, text: str) -> str:
        sanitized = text or ""
        for pattern, replacement in self.patterns:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized

