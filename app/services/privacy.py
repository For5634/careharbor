import re


class PrivacySanitizer:
    patterns = [
        # Match 18-digit Chinese resident ID before mobile phone regex so 1930-1999 birth years are never truncated.
        (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[已脱敏]"),
        # Match Chinese mobile phones (plain or hyphen/space separated) with digit boundaries.
        (re.compile(r"(?<!\d)1[3-9]\d(?:[- ]?\d{4}){2}(?!\d)"), "[已脱敏]"),
        # Restrict email local/domain parts to ASCII so adjacent Chinese prose is preserved.
        (re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"), "[已脱敏]"),
        # Match student IDs with common Chinese/English connectors (e.g., 学号： / 学号是 / Student ID:).
        (re.compile(r"(?i)((?:学号|student\s*(?:id|no\.?))\s*(?:[:：#=]|是|为)?\s*)[A-Za-z0-9-]{6,16}"), r"\1[已脱敏]"),
    ]

    def sanitize(self, text: str) -> str:
        sanitized = text or ""
        for pattern, replacement in self.patterns:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized

