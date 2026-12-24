"""The verdict. A check can be waived only with a written reason, and a report with holes in it never says PASSED."""
from __future__ import annotations

from .checks import Result

REQUIRED = ("fills", "missing", "lag", "direction", "luck", "path")


class Report:
    def __init__(self, name: str):
        self.name, self.results, self.waived = name, {}, {}

    def add(self, result: Result) -> Result:
        self.results[result.name] = result
        self.waived.pop(result.name, None)
        return result

    def waive(self, check: str, reason: str) -> None:
        if check not in REQUIRED:
            raise ValueError(f"unknown check: {check!r}")
        if check in self.results:
            raise ValueError(f"{check!r} has already been run: a result cannot be waived away")
        if len(reason.strip()) < 15:
            raise ValueError("write the reason in full: you will need it in six weeks")
        self.waived[check] = reason.strip()

    @property
    def verdict(self) -> str:
        if any(not r.passed for r in self.results.values()):
            return "REJECTED"
        return "PASSED" if all(c in self.results or c in self.waived for c in REQUIRED) else "INCOMPLETE"

    def __str__(self) -> str:
        lines = [self.name]
        for c in REQUIRED:
            if c in self.results:
                r = self.results[c]
                lines.append(f"  {'ok  ' if r.passed else 'FAIL'} {c:<10} {r.detail}")
            else:
                lines.append(f"  {'n/a ' if c in self.waived else '??  '} {c:<10} {self.waived.get(c, 'not run')}")
        return "\n".join(lines + [f"  => {self.verdict}"])
