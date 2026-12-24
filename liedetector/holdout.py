"""A test period that is reserved before looking and opened for one rule only."""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path


class HoldoutBurned(RuntimeError):
    pass


class HoldoutLog:
    """Append-only log. Reopening with the same rule is allowed, because it gives the same number."""

    def __init__(self, path):
        self.path = Path(path)

    def _rows(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()] if self.path.exists() else []

    def _write(self, **row) -> None:
        row["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def reserve(self, name: str, start: date, end: date) -> None:
        if end < start:
            raise ValueError("the period ends before it starts")
        rows = self._rows()
        reserved = {r["name"]: r for r in rows if r["event"] == "reserved"}
        if name in reserved:
            if (reserved[name]["start"], reserved[name]["end"]) != (str(start), str(end)):
                raise HoldoutBurned(f"{name!r} is already reserved: a holdout does not move")
            return
        for r in rows:
            if r["event"] == "opened":
                other = reserved[r["name"]]
                if other["start"] <= str(end) and other["end"] >= str(start):
                    raise HoldoutBurned(f"this period was already seen by {r['name']!r}")
        self._write(event="reserved", name=name, start=str(start), end=str(end))

    def open(self, name: str, rule: str) -> tuple[date, date]:
        """Returns the reserved period. Describe the final rule in full: a different one is refused."""
        rows = self._rows()
        period = next((r for r in rows if r["event"] == "reserved" and r["name"] == name), None)
        if period is None:
            raise HoldoutBurned(f"{name!r} was never reserved")
        digest = hashlib.sha256(rule.strip().encode()).hexdigest()
        opened = [r for r in rows if r["event"] == "opened" and r["name"] == name]
        if opened and opened[0]["rule_sha256"] != digest:
            raise HoldoutBurned(f"{name!r} was opened on {opened[0]['at']} with another rule")
        if not opened:
            self._write(event="opened", name=name, rule_sha256=digest)
        return date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
