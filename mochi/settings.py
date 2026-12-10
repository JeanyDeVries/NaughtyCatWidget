from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PATH = Path(os.environ.get("APPDATA", Path.home())) / "Mochi" / "settings.json"


@dataclass
class Settings:
    naughtiness: int = 1        # 0 = braaf, 1 = normaal, 2 = chaos
    steal_mouse: bool = True
    steal_windows: bool = True
    scale: float = 1.0
    first_run: bool = True

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(PATH.read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in known})
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self) -> None:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
