"""Match-up protocol parameters, loaded from configs/matchup.yaml."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "matchup.yaml"


@dataclass(frozen=True)
class MatchupConfig:
    max_days: int
    window_px: int
    qa_context_px: int
    min_valid_frac: float
    cv_max: float
    cv_band: str
    mndwi_min: float
    bands: tuple[str, ...]
    cv_floor: float = 0.02
    neg_tolerance: float = 0.01
    apply_stac_offset: bool = False

    def __post_init__(self) -> None:
        if self.window_px % 2 == 0 or self.qa_context_px % 2 == 0:
            raise ValueError("window sizes must be odd so the sample sits on the centre pixel")
        if self.qa_context_px < self.window_px:
            raise ValueError("qa_context_px must be >= window_px")
        if self.cv_band not in self.bands:
            raise ValueError("cv_band must be one of bands")
        if not 0 < self.min_valid_frac <= 1:
            raise ValueError("min_valid_frac must be in (0, 1]")
        if self.cv_floor <= 0 or self.neg_tolerance < 0:
            raise ValueError("cv_floor must be > 0 and neg_tolerance >= 0")

    def as_dict(self) -> dict:
        return asdict(self)


def load_matchup_config(path: Path = CONFIG_PATH) -> MatchupConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["bands"] = tuple(raw["bands"])
    return MatchupConfig(**raw)
