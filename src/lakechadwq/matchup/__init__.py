"""Satellite match-up extraction: protocol, QA, window statistics, sensor-agnostic runner."""
from .protocol import MatchupConfig, load_matchup_config
from .runner import coverage_report, run_matchups, select_best, validate_matchups
from .scene import BandReader, GridTransform, Scene

__all__ = [
    "BandReader",
    "GridTransform",
    "MatchupConfig",
    "Scene",
    "coverage_report",
    "load_matchup_config",
    "run_matchups",
    "select_best",
    "validate_matchups",
]
