from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from trafficeye.config import ColorDetectConfig, ConfigError, parse_config
from trafficeye.recommend import split_green
from trafficeye.signals import SignalController, classify_light_hsv, schedule_state


def test_schedule_state() -> None:
    plan = [("green", 30.0), ("yellow", 3.0), ("red", 27.0)]
    assert schedule_state(plan, 0, 0) == "green"
    assert schedule_state(plan, 0, 31) == "yellow"
    assert schedule_state(plan, 0, 40) == "red"
    assert schedule_state(plan, 0, 61) == "green"  # wraps
    assert schedule_state(plan, 30, 0) == "yellow"  # offset


def _hsv_disc(h: int) -> np.ndarray:
    img = np.zeros((40, 20, 3), dtype=np.uint8)
    img[10:20, 5:15] = (h, 230, 240)
    return img


@pytest.mark.parametrize("h,expected", [(2, "red"), (175, "red"), (25, "yellow"), (70, "green")])
def test_color_classifier(h: int, expected: str) -> None:
    state, _ = classify_light_hsv(_hsv_disc(h), ColorDetectConfig())
    assert state == expected


def test_color_classifier_dark_is_unknown() -> None:
    img = np.zeros((40, 20, 3), dtype=np.uint8)
    img[10:20, 5:15] = (2, 230, 60)  # red hue but dim (unlit lamp)
    assert classify_light_hsv(img, ColorDetectConfig())[0] == "unknown"


def test_manual_override_file_and_red_timer(tmp_path, base_raw) -> None:
    cfg = parse_config(base_raw)
    sc = SignalController(cfg.signals, tmp_path)
    assert sc.update(0.0)["main"] == "green"
    (tmp_path / "signal_override.json").write_text(json.dumps({"main": "red"}))
    assert sc.update(1.0)["main"] == "red"
    assert sc.red_for("main", 3.5) == pytest.approx(2.5)


def test_split_green_proportional_and_clamped() -> None:
    g = split_green({"A": 30, "B": 10}, 80, 10, 70)
    assert g == {"A": 60.0, "B": 20.0}
    g = split_green({"A": 100, "B": 0}, 80, 10, 70)
    assert g == {"A": 70.0, "B": 10.0}
    g = split_green({"A": 0, "B": 0}, 80, 10, 70)
    assert g == {"A": 40.0, "B": 40.0}


def test_config_validation(base_raw) -> None:
    bad = copy.deepcopy(base_raw)
    bad["lanes"][0]["signal_group"] = "nope"
    with pytest.raises(ConfigError, match="unknown signal_group"):
        parse_config(bad)
    bad = copy.deepcopy(base_raw)
    bad["model"] = {"classes": ["car", "tank"]}
    with pytest.raises(ConfigError, match="unsupported class"):
        parse_config(bad)
    bad = copy.deepcopy(base_raw)
    bad["typo_key"] = 1
    with pytest.raises(ConfigError, match="unknown top-level"):
        parse_config(bad)
    bad = copy.deepcopy(base_raw)
    bad["signals"] = {"mode": "color", "groups": {"main": {}}}
    with pytest.raises(ConfigError, match="needs a roi"):
        parse_config(bad)


def test_example_configs_parse() -> None:
    from pathlib import Path

    from trafficeye.config import load_config

    files = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
    assert files, "no example configs found"
    for f in files:
        load_config(f)
