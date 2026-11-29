"""Package identity, configuration constants and the command line skeleton."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import cardiopytomo
from cardiopytomo import config
from cardiopytomo.main import main

EXPECTED_DISCLAIMER = "EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS"


def test_version_is_pep440() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.dev\d+)?", cardiopytomo.__version__)
    assert cardiopytomo.__version__ == config.APP_VERSION


def test_disclaimer_text_is_exact() -> None:
    assert config.DISCLAIMER == EXPECTED_DISCLAIMER


def test_pyproject_metadata(repo_root: Path) -> None:
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == config.APP_ID
    assert project["urls"]["Homepage"] == config.REPOSITORY_URL
    assert {"name": "GamezConZ"} in project["authors"]
    assert any(dep.startswith("pytomography") for dep in project["dependencies"])


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert cardiopytomo.__version__ in out
    assert EXPECTED_DISCLAIMER in out


def test_cli_options() -> None:
    from cardiopytomo.main import build_parser

    args = build_parser().parse_args(["--self-test", "--device", "cpu", "--log-level", "DEBUG"])
    assert args.self_test and args.device == "cpu" and args.log_level == "DEBUG"
    defaults = build_parser().parse_args([])
    assert not defaults.self_test and defaults.log_level == "INFO"


@pytest.mark.slow
def test_headless_self_test(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--self-test"]) == 0
    out = capsys.readouterr().out
    assert "self-test: PASSED" in out and EXPECTED_DISCLAIMER in out


def test_required_luts_are_well_formed() -> None:
    assert {"Grayscale", "Inverted Grayscale", "Hot", "Viridis", "Spectrum"} <= set(config.LUTS)
    assert config.DEFAULT_LUT in config.LUTS
    for name, stops in config.LUTS.items():
        positions = [position for position, _ in stops]
        assert positions[0] == 0.0 and positions[-1] == 1.0, name
        assert positions == sorted(positions), name
        assert all(0 <= channel <= 255 for _, rgb in stops for channel in rgb), name


def test_pipeline_defaults_are_consistent() -> None:
    assert config.DEFAULT_COLLIMATOR in config.COLLIMATOR_PRESETS
    assert len(set(config.COLLIMATOR_PRESETS)) == len(config.COLLIMATOR_PRESETS)
    assert 0 < config.DEFAULT_MASK_LOWER_THRESHOLD < config.DEFAULT_MASK_UPPER_THRESHOLD <= 1
    for low, high, steps in (config.DEFAULT_AXIAL_ANGLE_SEARCH, config.DEFAULT_SAGITTAL_ANGLE_SEARCH):
        assert low < high and steps > 1


def test_user_paths_are_absolute() -> None:
    assert config.user_data_dir().is_absolute()
    assert config.user_log_dir().parent == config.user_data_dir()
