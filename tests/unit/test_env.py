"""Reading the API key from the environment or a .env file, without ever revealing it."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.env import MissingAPIKeyError, api_key_present, read_api_key

VAR = "BUTTERFLY_TEST_KEY"


def test_environment_wins_over_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text(f"{VAR}=from-file\n")
    monkeypatch.setenv(VAR, "from-env")
    assert read_api_key(VAR, env) == "from-env"


@pytest.mark.parametrize(
    "line",
    [
        f"{VAR}=abc123",
        f'{VAR}="abc123"',
        f"{VAR}='abc123'",
        f"export {VAR}=abc123",
        f" {VAR} = abc123 ",
    ],
)
def test_file_line_forms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    monkeypatch.delenv(VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"# comment\nOTHER=x\n{line}\n")
    assert read_api_key(VAR, env) == "abc123"


def test_missing_or_empty_key_names_the_variable_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"{VAR}=\nOTHER=secret-other-value\n")
    with pytest.raises(MissingAPIKeyError) as info:
        read_api_key(VAR, env)
    assert VAR in str(info.value) and "secret-other-value" not in str(info.value)
    assert not api_key_present(VAR, env)
    assert not api_key_present(VAR, tmp_path / "absent.env")


def test_key_is_not_exported_to_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv(VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"{VAR}=abc123\n")
    read_api_key(VAR, env)
    assert VAR not in os.environ
