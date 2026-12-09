"""Tests for the generated README results block."""

from pathlib import Path

import pytest

from elasticity_abupt.readme import END, START, main, replace_block

ROOT = Path(__file__).resolve().parents[1]


def test_replace_block_keeps_surroundings() -> None:
    text = f"intro\n{START}\nold\n{END}\noutro\n"
    assert replace_block(text, "| new |\n") == f"intro\n{START}\n| new |\n{END}\noutro\n"


@pytest.mark.parametrize(
    "text", ["no markers", f"{START}\n{START}\n{END}", f"{END}\nx\n{START}\n{END}"]
)
def test_replace_block_rejects_bad_markers(text: str) -> None:
    with pytest.raises(ValueError):
        replace_block(text, "x")


def test_check_mode(tmp_path: Path) -> None:
    readme, table = tmp_path / "README.md", tmp_path / "table.md"
    table.write_text("| a |\n")
    readme.write_text(f"{START}\nstale\n{END}\n")
    args = ["--readme", str(readme), "--table", str(table)]
    assert main([*args, "--check"]) == 1
    assert main(args) == 0
    assert main([*args, "--check"]) == 0


def test_repository_readme_is_in_sync() -> None:
    """The committed README must show exactly the committed results table."""
    table = ROOT / "results" / "results_table.md"
    if not table.exists():
        pytest.skip("no promoted results yet")
    readme = (ROOT / "README.md").read_text()
    assert replace_block(readme, table.read_text()) == readme
