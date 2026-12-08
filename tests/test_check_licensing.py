from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]
REVIEWED = "0.5.5"
UNREVIEWED = "9.8.7"
FILES = (
    "pyproject.toml",
    "LICENSE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "src/any3dview/gpu/tkgl/license.terms",
    f"docs/release/any3dview-{REVIEWED}-licence-review.md",
)


def _gate():
    spec = importlib.util.spec_from_file_location(
        "check_licensing", ROOT / "tools" / "check_licensing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, (path, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def _set_version(root: Path, version: str) -> None:
    path = root / "pyproject.toml"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    (index,) = [i for i, line in enumerate(lines) if line.startswith("version = ")]
    lines[index] = f'version = "{version}"\n'
    path.write_text("".join(lines), encoding="utf-8")


def _record(root: Path, version: str) -> Path:
    return root / "docs" / "release" / f"any3dview-{version}-licence-review.md"


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A copy of the files the gate reads, set to the reviewed version."""

    root = tmp_path / "repository"
    for name in FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    _set_version(root, REVIEWED)
    gate = _gate()
    monkeypatch.setattr(gate, "ROOT", root)
    return root, gate


def test_reviewed_release_passes(repository) -> None:
    _, gate = repository
    gate.main()


def test_new_version_passes_once_its_review_is_recorded(repository) -> None:
    root, gate = repository
    _set_version(root, UNREVIEWED)
    _record(root, UNREVIEWED).write_text(
        f"# ANY3dView {UNREVIEWED} licence review\n\n- Reviewed.\n",
        encoding="utf-8",
    )
    gate.main()


def test_version_without_review_record_is_refused(repository) -> None:
    root, gate = repository
    _set_version(root, UNREVIEWED)
    with pytest.raises(SystemExit) as refusal:
        gate.main()
    assert f"any3dview-{UNREVIEWED}-licence-review.md" in str(refusal.value)


def test_reviewed_release_without_its_record_is_refused(repository) -> None:
    root, gate = repository
    _record(root, REVIEWED).unlink()
    with pytest.raises(SystemExit, match="no licence review for 0.5.5"):
        gate.main()


@pytest.mark.parametrize("link", ["record", "directory"])
def test_review_record_reached_through_a_link_is_refused(
    repository, tmp_path: Path, link: str
) -> None:
    root, gate = repository
    record = _record(root, REVIEWED)
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.move(record, outside / record.name)
    try:
        if link == "record":
            record.symlink_to(outside / record.name)
        else:
            record.parent.rmdir()
            record.parent.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symbolic links unavailable: {error}")
    assert record.is_file()
    with pytest.raises(SystemExit, match="through a link"):
        gate.main()


@pytest.mark.parametrize(
    "content",
    [
        "",
        f"# ANY3dView {REVIEWED} licence review\n\n- Reviewed.\n",
        f"# ANY3dView {UNREVIEWED}.1 licence review\n\n- Reviewed.\n",
        f"Notes\n# ANY3dView {UNREVIEWED} licence review\n- Reviewed.\n",
        f"# ANY3dView {UNREVIEWED} licence review\n",
        f"# ANY3dView {UNREVIEWED} licence review\n\n   \n",
        f"# ANY3dView {UNREVIEWED} licence review\x0b- Reviewed.\n",
        f"# ANY3dView {UNREVIEWED} licence review - Reviewed.\n",
    ],
    ids=[
        "empty",
        "copied-from-another-version",
        "longer-version",
        "heading-not-first",
        "heading-only",
        "blank-body",
        "vertical-tab-is-not-a-line-break",
        "line-separator-is-not-a-line-break",
    ],
)
def test_review_record_must_be_for_this_version_and_have_content(
    repository, content: str
) -> None:
    root, gate = repository
    _set_version(root, UNREVIEWED)
    _record(root, UNREVIEWED).write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="licence review"):
        gate.main()


@pytest.mark.parametrize(
    "version",
    ["../release/any3dview-0.5.5", "0.5.5/..", "", "0.5.05", "00.5.5", "0.5", "v0.5.5"],
)
def test_version_that_is_not_a_release_number_is_refused(
    repository, version: str
) -> None:
    root, gate = repository
    _set_version(root, version)
    if version and "/" not in version:
        _record(root, version).write_text(
            f"# ANY3dView {version} licence review\n\n- Reviewed.\n",
            encoding="utf-8",
        )
    with pytest.raises(SystemExit, match="release number"):
        gate.main()


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        (
            "pyproject.toml",
            'license = "MPL-2.0"',
            'license = "MIT"',
            "project licence",
        ),
        ("LICENSE", "Mozilla Public License Version 2.0", "Other", "LICENSE"),
        ("README.md", "Mozilla Public", "Other", "README"),
        ("THIRD_PARTY_NOTICES.md", "TkGL 1.2.1", "TkGL", "TkGL"),
        (
            "src/any3dview/gpu/tkgl/license.terms",
            "grant permission to use",
            "other",
            "TkGL",
        ),
        ("pyproject.toml", "Pillow>=10,<13", "tkinter-gl", "tkinter-gl"),
    ],
)
def test_licensing_policy_is_still_enforced(
    repository, name: str, old: str, new: str, message: str
) -> None:
    root, gate = repository
    _replace(root / name, old, new)
    with pytest.raises(SystemExit, match=message):
        gate.main()


def test_forbidden_wrapper_import_is_still_refused(repository) -> None:
    root, gate = repository
    (root / "src" / "any3dview" / "bad.py").write_text(
        "import tkinter" + "_gl\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="forbidden tkinter-gl"):
        gate.main()
