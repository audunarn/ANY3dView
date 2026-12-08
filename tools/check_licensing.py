"""Fail release validation when licensing or GPU dependency policy drifts."""

from __future__ import annotations

from pathlib import Path
import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
# Canonical MAJOR.MINOR.PATCH only: the build normalises other spellings, so the
# record would not name the version that is actually released.
RELEASE_NUMBER = r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}"


def check_review_record(version: str) -> None:
    """Require a written licence review for exactly this version.

    Only the record's location, heading and a non-empty body are checked; what
    the review says is the reviewer's responsibility.
    """

    if not re.fullmatch(RELEASE_NUMBER, version):
        raise SystemExit(f"project version {version!r} is not a release number")
    name = f"docs/release/any3dview-{version}-licence-review.md"
    record = ROOT / name
    if not record.is_file():
        raise SystemExit(f"no licence review for {version}: {name} is missing")
    if record.resolve() != ROOT.resolve() / name:
        raise SystemExit(f"{name}: licence review must not be reached through a link")
    # Not splitlines(): it also breaks on characters that do not end a line.
    lines = record.read_text(encoding="utf-8").split("\n")
    heading = f"# ANY3dView {version} licence review"
    if lines[0].rstrip() != heading:
        raise SystemExit(f"{name}: licence review must start with {heading!r}")
    if not any(line.strip() for line in lines[1:]):
        raise SystemExit(f"{name}: licence review has no content")


def main() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    if project["license"] != "MPL-2.0":
        raise SystemExit("project licence must be MPL-2.0")
    check_review_record(project["version"])

    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    if "Mozilla Public License Version 2.0" not in licence:
        raise SystemExit("LICENSE does not contain the MPL-2.0 text")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "Mozilla Public" not in readme or "License 2.0" not in readme:
        raise SystemExit("README does not declare MPL-2.0")

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    native_notice = (
        ROOT / "src" / "any3dview" / "gpu" / "tkgl" / "license.terms"
    ).read_text(encoding="utf-8")
    if "TkGL 1.2.1" not in notices or "grant permission to use" not in native_notice:
        raise SystemExit("TkGL provenance or licence notice is incomplete")

    dependency_text = "\n".join(
        str(item)
        for group in project.get("optional-dependencies", {}).values()
        for item in group
    ).casefold()
    if "tkinter-gl" in dependency_text:
        raise SystemExit("GPL tkinter-gl Python dependency must not be restored")

    source = ROOT / "src"
    forbidden_import = "tkinter" + "_gl"
    for path in source.rglob("*.py"):
        if forbidden_import in path.read_text(encoding="utf-8"):
            raise SystemExit(f"forbidden tkinter-gl wrapper reference in {path}")


if __name__ == "__main__":
    main()
