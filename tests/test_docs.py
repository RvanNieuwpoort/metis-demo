"""Docs stay in sync with the code: relative links resolve, and CLI flags used in the docs exist."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "training" / "README.md", ROOT / "models" / "README.md",
        *sorted((ROOT / "docs").rglob("*.md"))]

# command prefix in the docs -> source file that defines its flags
COMMANDS = {
    "python -m rfi.pipeline": "rfi/pipeline.py",
    "python -m rfi.demo": "rfi/pipeline.py",  # rfi.demo passes options on to rfi.pipeline
    "python -m rfi.sdr_source": "rfi/sdr_source.py",
    "python -m rfi.segmenter": "rfi/segmenter.py",
    "python -m rfi.server": "rfi/server.py",
    "python viewer/cv_viewer.py": "viewer/cv_viewer.py",
    "python training/train.py": "training/train.py",
    "python training/evaluate.py": "training/evaluate.py",
    "python training/export_onnx.py": "training/export_onnx.py",
    "python training/make_subsets.py": "training/make_subsets.py",
    "python training/inspect_dataset.py": "training/inspect_dataset.py",
    "python compile/compile.py": "compile/compile.py",
}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc):
    text = doc.read_text()
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = target.split("#")[0]
        assert (doc.parent / path).exists(), f"{doc.name}: broken link {target}"


def _commands(text):
    # join backslash-continued lines, then yield each line containing a known command
    text = re.sub(r"\\\n\s*", " ", text)
    for line in text.splitlines():
        for prefix, src in COMMANDS.items():
            if prefix in line:
                yield prefix, src, line.split(prefix, 1)[1]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_cli_flags_exist(doc):
    for prefix, src, rest in _commands(doc.read_text()):
        source = (ROOT / src).read_text()
        if prefix == "python -m rfi.demo":
            source += (ROOT / "rfi/demo.py").read_text()
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", rest.split("#")[0]):
            if flag == "--help":
                continue
            assert f'"{flag}"' in source, f"{doc.name}: `{prefix}` has no option {flag}"
