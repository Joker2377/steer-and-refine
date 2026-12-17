from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def _check_comments(tex_text: str) -> list[str]:
    issues: list[str] = []
    for idx, line in enumerate(tex_text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            issues.append(f"Line {idx}: comment line present")
    return issues


def _extract_cites(tex_text: str) -> set[str]:
    keys: set[str] = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex_text):
        for item in match.group(1).split(","):
            key = item.strip()
            if key:
                keys.add(key)
    return keys


def _extract_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))


def _check_refs(tex_text: str) -> list[str]:
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_text))
    refs: set[str] = set()
    for match in re.finditer(r"\\(?:eq|auto|page|c|C)?ref\{([^}]+)\}", tex_text):
        for item in match.group(1).split(","):
            key = item.strip()
            if key:
                refs.add(key)
    missing = sorted(refs - labels)
    return [f"Undefined label reference: {k}" for k in missing]


def _check_log(log_text: str) -> list[str]:
    issues: list[str] = []
    for line in log_text.splitlines():
        if line.startswith("! ") or "Undefined control sequence" in line:
            issues.append(f"LaTeX error: {line.strip()}")
        if "Reference `" in line and "undefined" in line:
            issues.append(f"Log warning: {line.strip()}")
        if "Citation `" in line and "undefined" in line:
            issues.append(f"Log warning: {line.strip()}")
        if "Overfull \\hbox" in line:
            issues.append(f"Overfull hbox: {line.strip()}")
    return issues


def _check_pdf_pages(
    pdf_path: Path, log_text: str | None, max_pages: int | None
) -> tuple[int | None, list[str]]:
    pages: int | None = None
    if shutil.which("pdfinfo") is not None:
        proc = subprocess.run(
            ["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=False
        )
        if proc.returncode == 0:
            match = re.search(r"Pages:\s+(\d+)", proc.stdout)
            if match:
                pages = int(match.group(1))
    if pages is None and log_text:
        m_log = re.search(r"Output written on .+?\((\d+)\s+pages?", log_text)
        if m_log:
            pages = int(m_log.group(1))
    if pages is None:
        raw = pdf_path.read_bytes()
        count = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
        if count > 0:
            pages = count
    issues: list[str] = []
    if pages is not None and max_pages is not None and pages > max_pages:
        issues.append(f"PDF has {pages} pages, exceeding --max-pages {max_pages}")
    return pages, issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, required=True)
    parser.add_argument("--bib", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--allow-comments", action="store_true")
    args = parser.parse_args()

    tex_text = args.tex.read_text(encoding="utf-8")
    issues: list[str] = []

    if not args.allow_comments:
        issues.extend(_check_comments(tex_text))
    issues.extend(_check_refs(tex_text))

    if args.bib is not None:
        bib_keys = _extract_bib_keys(args.bib.read_text(encoding="utf-8"))
        cited_keys = _extract_cites(tex_text)
        for k in sorted(cited_keys - bib_keys):
            issues.append(f"Undefined citation key: {k}")
        for k in sorted(bib_keys - cited_keys):
            issues.append(f"Unused bibliography entry: {k}")

    log_text: str | None = None
    if args.log is not None and args.log.is_file():
        log_text = args.log.read_text(encoding="utf-8", errors="ignore")
        issues.extend(_check_log(log_text))

    pages: int | None = None
    if args.pdf is not None and args.pdf.is_file():
        pages, page_issues = _check_pdf_pages(args.pdf, log_text, args.max_pages)
        issues.extend(page_issues)

    if issues:
        for item in issues:
            print(f"[FAIL] {item}")
        return 1

    summary = f"[PASS] {args.tex.name}: 0 issues"
    if pages is not None:
        summary += f", {pages} pages"
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
