"""Splits the thesis PDF into the files the faculty asks for and packs the code.

    python thesis/make_submission.py --name yaremkiv_rm

Writes to thesis/submission/:
    <base>_text.pdf      title page and the text, without the assignment and the appendices
    <base>_task.pdf      the assignment (pages 2-3)
    <base>_appendix.pdf  all appendices
    <base>.pdf           text + appendices, for the repository of the university
    <base>_code.zip      files tracked by git, without the built thesis
    <base>_summary.docx  description for the repository, when --summary-template points at
                         the sample of the faculty (master_thesis_description_sample.docx)
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

import pymupdf
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "thesis" / "Магістерська_робота.pdf"
TASK_PAGES = (1, 2)  # zero-based pages of the assignment

AUTHOR = ("Яремків", "Роман", "Миколайович")
SUPERVISOR = "Мисюк Роман Володимирович"
TOPIC = "Мультимодальний аналіз сцени на основі технології LiDAR і IR-відео з використанням трансформерних архітектур"
TOPIC_EN = "Multimodal Scene Analysis Based on LiDAR Technology and IR Video Using Transformer Architectures"


def set_text(paragraph, text: str) -> None:
    """Replaces the text of a paragraph, keeping the formatting of its first run."""
    for run in paragraph.runs[1:]:
        run._r.getparent().remove(run._r)
    if paragraph.runs:
        paragraph.runs[0].text = text
    else:
        paragraph.add_run(text)


def write_summary(template: Path, path: Path, pages: int) -> None:
    """Fills the description sample of the faculty with the data of this thesis."""
    front = (ROOT / "thesis" / "text" / "00_front.txt").read_text(encoding="utf-8").splitlines()
    uk = front.index("@struct АНОТАЦІЯ")
    en = front.index("@struct ABSTRACT")
    surname, name, patronymic = AUTHOR
    full = " ".join(AUTHOR)
    doc = Document(template)
    rows = doc.tables[0].rows

    def fill(row: int, *texts: str) -> None:
        paragraphs = rows[row].cells[1].paragraphs
        for paragraph, text in zip(paragraphs, texts):
            set_text(paragraph, text)
        for paragraph in paragraphs[len(texts) :]:
            set_text(paragraph, "")

    fill(1, full)
    fill(3, TOPIC)
    fill(5, TOPIC_EN)
    fill(13, SUPERVISOR)
    fill(
        17,
        f"{surname}\u00a0{name[0]}.\u00a0{patronymic[0]}. {TOPIC} : спец. F3 Комп’ютерні науки / "
        f"{full}. Львів, 2026. {pages}\u00a0с.",
    )
    fill(
        21,
        front[uk + 3].removeprefix("Ключові слова: ").rstrip("."),
        "",
        front[en + 3].removeprefix("Keywords: ").rstrip("."),
    )
    fill(24, front[uk + 1], front[uk + 2], "", f"{front[en + 1]} {front[en + 2]}")
    doc.save(path)
    print(f"{path.name}: written")


def save(doc: pymupdf.Document, pages: list[int], path: Path) -> None:
    out = pymupdf.open()
    for first, last in runs(pages):
        out.insert_pdf(doc, from_page=first, to_page=last)
    out.save(path, garbage=3, deflate=True)
    print(f"{path.name}: {len(out)} pages, {path.stat().st_size / 1e6:.1f} MB")


def runs(pages: list[int]) -> list[tuple[int, int]]:
    """Consecutive page ranges, so that each range is copied in one call."""
    result: list[tuple[int, int]] = []
    for page in pages:
        if result and result[-1][1] == page - 1:
            result[-1] = (result[-1][0], page)
        else:
            result.append((page, page))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="surname and initials, e.g. yaremkiv_rm")
    parser.add_argument("--year", default="2026")
    parser.add_argument("--summary-template", type=Path, help="description sample (.docx)")
    args = parser.parse_args()
    base = f"{args.year}_elct_f3_magister_{args.name}"
    out_dir = ROOT / "thesis" / "submission"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob(f"{args.year}_elct_f3_magister_*"):
        if args.summary_template or not old.name.endswith("_summary.docx"):
            old.unlink()

    doc = pymupdf.open(THESIS)
    first_appendix = next(
        i for i, page in enumerate(doc) if page.get_text().split("\n", 2)[1].strip() == "Додаток А"
    )
    text = [i for i in range(first_appendix) if i not in TASK_PAGES]
    appendix = list(range(first_appendix, len(doc)))
    save(doc, text, out_dir / f"{base}_text.pdf")
    save(doc, list(TASK_PAGES), out_dir / f"{base}_task.pdf")
    save(doc, appendix, out_dir / f"{base}_appendix.pdf")
    save(doc, text + appendix, out_dir / f"{base}.pdf")

    if args.summary_template:
        write_summary(args.summary_template, out_dir / f"{base}_summary.docx", len(doc))

    tracked = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.splitlines()
    archive = out_dir / f"{base}_code.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in tracked:
            if name.startswith("thesis/") and name.endswith((".docx", ".pdf")):
                continue
            if (ROOT / name).is_file():
                zf.write(ROOT / name, name)
    print(f"{archive.name}: {len(zf.namelist())} files, {archive.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
