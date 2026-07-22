"""Converts a couple of the plain-text sample docs into real PDFs (via PyMuPDF)
so the demo exercises both the .txt and PDF ingestion paths. Run once.
"""
import os

import fitz  # PyMuPDF

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")

TO_CONVERT = ["maintenance_record_P101.txt", "inspection_report_V310.txt"]

FONT_SIZE = 9
LINES_PER_PAGE = 62
MARGIN = 40


def text_to_pdf(txt_path, pdf_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")

    doc = fitz.open()
    rect = fitz.Rect(MARGIN, MARGIN, 595 - MARGIN, 842 - MARGIN)  # A4-ish

    for i in range(0, len(lines), LINES_PER_PAGE):
        chunk = "\n".join(lines[i : i + LINES_PER_PAGE])
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(rect, chunk, fontsize=FONT_SIZE, fontname="cour", align=0)

    doc.save(pdf_path)
    doc.close()
    print(f"Wrote {pdf_path} ({len(lines)} lines -> {doc.page_count if False else ''}pages)")


if __name__ == "__main__":
    for fname in TO_CONVERT:
        txt_path = os.path.join(SAMPLE_DIR, fname)
        pdf_path = os.path.join(SAMPLE_DIR, fname.replace(".txt", ".pdf"))
        text_to_pdf(txt_path, pdf_path)
        os.remove(txt_path)
