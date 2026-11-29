"""Render the brief (README.md) to brief.pdf: pandoc to standalone HTML with MathML, then Chromium prints it.

Usage:  python make_pdf.py --brief ../README.md --out ../brief.pdf
"""
import argparse
import subprocess
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    brief = Path(a.brief).resolve()
    html = brief.with_name("_brief_tmp.html")
    css = Path(__file__).with_name("brief.css").resolve()
    subprocess.run(["pandoc", str(brief), "-s", "--mathml", "--metadata", "pagetitle=Twins deck brief", "-f", "markdown-implicit_figures",
                    "-c", str(css), "-o", str(html)], check=True, cwd=brief.parent)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto(html.as_uri())
        pg.wait_for_load_state("networkidle")
        pg.pdf(path=str(Path(a.out).resolve()), format="A4", print_background=True,
               margin=dict(top="16mm", bottom="18mm", left="15mm", right="15mm"),
               display_header_footer=True, header_template="<span></span>",
               footer_template="<div style='font-size:7pt;color:#888;width:100%;text-align:center;font-family:Inter'>"
                               "Twins deck brief - page <span class='pageNumber'></span> of <span class='totalPages'></span></div>")
        b.close()
    html.unlink()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
