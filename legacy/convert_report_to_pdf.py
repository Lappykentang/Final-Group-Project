"""Convert TEAM_REPORT.md to PDF using markdown-pdf."""
from pathlib import Path
from markdown_pdf import MarkdownPdf, Section

HERE = Path(__file__).resolve().parent
md_path = HERE / "TEAM_REPORT.md"
pdf_path = HERE / "TEAM_REPORT.pdf"

md_text = md_path.read_text(encoding="utf-8")

pdf = MarkdownPdf(toc_level=2, optimize=True)
pdf.meta["title"] = "Data Mining 2026 — Drought Severity Prediction (Team Report)"
pdf.meta["author"] = "Team 2"

css = """
@page { margin: 1.6cm 1.4cm 1.6cm 1.4cm; }
body { font-family: 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif;
       font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 22pt; border-bottom: 2px solid #1a1a1a; padding-bottom: 4px;
     margin-top: 26px; margin-bottom: 12px; color: #0d2c54; }
h2 { font-size: 15pt; border-bottom: 1px solid #888; padding-bottom: 2px;
     margin-top: 22px; margin-bottom: 10px; color: #144b9c; }
h3 { font-size: 12.5pt; margin-top: 18px; margin-bottom: 6px; color: #144b9c; }
h4 { font-size: 11pt; margin-top: 12px; margin-bottom: 4px; color: #333; }
p  { margin: 6px 0; }
li { margin: 2px 0; }
table { border-collapse: collapse; margin: 8px 0 14px 0; width: 100%;
        font-size: 9.5pt; }
th { background: #eaeef5; border: 1px solid #888; padding: 4px 6px;
     text-align: left; }
td { border: 1px solid #aaa; padding: 4px 6px; vertical-align: top; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9.5pt;
       background: #f3f3f3; padding: 1px 4px; border-radius: 3px; }
pre  { font-family: Consolas, 'Courier New', monospace; font-size: 9pt;
       background: #f6f6f6; border: 1px solid #ddd; padding: 8px;
       border-radius: 4px; overflow-x: auto; }
pre code { background: transparent; padding: 0; }
blockquote { border-left: 3px solid #144b9c; padding-left: 10px; color: #444;
             margin: 6px 0; }
strong { color: #0d2c54; }
"""

pdf.add_section(Section(md_text, toc=True), user_css=css)
pdf.save(str(pdf_path))
print(f"Wrote PDF: {pdf_path}")
print(f"Size: {pdf_path.stat().st_size / 1024:.1f} KB")
