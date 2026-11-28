"""Build the A0 poster: print poster/poster.html to PDF with headless Edge and lay it over the organisers' template
A0_portrait.pdf (banner with logos). Output: poster/poster_A0.pdf and a PNG preview.
Usage: python poster/src/build_poster.py"""
import subprocess, sys, tempfile
from pathlib import Path
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[2]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
html = ROOT / 'poster' / 'poster.html'
out = ROOT / 'poster' / 'poster_A0.pdf'
tmp = Path(tempfile.gettempdir()) / 'poster_content.pdf'
subprocess.run([EDGE, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=5000',
                f'--print-to-pdf={tmp}', html.as_uri()], check=True, capture_output=True)
content = PdfReader(tmp)
assert len(content.pages) == 1, f'content spills over {len(content.pages)} pages'
w = PdfWriter(clone_from=str(ROOT / 'A0_portrait.pdf'))
w.pages[0].merge_page(content.pages[0])
w.write(out)
print('written', out, 'pages', len(w.pages), 'size pt', w.pages[0].mediabox[2:])
