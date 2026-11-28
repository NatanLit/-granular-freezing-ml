"""5-minute deck: original 1,3,4,5 (physics untouched, only page numbers fixed) + new ML slides + original 18,17.
Final numbering: 1 title, 2-4 physics, 5-8 ML, 9 thank you, 10 references (backup)."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
orig = PdfReader(ROOT / 'Презентация.1.pdf')
ml = PdfReader(HERE / 'ml_slides.pdf')
nums = PdfReader(HERE / 'num_overlay.pdf')  # pages: "2", "3", "4", "10"
w = PdfWriter()


def renumbered(orig_idx, overlay_idx):
    page = w.add_page(orig.pages[orig_idx - 1])
    page.merge_page(nums.pages[overlay_idx])


w.add_page(orig.pages[0])
for k, i in enumerate((3, 4, 5)):
    renumbered(i, k)
for p in ml.pages:
    w.add_page(p)
w.add_page(orig.pages[17])   # thank you / questions (no page number on it)
renumbered(17, 3)            # references, backup
out = ROOT / 'Kinetra AI pr.pdf'
with open(out, 'wb') as f:
    w.write(f)
print('ok', out, len(w.pages), 'pages')
