"""Build one portable, offline HTML file. Run from the repository root."""
import json
from pathlib import Path
from dataclasses import asdict
from mojigraft import Recipe, library


def gallery():
    return [Recipe(*line.split()) for line in Path('studio/gallery.txt').read_text().splitlines() if line.strip()]


if __name__=='__main__':
    data=dict(library(),gallery=[asdict(r) for r in gallery()])
    html=Path('studio/index.html').read_text('utf8')
    js=Path('studio/app.js').read_text('utf8')
    page=html.replace('/*BOOK*/',json.dumps(data,ensure_ascii=False)).replace('/*SCRIPT*/',js)
    Path('dist').mkdir(exist_ok=True)
    Path('dist/index.html').write_text(page,'utf8')
