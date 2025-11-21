<p align="center"><img src="assets/mojigraft.png" alt="MojiGraft — Compositional Emoji Synthesis. Five stickers and the source elements behind each one." width="100%"></p>

<p align="center"><b>English</b>　·　<a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="MojiGraft.html"><b>Download Studio</b></a>　 /　 <a href="assets/atlas.png">48 stickers</a>　 /　 <a href="#python">Python</a>　 /　 <a href="#how-it-works">Method</a></p>

**MojiGraft** is a compositional emoji engine. Give a bear a watermelon rind, a pair of sunglasses and a crown. Swap the rind for candy stripes. The bear keeps its ears, its expression and its crown.

Every sticker has a **recipe**. The browser and Python read the same JSON, so a design you make by hand can become a whole set in a few lines of code.

## One change at a time

<img src="assets/controls.png" alt="Three controlled sweeps: change the ghost’s surface, the rainbow rabbit’s expression, or the body under a strawberry pattern." width="100%">

Each row changes one field. The first keeps the ghost and its grin. The second keeps the rabbit and its rainbow surface. The third moves the same strawberry pattern and smile across six silhouettes.

## Studio

Download [**MojiGraft.html**](MojiGraft.html) using **Download raw file** on GitHub, then open it in a browser. The file includes the artwork and renderer. It works offline, without a Python install or model download.

1. Pick a body, or open a finished piece in **Atlas**.
2. Choose a surface, expression and accessory. Adjust the surface mix, face scale and vertical position.
3. Export a **1024 × 1024 transparent PNG**, a **layered SVG**, or a **JSON recipe**. Use **Open recipe** to resume editing.

The library includes **13 bodies, 12 surface patterns, 6 expressions and 6 accessories**. You can leave any of the last three layers off. When sharing an offline design, send the JSON rather than a link to a local file.

## Python

From the repository root, with Python 3.10 or later:

```bash
pip install .
mojigraft --host bear --material melon --face cool --hat crown -o bear.png
mojigraft --list
```

To make a matching set, change just `material`:

```python
from dataclasses import replace
from mojigraft import Recipe

bear = Recipe('bear', material='melon', face='cool', hat='crown')
bear.save('bear.json')
for surface in ('melon', 'cosmos', 'candy', 'mint'):
    replace(bear, material=surface).save(f'bear-{surface}.png')
```

```bash
mojigraft --recipe bear.json --face wink -o wink.svg
```

## How it works

<img src="assets/layers.png" alt="A ghost is separated into its silhouette and shaded material, then given a new expression." width="100%">

A silhouette tells us where to paint, but not which marks to keep. Painting over the whole body can erase its whiskers or leave a second pair of eyes behind. MojiGraft prepares two versions of each body: one with its original features and one with the face removed.

- **Surface.** [Procedural vector patterns](tools/textile.py) are clipped to the body mask. A luminance pass restores highlights and shadows from the original artwork.
- **Expression.** [Feature masks and anchors](tools/compile.py) separate the replaceable face from details such as whiskers. The renderer places the new face relative to the body, not the page.
- **Accessory.** A separate anchor positions the headpiece. The renderer shifts the composition to leave room above it.

The recipe specifies these choices explicitly. SVG keeps the pattern paths editable and embeds the raster artwork. The animal and fruit shapes come from a curated library; the renderer does not infer new parts from arbitrary uploads.

<details><summary><b>Research code &amp; reproducibility</b></summary>

The [paired reconstruction experiments](experiments/) explore a different question: can two input images predict a fused target directly? The [positional U-Net](experiments/models/unet_positional.py) estimates a center preference and per-example transforms. The [diffusion configuration](experiments/finetuning/) explores generation from descriptions. The figures above come from the recipe renderer, not those checkpoints.

- Rebuild the standalone page: `python build.py` → `dist/index.html`.
- Inspect the [48 gallery recipes](studio/gallery.txt) or [Python renderer](mojigraft/__init__.py).
- The compiled artwork is included. To rebuild it, install Pillow, NumPy and OpenCV, then run `python tools/fetch.py` and `python tools/compile.py` with `curl` on PATH.

</details>

## Credits

[MIT](LICENSE) · Artwork adapted from [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji) under its [MIT license](assets/LICENSE-Fluent.txt). The diffusion experiments build on [open-genmoji](https://github.com/EvanZhouDev/open-genmoji).
