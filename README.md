<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/identity/wordmark-dark.svg"><img width="410" src="assets/identity/wordmark.svg" alt="MojiGraft"></picture></p>
<h1 align="center">Learning to Compose Visual Concepts from Image References</h1>
<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a>　 /　 <a href="#architecture">Architecture</a> · <a href="#learning">Visual learning</a> · <a href="#recipe">Graft Recipe</a> · <a href="#code">Research code</a> · <a href="#studio">Studio</a></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/principle-dark.png"><img width="100%" src="assets/research/principle.png" alt="Concept diagram: the open loop of A carries the fluted surface of B."></picture></p>

**How do we compose two visual concepts into one coherent image while preserving what makes each recognizable?**

MojiGraft is an open-source computer vision project on **controllable, multi-reference image synthesis**. We study this problem through emoji, where a silhouette, a few strokes or a repeating pattern can carry an entire concept. Our starting point is a corpus of **104,687 paired compositions**. Our central hypothesis is that the relation between the references is itself worth learning.

In the diagram above, the opening in the blue loop matters as much as its outer edge. The ridges on the red surface matter more than its round outline. A good transfer must keep a hole from one image and borrow relief from the other. Neither decision follows from blending the images or assigning one global weight to each.

<a id="architecture"></a>

## Architecture · Separate the decision from the drawing

We call the relation a **visual graft**. A host sets the coordinate frame. A donor supplies a distinguishing trait. An operator specifies how that trait changes the host. The **Graft Recipe** makes these choices accessible before rendering, so a change of interpretation need not mean a change of references.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/architecture-dark.png"><img width="100%" src="assets/research/architecture.png" alt="Reference encoders feed a relation planner. A recipe binds visual evidence to a region for reconstruction, generative editing or explicit synthesis."></picture></p>

*Figure 1. Proposed architecture. The three synthesis paths are alternatives. The reference images and their feature maps remain available to the selected renderer; the recipe specifies how to use them.*

The research starts with a simpler system: a network that sees both images and predicts the target directly. Each subsequent question exposes a decision hidden inside that mapping.

| Research question | Modeling choice | What becomes explicit? |
| :--- | :--- | :--- |
| Can two images predict a third? | U-Net and SE-UNet | Multiscale reconstruction and channel selection |
| Which image organizes the scene? | Positional U-Net | Relative prominence, scale and displacement |
| Which evidence belongs where? | Cross-reference reasoning | Donor support and target correspondence |
| Why should a pair have only one answer? | Conditional generation | Alternative structures and local appearance |
| Can we change one decision at a time? | Graft Recipe and region binding | The operation, its extent and the features it must spare |

<a id="learning"></a>

## 1 · Learning from paired compositions

### A target image is supervision for an unobserved decision

A training example contains two RGB references **A**, **B** and a designed composite **Y**. The target tells us how one artist resolved the pair. It does not label which source was dominant, what was transferred, or whether a different answer would also work.

The reconstruction corpus contains 83,749 training, 10,469 validation and 10,469 test triplets. The data pipeline resolves multi-codepoint emoji before matching pairs and applies the same geometric augmentation to all three images. A flip applied to just one image would turn a valid correspondence into contradictory supervision.

$$
\hat Y = G_\theta([A;B]), \qquad \mathcal L_{rec}=(1-\alpha)\|\hat Y-Y\|_1+\alpha(1-\mathrm{SSIM})+\lambda\,\mathrm{LPIPS}.
$$

The brackets denote six-channel concatenation. **U-Net** brings fine contours back through skip connections. **SE-UNet** uses pooled context to reweight channels. The loss combines pixel error and local structural similarity, with an optional perceptual term. These objectives compare an image to a target; none tells the decoder which reference owns a particular contour.

### Spatial fusion: who carries whom?

**Positional U-Net** keeps the two sources separate long enough to make a geometric decision. Each RGB stem extracts a feature map. A shared scoring head estimates how strongly each source should occupy the center. During training the two normalized scores mix opposing layouts: A central with B peripheral, and B central with A peripheral. Inference selects the higher-scoring layout.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/positional-dark.png"><img width="100%" src="assets/research/positional.png" alt="Two stems, center scoring, sample-specific affine grids and four levels of U-Net decoding with two spatial gates."></picture></p>

*Figure 2. Positional U-Net. C denotes the base channel width. Dashed paths carry source features or encoder skips. The last two decoder stages use spatial gates.*

Each branch predicts two scales and two offsets **per example**. The central branch suppresses translation; the peripheral branch can move. An inverse affine grid samples the feature maps before concatenation. In the decoder, normalized coordinates and a radial center prior modulate the reconstructed features. A learned gate mixes them with projected skip features, and a position guide enters the final skip.

A center score answers a useful but limited question. A small motif can be the most recognizable part of a donor even when it occupies very little of the output. **Spatial prominence and semantic contribution are different variables.**

## 2 · From source roles to local correspondence

The composition planner needs evidence at two scales. Global descriptors support a choice of host and donor. Dense features preserve the local structure needed to transfer a trait. We assign roles to a particular operation, not permanently to an image or to its position in the input list.

**Learning a relation from triplets.** During training, compare the target silhouette with each aligned source to obtain weak evidence for the host. Where the target departs from that source, look for features explained by the other image. Repeated appearances of the same source across different pairs help separate stable identity cues from traits that vary with the partner. A near tie should retain both role hypotheses: silhouette agreement alone cannot resolve a structural hybrid.

**Binding a trait.** For a host position *i*, a donor position *j* and a candidate donor region *S*, one formulation of the correspondence is

$$
P_{ij}=\mathrm{softmax}_{j\in S}\left(q_i^\top k_j/\sqrt d+b_{ij}\right),\qquad T_i=\sum_{j\in S}P_{ij}v_j.
$$

Host queries select donor keys in a shared feature space of dimension *d*. The bias *b* expresses geometric compatibility. Donor values carry appearance into the host frame. Repeated textures allow many target locations to draw on the same patch; a replacement part needs a coherent boundary. The operator determines which correspondence makes sense.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/research/binding-dark.png"><img width="100%" src="assets/research/binding.png" alt="Schematic of a donor patch mapped to a curved host grid with a protected interior and a fixed exterior."></picture></p>

*Figure 3. Region binding, illustrated on a synthetic grid. Correspondence determines where information comes from. The edit mask determines where that information can change the image.*

## 3 · From reconstruction to conditional generation

Consider two readings of the opening diagram. The red ridges could change only the loop’s shading, or they could deform its outer contour. Averaging those designs weakens the edges. Sampling a different seed can vary the details, but gives no reliable way to ask for one reading rather than the other.

We separate uncertainty about **the edit** from uncertainty about **its realization**:

$$
R\sim p_\phi(R\mid A,B),\qquad Y\sim p_\theta(Y\mid A,B,R).
$$

The first distribution describes plausible recipes. An editor can fix one decision, such as the host, while leaving the others open. The second describes images consistent with that recipe. Holding the recipe fixed isolates rendering variation; changing the operator asks a different visual question.

**Diffusion and LoRA.** The FLUX.1 and LoRA track explores how a generative prior acquires the visual conventions of emoji. Low-rank updates adapt model weights to a domain. The exact contour and texture of a particular pair, however, belong in the image conditions. In the multi-reference design, the host anchors layout, donor tokens supply local appearance, and the operation describes the intended change. Spatial conditioning limits where donor features enter the denoising process.

This division matters when the edit creates pixels with no source correspondence. A newly exposed edge, an occlusion or a contact shadow calls for synthesis. A protected eye contour already has a precise source and should not have to be generated again.

<a id="recipe"></a>

## 4 · Graft Recipe: an editable visual relation

A recipe records **who contributes what, where it goes, and what must survive**. We define it as a role assignment plus an ordered sequence of edits. Each edit binds a donor trait to a host region under an operation and a preservation constraint. Ordering matters: painting a surface before attaching a part leaves the part untouched.

| Operator | Evidence from the donor | Binding rule |
| :--- | :--- | :--- |
| **Pattern** | Repetition, orientation, local contrast | Project onto a surface; preserve its outline and shading |
| **Recolor** | Palette and relative color distribution | Change chroma while retaining luminance structure |
| **Attach** | A separable object | Estimate contact, scale and depth order; allow canvas expansion |
| **Replace** | A part and its boundary | Match the attachment seam and reconstruct the transition |
| **Expression** | Relative arrangement of facial cues | Transfer offsets in the host’s facial frame |
| **Hybrid** | Structural cues from both sources | Relax the silhouette constraint and specify identity anchors separately |

### Identity preservation is a spatial constraint

Let **H** be the host in output coordinates, **G** the candidate rendering, **E** the proposed edit support and **K** the protected region. For a local edit with a binary protection mask:

$$
M=E\odot(1-K),\qquad Y=(1-M)\odot H+M\odot G.
$$

Protection takes precedence, even inside an editable surface. A soft transition belongs on the editable side of the boundary. Where *K* equals one, the composite takes the host value exactly. For a structural hybrid, copying the entire original outline would defeat the edit. Identity must instead be specified through selected landmarks, proportions or recognizable parts.

### Beyond emoji

A held-out pair tests whether a familiar relation can be recombined. An unseen donor asks whether the transferable trait can be found without a known identity. An unseen host asks whether the binding survives a new geometry. External illustrations add style shift and less predictable foregrounds. These are distinct meanings of generalization.

The practical payoff is a reusable design rule. Across a character series, keep the operator and donor evidence fixed, recompute the binding for each pose, and protect the marks that identify the character. The transferable unit is the relation, not a set of absolute pixel coordinates.

<a id="code"></a>

## Research code

| Track | Entry points |
| :--- | :--- |
| Triplet construction | [Pair matching](experiments/prepare_dataset.py) · [Dataset and transforms](experiments/emoji_dataset.py) |
| Reconstruction | [U-Net](experiments/models/unet.py) · [SE-UNet](experiments/models/unet_se.py) · [Positional U-Net](experiments/models/unet_positional.py) |
| Supervision | [Losses](experiments/losses.py) · [Training](experiments/train_unet.py) · [Metrics](experiments/metrics.py) |
| Generative modeling | [Image generation](experiments/generateImage.py) · [LoRA catalog](experiments/lora/info.json) · [Fine-tuning guide](experiments/finetuning/README.md) |
| Explicit rendering | [Layer compiler](tools/compile.py) · [Python renderer](mojigraft/__init__.py) · [Browser renderer](studio/app.js) |

<a id="studio"></a>

## Studio · Inspect and replay a composition

After installing the package as shown below, run `python build.py` from the repository root and open `dist/index.html` in a browser. Studio runs the **explicit rendering path** offline. Choose a host from the bundled library, change a surface or expression, and export a transparent PNG, layered SVG or JSON recipe. SVG embeds raster artwork alongside vector paths and masks.

The Python package exposes the same renderer-specific recipe. From the repository root with Python 3.10 or later:

```bash
python -m pip install -e .
python -m mojigraft --list
```

```python
from mojigraft import Recipe

edit = Recipe(host="cat", material="cosmos", face="wink", strength=80)
edit.save("edit.json")
edit.save("composition.svg")
```

```bash
python -m mojigraft --recipe edit.json -o composition.png
```

## Resources and credits

[Brand assets](assets/identity/) · [Editable research figures](assets/research/) · [MIT license](LICENSE)

The explicit renderer uses [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji) under its [MIT license](assets/LICENSE-Fluent.txt). The generative track draws on [Open Genmoji](https://github.com/EvanZhouDev/open-genmoji). Third-party models and datasets retain their own terms. The reconstruction corpus counts describe the research split; images and checkpoints are separate from the source distribution.
