# Example: rubber duck

![Rubber duck: photo colour and provenance from six views](turntable.png)

One result from this pipeline, cleaned up for sharing. It is the fidelity lane's **all-frames refit**
(`fit_scope = final_descriptive_all`): it was fitted on every registered frame of a 30.2 s, 906-frame Pixel 10 Pro
orbit video. Because the fit saw every frame, this mesh is **in-sample**. It shows what the pipeline produces; it is not
evidence of how well it generalises.

| File | What it is |
|---|---|
| `duck.glb` | Watertight mesh: 74,928 vertices and 149,852 triangles, decimated from the 900,000-triangle source. One closed body, Euler characteristic 2. |
| `duck.viewer.json` | Sidecar for the viewer: up vector, units, provenance codes, scope and notes. |
| `turntable.png` | Six views rendered in the bundled viewer. The top row shows photo colour and the bottom row shows provenance. |

The source video, frames, poses and full-resolution mesh are not published. The vertex colours were regenerated with the
corrected colour pass in `fidelity/fid_provenance.py`, which no longer averages empty frame slots in as black. The
geometry and the other attributes are unchanged from the original fit.

## View it

```
python viewer/serve.py --model examples/duck/duck.glb --meta examples/duck/duck.viewer.json
```

Open <http://127.0.0.1:8791/> and switch between **colour**, **provenance**, **uncertainty** and **clay**. See
[docs/VIEWER.md](../../docs/VIEWER.md).

## What the attributes mean

Each vertex carries:

| Attribute | Meaning |
|---|---|
| `COLOR_0` | Photo colour: the median over the most frontal frames that see the vertex. Vertices no frame sees (38% of them, view count 0) copy the colour of the nearest seen vertex, so dark rims near the table spread onto the underside: 86% of the near-black vertices have a view count of 0. Use `_PROVENANCE` to tell observed colour from filled colour. |
| `_PROVENANCE` | `0` measured, `1` measured + prior, `2` prior-only |
| `_VIEW_COUNT` | Number of sampled frames (up to 150) that see the vertex facing the camera |
| `_NORMAL_ERR_DEG` | Median angle, in degrees, between the mesh normal and MoGe-2 normals from those frames; −1 means no estimate |
| `_UNCERTAINTY` | TRELLIS.2 ensemble SDF spread at the nearest prior vertex, in SfM units. It is not a calibrated interval. |

Provenance by vertex count: **52.4% measured**, **6.0% measured + prior**, **41.6% prior-only**.

**Prior-only regions are generated, not observed.** They come from the TRELLIS.2 prior, which no photo confirmed. They
include the underside and the lower body: the video covers elevations of only about 40–87°. Treat any detail in red
regions as a plausible guess.

The mesh is in **SfM world units**. No metric scale reference was measured, so the units are opaque. For sharing, the
mesh was rotated so that gravity points along −Y, centred in x/z and placed with its lowest point at y = 0.

## How good is it?

Held-out evidence comes from the per-fold, train-only benchmark in [docs/BENCHMARK.md](../../docs/BENCHMARK.md), not from
this mesh. That benchmark uses five folds and 239 paired held-out frames. It compares the same method with the earlier
595-view posterior:

- median normal error: 12.88° versus 30.21°;
- LPIPS: 0.104 versus 0.161;
- silhouette IoU: 0.944 versus 0.938.

The two normal estimators disagree with each other by about 10.7°, so normal errors near that value cannot be told
apart. Known weaknesses, including seam and rim artefacts, worse depth-edge scores and six bad masks, are listed in
[docs/LIMITATIONS.md](../../docs/LIMITATIONS.md).

## Licence and acknowledgement

The example is offered under this repository's MIT licence, as is. See [LICENSES.md](../../LICENSES.md#the-example-mesh).

**Built with DINOv3.** The TRELLIS.2 prior was conditioned with Meta's DINOv3, which is licensed under the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). No DINOv3 materials are included here.
