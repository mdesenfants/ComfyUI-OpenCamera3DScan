# Viewer

A small local three.js viewer for any GLB this package writes. It shows the fidelity lane's per-vertex
provenance and uncertainty as well as colour. three.js r170 (MIT) is vendored under `viewer/vendor/`, so it needs
no internet access.

```powershell
python viewer/serve.py --model output/orbit_jobs/fidelity/<digest>/.../model.glb
# then open http://127.0.0.1:8791/
```

| Option | Meaning |
| --- | --- |
| `--model PATH` | GLB to show. Without it, the page opens empty and **Open GLB…** loads a local file in the browser only. |
| `--meta PATH` | Sidecar JSON. Default: `<model>.viewer.json` if present. |
| `--up X,Y,Z` | Gravity-up of the GLB; the viewer rotates it onto +Y. Use `--up=-0.2,...` when the first value is negative. |
| `--title TEXT` | Page title. |
| `--port N` | Default 8791. The server binds to 127.0.0.1 only. |
| `--allow-shots`, `--shots-dir` | Let the page save screenshots as `POST /shot/<name>.png` (default folder `viewer/previews/`, git-ignored). |

The server serves only the page, the vendored files, the selected GLB (as `/model.glb`) and its metadata
(as `/meta.json`).

**Controls:** drag to orbit, right-drag to pan, scroll to zoom. The buttons are display modes (**Colour**,
**Provenance**, **Uncertainty**, **Clay**), **Auto-rotate**, **Wireframe**, preset views (**Front**, **Back**,
**Left**, **Right**, **Top**, **Low**) and **Reset**. Front/back follow the mesh axes, not a verified object direction.

**Provenance colours** come from the `_PROVENANCE` vertex attribute: 0 measured, 1 measured + prior, 2 prior-only.
Prior-only regions are TRELLIS.2 suggestions that no held-out photo edge confirmed.

## Sidecar keys

`title`, `up_world`, `scope` (for example `"final_descriptive_all, in-sample"`), `units`, `uncertainty_note`,
`provenance_codes`, `notes`. The page always shows `scope`, so an in-sample fit is never presented as held-out
evidence.

## Making a shareable copy

```powershell
python scripts/share_glb.py --source model.glb --out share/model.glb --target-faces 200000 --up=<x,y,z> --meta extra.json
```

The script decimates the mesh, rotates gravity-up onto glTF +Y, and carries the per-vertex labels across by
nearest original vertex (provenance is never averaged). It writes only geometry and the listed attributes, with no
node names, extras or paths, plus a `.viewer.json` sidecar. Units stay as they were in the source.
