# Third-party notices

## Code included in this repository

### three.js (viewer/vendor/)

`viewer/vendor/three.module.min.js` (r170) and the add-ons `jsm/controls/OrbitControls.js`, `jsm/loaders/GLTFLoader.js` and
`jsm/utils/BufferGeometryUtils.js` are copied from [three.js](https://github.com/mrdoob/three.js).

```
The MIT License

Copyright © 2010-2024 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### Android capture app (android/)

`android/` is a modified version of [OpenCamera Sensors](https://github.com/prime-slam/OpenCamera-Sensors) (originally Mobile
Robotics Lab, Skoltech; GPL-3.0), which is based on Open Camera by Mark Harman (GPL v3 or later). The combined work is distributed
under GPL-3.0-or-later. The licence text is in [android/LICENSE.md](android/LICENSE.md) and
[android/gpl-3.0.txt](android/gpl-3.0.txt). Upstream attribution and a summary of the changes are in
[android/PUBLIC_EXPORT_NOTES.md](android/PUBLIC_EXPORT_NOTES.md). Open Camera's own notes are in
[android/opencamera_source.txt](android/opencamera_source.txt).

Files inside `android/` that keep their own notices, all Apache-2.0, which is compatible with distribution under GPL-3.0:

- Google Research capture-sync (RecSync) sources, `android/app/src/main/java/com/googleresearch/capturesync/`, keep their
  Apache-2.0 headers.
- AndroidX libraries and Google Material Design icons:
  [android/androidx_LICENSE-2.0.txt](android/androidx_LICENSE-2.0.txt) and
  [android/google_material_design_icons_LICENSE-2.0.txt](android/google_material_design_icons_LICENSE-2.0.txt).
- The Gradle wrapper (`android/gradlew`, `android/gradlew.bat`, `android/gradle/wrapper/`).

## Software and models used but not included

The pipeline calls the projects below. None of their code or weights are copied here. Their licences are summarised in
[LICENSES.md](LICENSES.md). If you use the pipeline in research, cite the projects whose components you actually ran.

- **ComfyUI** (Comfy-Org): host application, including the native TRELLIS.2 and Pixal3D nodes.
- **TRELLIS.2** (Microsoft): 3D generative prior and proposals.
- **Pixal3D** (Tencent ARC Lab): pixel-aligned multi-view 3D generation.
- **DINOv3** (Meta): image conditioner inside TRELLIS.2 and Pixal3D. Built with DINOv3.
- **Depth Anything 3** (ByteDance Seed): dense depth and camera estimates.
- **BiRefNet** (Peng Zheng et al.), via the rembg ONNX conversion: foreground masks.
- **MediaPipe palm detector** via OpenCV Zoo: hand rejection.
- **U²-Net** (Xuebin Qin et al.), via rembg and ComfyUI_essentials: background removal in the unified workflow.
- **MoGe-2** (Microsoft): monocular normals for fidelity refinement.
- **StableNormal** (Stable-X) and **Marigold** (PRS-ETH): held-out evaluation normals only.
- **DINOv2** (Meta): held-out patch-feature similarity only.
- **LPIPS** (Zhang et al.) and **DISTS** (Ding et al.): perceptual metrics.
- **Open3D**, **COLMAP / pycolmap**, **Mitsuba 3 / Dr.Jit**, **trimesh**, **fast-simplification**, **OpenCV**, **NumPy**,
  **SciPy**, **scikit-image**, **Pillow**, **onnxruntime**, **PyTorch**.
- **2D Gaussian Splatting** (Huang et al.) with `diff-surfel-rasterization` and `simple-knn` (Inria/MPII Gaussian-Splatting
  License; non-commercial): optional `2dgs_tsdf` dense mode only.
- **SAM 2** (Meta), **LightGlue** and **ALIKED**: only in the archived duck study under `studies/duck_prepared/`.
