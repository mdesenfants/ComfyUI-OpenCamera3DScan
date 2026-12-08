# Hardware

## Tested machine

One Windows PC with an **NVIDIA RTX 3060 12 GB** (12,288 MiB) and WSL2 for 2DGS. Nothing else has been tested.
A GPU with less memory may work for some routes (see the table), but we have no evidence for that.

## Measured peak VRAM

Whole-device peaks include other applications that were using the GPU at the time (about 1.5–2.6 GB).

| Workload | Peak | Time |
| --- | --- | --- |
| DA3-SMALL, 24 views at 504 px | 2,961 MiB | – |
| 2DGS, 10,000 iterations, resolution ÷ 4 (24 ETH3D views) | 11,694 MiB | 2,300 s |
| 2DGS TSDF mesh, 512 grid | 6,591 MiB | 135 s |
| Full dense route in ComfyUI (RGB fallback, 24 frames) | 7,419 MiB | 327 s |
| Dense node smoke in ComfyUI (1,000 iterations) | 6,584 MiB | 331 s |
| Pixal3D, 4 views (INT8) | 8,856 MiB | 53 s |
| TRELLIS.2 INT8, 1024³, per generation | 9.3–9.4 GiB device (6.7 GB reserved by PyTorch) | ~95 s |
| TRELLIS.2 INT8, 1536³ | 11,204 MiB device | 365 s |
| TRELLIS.2 BF16, 1024³, with offload | 9.5 GiB device (3.09 GB offloaded) | ~130 s |

For the DA3 + Open3D TSDF backend, see [DENSE_BACKENDS.md](DENSE_BACKENDS.md).

## INT8 by default, BF16 as an option

The workflows use the INT8-ConvRot checkpoints, which fit a 12 GB card without offload. The BF16 TRELLIS.2 checkpoint
(10.3 GB) only fits with ComfyUI's partial offload: start ComfyUI with `--reserve-vram 3.5`, because 1.0 ran out
of memory. On the duck benchmark, BF16 was about 1.3× slower and showed no measurable fidelity gain.
See [FIDELITY.md](FIDELITY.md).

## Memory budget and the GPU lock

The full-suite and fidelity workers share one lock file, so only one heavy GPU job runs at a time. By default it
is `%TEMP%\comfy-opencamera-consensus-cuda0.lock`; set `gpu.lock_file` in the config to change it. Each worker
samples whole-device memory and stops **its own** process if it exceeds the budget. The budget is `max_vram_mib`
on the node, or `gpu.cap_mib` in the config (default 11,776 MiB). Lower it if your display or other applications
need more memory.

The lock does not cover the Pixal3D/TRELLIS core nodes or the dense node, which ComfyUI runs itself. Don't queue
those while a full-suite job is running.

## Disk

| Item | Size |
| --- | --- |
| Pixal3D INT8 model + DINOv3-L + shape and texture VAEs (what the workflows load) | ~8.8 GB |
| TRELLIS.2 INT8 (BF16 option) | 5.3 GB (10.3 GB) |
| DA3 runtime (PyTorch, CUDA wheels) | several GB |
| 2DGS runtime in WSL | several GB |
| One dense run (24 ETH3D frames, 10k iterations) | hundreds of MB; the TSDF mesh alone was 220 MB |

Full-suite job folders keep every stage so that they can resume. Delete old `output/orbit_jobs/` folders when you
no longer need them.
