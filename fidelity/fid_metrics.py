"""Anti-blob image/normal/edge metrics. Pure functions on crops; torch models are loaded lazily via Perceptual."""
import cv2
import numpy as np

# Frozen thresholds (hashed with the benchmark code).
S = dict(
    edge_sigma=1.5,
    # Edges are rank-based (density-matched): an absolute gradient threshold is meaningless across estimators whose
    # outputs are far smoother than a rendered mesh, so every map keeps its strongest `edge_frac` of interior pixels.
    edge_frac=0.05,             # fraction of interior pixels kept as edge candidates (before thinning)
    hf_frac=0.15,               # fraction of valid pixels treated as high-frequency regions for hf_err_med
    interior_erode_px=8,
    band_s1=1.5, band_s2=6.0,
    mid_s1=3.0, mid_s2=12.0,
    agree_deg=30.0,
    f_tols=(1, 2, 4),
    pyr_levels=4,
)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def wmedian(x, w):
    if x.size == 0:
        return float("nan")
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float("nan")
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def contour(m):
    m8 = m.astype(np.uint8)
    return cv2.morphologyEx(m8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0


def edge_f(pred, gt, tols=S["f_tols"]):
    """Boundary F-score at several pixel tolerances plus symmetric chamfer (px) between two boolean edge maps."""
    out = {}
    if pred.sum() == 0 or gt.sum() == 0:
        for t in tols:
            out[f"f{t}"] = 0.0 if (pred.sum() or gt.sum()) else float("nan")
        out["chamfer"] = float("nan")
        return out
    dg = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 3)
    a, b = dg[pred], dp[gt]
    for t in tols:
        p, r = float((a <= t).mean()), float((b <= t).mean())
        out[f"f{t}"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    out["chamfer"] = float(0.5 * (a.mean() + b.mean()))
    return out


def silhouette_metrics(sil, mask):
    inter, uni = (sil & mask).sum(), (sil | mask).sum()
    out = dict(iou=float(inter / max(uni, 1)))
    f = edge_f(contour(sil), contour(mask))
    out.update({f"sil_{k}": v for k, v in f.items()})
    return out


def nconv(x, m, sigma):
    """Normalised (masked) Gaussian convolution; x may be HxW or HxWxC."""
    m = m.astype(np.float32)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    if x.ndim == 2:
        num = cv2.GaussianBlur(x * m, (0, 0), sigma)
        return num / np.maximum(den, 1e-6)
    num = cv2.GaussianBlur(x * m[..., None], (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None]


def thin(binary):
    from skimage.morphology import skeletonize
    return skeletonize(binary)


def grad_mag_vec(n, valid, sigma=S["edge_sigma"]):
    ns = nconv(n.astype(np.float32), valid, sigma)
    g = 0
    for c in range(ns.shape[-1]):
        gx = cv2.Sobel(ns[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(ns[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8
        g = g + gx * gx + gy * gy
    return np.sqrt(g)


def grad_mag_scalar(z, valid, sigma=S["edge_sigma"]):
    zs = nconv(z.astype(np.float32), valid, sigma)
    gx = cv2.Sobel(zs, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(zs, cv2.CV_32F, 0, 1, ksize=3) / 8
    return np.hypot(gx, gy)


def top_frac(g, region, frac):
    """Boolean map of the strongest `frac` of `g` inside `region` (empty when the region is too small)."""
    out = np.zeros(g.shape, bool)
    if region.sum() < 200:
        return out
    t = np.quantile(g[region], 1 - frac)
    return region & (g >= t) & (g > 0)


def interior(mask, px=S["interior_erode_px"]):
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def normal_metrics(n_c, hit, nA, vA, nB, vB, gt_mask, hl, roi=None):
    """Normal agreement against two independent estimators (never fitted), weighted by their mutual agreement.

    n_c: candidate normals (HxWx3, camera frame); nA/nB estimator normals; vA/vB their validity masks.
    """
    inter = interior(gt_mask & hit)
    valid = inter & vA & vB & ~hl
    if roi is not None:
        valid_roi = valid & roi
    ab = angle_deg(nA, nB)
    w = np.clip(1 - ab / S["agree_deg"], 0, 1) * valid
    out = {}
    out["valid_px"] = int(valid.sum())
    if valid.sum() < 200:
        return out | {"ok": False}
    out["ok"] = True
    out["floor_AB_med_deg"] = wmedian(ab[valid], w[valid] + 1e-9)
    gradE = grad_mag_vec(unit(nA + nB), valid | (gt_mask & vA & vB))
    hfm = top_frac(gradE, valid, S["hf_frac"])
    out["hf_px"] = int(hfm.sum())
    for name, ne in (("A", nA), ("B", nB)):
        e = angle_deg(n_c, ne)
        out[f"err_med_{name}"] = wmedian(e[valid], w[valid] + 1e-9)
        out[f"err_mean_{name}"] = float((e[valid] * w[valid]).sum() / max(w[valid].sum(), 1e-9))
        out[f"lt11_{name}"] = float(((e < 11.25) * w)[valid].sum() / max(w[valid].sum(), 1e-9))
        out[f"lt22_{name}"] = float(((e < 22.5) * w)[valid].sum() / max(w[valid].sum(), 1e-9))
        if hfm.sum() > 100:
            out[f"hf_err_med_{name}"] = wmedian(e[hfm], w[hfm] + 1e-9)
        if roi is not None and valid_roi.sum() > 100:
            out[f"roi_err_med_{name}"] = wmedian(e[valid_roi], w[valid_roi] + 1e-9)
    out["err_med"] = 0.5 * (out["err_med_A"] + out["err_med_B"])
    if "hf_err_med_A" in out:
        out["hf_err_med"] = 0.5 * (out["hf_err_med_A"] + out["hf_err_med_B"])
    # band-passed vector correlation: does the candidate carry the *right* fine detail?
    vv = valid
    for tag, s1, s2 in (("", S["band_s1"], S["band_s2"]), ("mid_", S["mid_s1"], S["mid_s2"])):
        def bp(n, s1=s1, s2=s2):
            return nconv(n, vv, s1) - nconv(n, vv, s2)
        bc = bp(n_c)
        for name, ne in (("A", nA), ("B", nB)):
            be = bp(ne)
            num = (w[..., None] * bc * be).sum()
            den = np.sqrt((w[..., None] * bc ** 2).sum() * (w[..., None] * be ** 2).sum()) + 1e-12
            out[f"{tag}hf_corr_{name}"] = float(num / den)
            out[f"{tag}hf_energy_ratio_{name}"] = float((w[..., None] * bc ** 2).sum() / ((w[..., None] * be ** 2).sum() + 1e-12))
        out[f"{tag}hf_corr"] = 0.5 * (out[f"{tag}hf_corr_A"] + out[f"{tag}hf_corr_B"])
        out[f"{tag}hf_energy_ratio_n"] = 0.5 * (out[f"{tag}hf_energy_ratio_A"] + out[f"{tag}hf_energy_ratio_B"])
    # internal normal-edge agreement: strongest edges of each map; ground truth = edges both estimators agree on
    eA = thin(top_frac(grad_mag_vec(nA, vA & gt_mask), inter & vA, S["edge_frac"])) & inter
    eB = thin(top_frac(grad_mag_vec(nB, vB & gt_mask), inter & vB, S["edge_frac"])) & inter
    gt_e = eA & (cv2.dilate(eB.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ec = thin(top_frac(grad_mag_vec(n_c, hit & gt_mask), inter & hit, S["edge_frac"])) & inter
    ef = edge_f(ec, gt_e)
    out.update({f"nedge_{k}": v for k, v in ef.items()})
    out["nedge_gt_px"] = int(gt_e.sum())
    out["nedge_pred_px"] = int(ec.sum())
    return out


def depth_edge_metrics(z_c, hit, z_est, v_est, gt_mask):
    """Scale-invariant: edges of log-depth (a pure scale change leaves gradients of log z unchanged)."""
    inter = interior(gt_mask & hit)
    valid = inter & v_est & np.isfinite(z_est) & (z_est > 0)
    if valid.sum() < 200:
        return {"ok": False}
    lc = np.log(np.where(hit, z_c, 1.0))
    le = np.log(np.where(valid, z_est, 1.0))
    ec = thin(top_frac(grad_mag_scalar(lc, hit & gt_mask), inter & hit, S["edge_frac"])) & inter
    ee = thin(top_frac(grad_mag_scalar(le, v_est & gt_mask), inter & v_est, S["edge_frac"])) & inter
    out = {f"dedge_{k}": v for k, v in edge_f(ec, ee).items()}
    out["dedge_ok"] = True
    out["dedge_gt_px"] = int(ee.sum())
    return out


# ---------------- photo / reprojection-composite metrics ----------------

def lap_energy(gray, mask, levels=S["pyr_levels"]):
    out = []
    cur, m = gray.astype(np.float32), mask.astype(np.float32)
    for _ in range(levels):
        low = cv2.GaussianBlur(cur, (0, 0), 1.0)
        band = cur - low
        out.append(float((band ** 2 * m).sum() / max(m.sum(), 1)))
        cur = cv2.pyrDown(low)
        m = cv2.resize(m, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_AREA)
        m = (m > 0.99).astype(np.float32)
    return out


def hf_energy_ratio(comp, photo, mask):
    ec = lap_energy(cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY), mask)
    ep = lap_energy(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), mask)
    return [c / max(p, 1e-9) for c, p in zip(ec, ep)]


def grad_ssim(comp, photo, mask):
    from skimage.metrics import structural_similarity as ssim
    def gm(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)
    a, b = gm(comp), gm(photo)
    _, smap = ssim(a, b, win_size=7, data_range=float(max(a.max(), b.max(), 1.0)), full=True)
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return float(smap[m].mean()) if m.any() else float("nan")


class Perceptual:
    """LPIPS(alex), DISTS and DINOv2 patch similarity on masked crops. Models load on first use.

    Every call runs under the shared CUDA0 lock so benchmark scoring never overlaps another heavy GPU job.
    """

    def __init__(self, device="cuda", dino_name="facebook/dinov2-small", lock_wait=14400):
        self.device = device
        self.dino_name = dino_name
        self.lock_wait = lock_wait
        self._lp = self._di = self._dn = None

    def lock(self):
        from fid_env import gpu_lock
        return gpu_lock(self.lock_wait)

    def session(self):
        """Context manager: hold the CUDA0 lock, put models on the GPU, and park them on the CPU afterwards."""
        import contextlib

        @contextlib.contextmanager
        def cm():
            import torch
            with self.lock():
                for m in (self._lp, self._di, self._dn):
                    if m is not None:
                        m.to(self.device)
                try:
                    yield self
                finally:
                    for m in (self._lp, self._di, self._dn):
                        if m is not None:
                            m.to("cpu")
                    torch.cuda.empty_cache()
        return cm()

    def _t(self, bgr):
        import torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(self.device)

    def lpips_dists(self, a, b):
        import torch
        if self._lp is None:
            import lpips
            from DISTS_pytorch import DISTS
            self._lp = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
            self._di = DISTS().to(self.device).eval()
        with torch.no_grad():
            ta, tb = self._t(a), self._t(b)
            lp = float(self._lp(ta * 2 - 1, tb * 2 - 1).mean())
            ds = float(self._di(ta, tb).mean())
        return lp, ds

    def dino_sim(self, a, b, mask):
        import torch
        if self._dn is None:
            from transformers import AutoModel
            self._dn = AutoModel.from_pretrained(self.dino_name).to(self.device).eval().half()
        h, w = a.shape[:2]
        h14, w14 = h // 14 * 14, w // 14 * 14
        a, b, mask = a[:h14, :w14], b[:h14, :w14], mask[:h14, :w14]
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            fs = []
            for im in (a, b):
                t = ((self._t(im) - mean) / std).half()
                tok = self._dn(pixel_values=t).last_hidden_state[:, 1:]
                fs.append(torch.nn.functional.normalize(tok.float(), dim=-1))
            sim = (fs[0] * fs[1]).sum(-1).reshape(h14 // 14, w14 // 14).cpu().numpy()
        pm = cv2.resize(mask.astype(np.float32), (w14 // 14, h14 // 14), interpolation=cv2.INTER_AREA) > 0.75
        return float(sim[pm].mean()) if pm.any() else float("nan")


def photo_metrics(comp, photo, valid, perc, tight_pad=16):
    """comp/photo are BGR uint8 crops; valid = object pixels where the composite is defined."""
    ys, xs = np.nonzero(valid)
    if len(ys) < 400:
        return {"ok": False}
    y0, y1 = max(ys.min() - tight_pad, 0), ys.max() + tight_pad
    x0, x1 = max(xs.min() - tight_pad, 0), xs.max() + tight_pad
    y1, x1 = min(y1, comp.shape[0]), min(x1, comp.shape[1])
    c, p, m = comp[y0:y1, x0:x1].copy(), photo[y0:y1, x0:x1].copy(), valid[y0:y1, x0:x1]
    fill = np.array([128, 128, 128], np.uint8)
    c[~m], p[~m] = fill, fill
    out = {"ok": True}
    out["lpips"], out["dists"] = perc.lpips_dists(c, p)
    out["dino_sim"] = perc.dino_sim(c, p, m)
    out["grad_ssim"] = grad_ssim(c, p, m)
    ratios = hf_energy_ratio(c, p, m)
    for k, r in enumerate(ratios):
        out[f"hf_ratio_l{k}"] = r
    out["hf_ratio_log_abs"] = float(np.mean(np.abs(np.log(np.maximum(ratios[:3], 1e-6)))))
    return out
