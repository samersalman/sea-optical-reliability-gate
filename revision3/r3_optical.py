"""Revision 3, post hoc and exploratory: image-derived color-channel, illumination, spatial-detail and
noise descriptors per acquisition domain, from the processed RGB frames of the public SEA release.

These are descriptors of stored video frames. They are not calibrated radiometric, spectral or camera
measurements. Nothing here changes the locked gate.

    python r3_optical.py --v1 ../v1 --data <folder that holds "Spine endoscopic atlas">

Writes out/r3_descriptors.parquet (one row per annotated frame with a detected field of view) and
out/r3_check.json (agreement of the recomputed 11 optical metrics with v1/derived/optics.parquet).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
HF_CUT = 64          # cycles per canvas width (512 px): the "fine detail" band starts here
RINGS = (("centre", 0.0, 1 / 3), ("middle", 1 / 3, 2 / 3), ("rim", 2 / 3, 1.0))


def linearise(v):
    """sRGB decoding of gamma-encoded values in 0-1."""
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def descriptors(canvas, disk):
    out = {}
    lin = linearise(canvas)
    means = lin[disk].mean(axis=0)
    for k, c in enumerate("rgb"):
        out[f"mean_{c}"] = float(canvas[..., k][disk].mean())
        out[f"chroma_{c}"] = float(means[k] / max(means.sum(), 1e-9))
    out["log_rg"] = float(np.log((means[0] + 1e-6) / (means[1] + 1e-6)))
    out["log_bg"] = float(np.log((means[2] + 1e-6) / (means[1] + 1e-6)))

    y = canvas @ LUMA
    size = y.shape[0]
    c = (size - 1) / 2.0
    yy, xx = np.indices(y.shape)
    rn = np.hypot(xx - c, yy - c) / np.sqrt(disk.sum() / np.pi)
    for name, lo, hi in RINGS:
        out[f"lum_{name}"] = float(y[disk & (rn >= lo) & (rn < hi)].mean())
    out["rim_to_centre"] = float(out["lum_rim"] / max(out["lum_centre"], 1e-6))

    side = int(np.floor(2 * np.sqrt(disk.sum() / np.pi) / np.sqrt(2))) - 2      # square inside the disk
    a = (size - side) // 2
    sq = y[a:a + side, a:a + side].astype(np.float64)
    win = np.outer(np.hanning(side), np.hanning(side))
    power = np.abs(np.fft.fft2((sq - sq.mean()) * win)) ** 2
    f = np.fft.fftfreq(side) * size                                             # cycles per canvas width
    rad = np.hypot(*np.meshgrid(f, f))
    total = power[rad > 0].sum()
    out["fine_detail_share"] = float(power[rad >= HF_CUT].sum() / total) if total > 0 else np.nan

    # Immerkaer (1996) fast noise estimate, restricted to the eroded disk
    kern = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = np.abs(cv2.filter2D(y.astype(np.float32), cv2.CV_32F, kern))
    inner = cv2.erode(disk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out["noise_sigma"] = float(np.sqrt(np.pi / 2) / 6.0 * resp[inner].mean())
    return out


def work(job):
    v1, path, row = job
    sys.path.insert(0, str(Path(v1) / "python"))
    import common
    import fov
    import optics_lib
    cv2.setNumThreads(1)
    canvas, disk = fov.canonical_canvas(common.read_image(path), row)
    rec = {"frame_id": row["frame_id"], **descriptors(canvas, disk)}
    rec.update({f"chk_{k}": v for k, v in optics_lib.compute_metrics(canvas, disk).items()})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    v1 = Path(args.v1).resolve()
    der = v1 / "derived"
    man = pd.read_parquet(der / "manifest.parquet")
    man = man[man.labeled]
    fovt = pd.read_parquet(der / "fov.parquet")
    d = man.merge(fovt, on="frame_id", validate="one_to_one")
    d = d[d.fov_found]
    if args.limit:
        d = d.groupby("domain").head(args.limit)
    jobs = [(str(v1), str(Path(args.data) / r.image_path),
             dict(frame_id=r.frame_id, fov_cx=r.fov_cx, fov_cy=r.fov_cy, fov_r=r.fov_r)) for r in d.itertuples()]
    with ProcessPoolExecutor(args.workers) as ex:
        recs = list(ex.map(work, jobs, chunksize=25))
    res = pd.DataFrame(recs)

    stored = pd.read_parquet(der / "optics.parquet").set_index("frame_id").loc[res.frame_id]
    check = {}
    for col in [c for c in res.columns if c.startswith("chk_")]:
        check[col[4:]] = float(np.nanmax(np.abs(res[col].to_numpy() - stored[col[4:]].to_numpy())))
    res = res.drop(columns=[c for c in res.columns if c.startswith("chk_")])
    OUT.mkdir(exist_ok=True)
    suffix = "_trial" if args.limit else ""
    res.to_parquet(OUT / f"r3_descriptors{suffix}.parquet", index=False)
    json.dump({"n_frames": len(res), "max_abs_difference_from_stored_metrics": check},
              open(OUT / f"r3_check{suffix}.json", "w"), indent=1)
    print(len(res), "frames; worst metric difference", max(check.values()))


if __name__ == "__main__":
    main()
