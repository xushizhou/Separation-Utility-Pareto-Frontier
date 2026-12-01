#!/usr/bin/env python3
"""Verify CelebA and resume the original notebook's frozen ResNet18 embeddings.

No dataset subsampling or training-setting change is made. The compact cache
stores each embedding once and the exact StratifiedKFold indices, instead of
serializing five duplicated object arrays. Download with curl -C - into ROOT;
the ZIP and annotation checksums must match torchvision's original CelebA files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import zlib

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torchvision import models, transforms
from torchvision.datasets.folder import default_loader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED_MD5 = {
    "img_align_celeba.zip": "00d2c5bc6d35e252742224ab0c1e8fcb",
    "list_attr_celeba.txt": "75e246fa4810816ffd6ee81facbd244c",
}
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
CACHE_FORMAT = "celeba_original_compact_v1"


def hashes(path):
    hs = {name: hashlib.new(name) for name in ("md5", "sha256")}
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            for h in hs.values():
                h.update(chunk)
    return {name: h.hexdigest() for name, h in hs.items()}


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def read_attributes(path):
    with Path(path).open() as stream:
        n = int(stream.readline())
        names = stream.readline().strip().split()
        rows = [line.strip().split() for line in stream]
    if len(rows) != n or len(names) != 40 or any(len(row) != 41 for row in rows):
        raise ValueError("CelebA annotation dimensions differ from the original dataset")
    files = [row[0] for row in rows]
    if files != [f"{i:06d}.jpg" for i in range(1, n + 1)]:
        raise ValueError("CelebA annotation image order is not the original numeric order")
    attrs = np.array([row[1:] for row in rows], dtype=np.int64)
    if not np.isin(attrs, [-1, 1]).all():
        raise ValueError("Unexpected attribute value")
    attrs = (attrs + 1) // 2
    y = attrs[:, names.index("Smiling")].reshape(-1, 1)
    z = attrs[:, names.index("Male")].reshape(-1, 1)
    return files, y, z


def original_model_and_transform(device="cpu"):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return net, preprocess


def original_indices(X, y):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y.ravel()))


def write_compact_cache(path, X, y, z):
    arrays = {"cache_format": np.array(CACHE_FORMAT), "X": X, "Y": y, "Z": z}
    for k, (tr, te) in enumerate(original_indices(X, y)):
        arrays[f"train_{k}"], arrays[f"test_{k}"] = tr, te
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def verify_and_extract(root, manifest):
    archive = root / "celeba/img_align_celeba.zip"
    attributes = root / "list_attr_celeba.txt"
    for path in (archive, attributes):
        digest = hashes(path)
        if digest["md5"] != EXPECTED_MD5[path.name]:
            raise ValueError(f"Checksum mismatch for {path}: {digest}")
        manifest["downloads"][path.name].update({"path": str(path), "bytes": path.stat().st_size,
                                                   **digest, "official_md5_match": True})
    files, y, z = read_attributes(attributes)
    if len(files) != 202599:
        raise ValueError(f"Expected 202599 images, got {len(files)}")
    with zipfile.ZipFile(archive) as zipped:
        entries = {v.filename: v for v in zipped.infolist() if not v.is_dir()}
        expected = {f"img_align_celeba/{f}" for f in files}
        if set(entries) != expected:
            raise ValueError("Archive and annotations do not contain the same 202599 image names")
        destination = root / "celeba"
        (destination / "img_align_celeba").mkdir(parents=True, exist_ok=True)
        for i, filename in enumerate(files):
            member = entries[f"img_align_celeba/{filename}"]
            target = destination / member.filename
            if target.exists() and target.stat().st_size == member.file_size:
                if zlib.crc32(target.read_bytes()) == member.CRC:
                    continue
            data = zipped.read(member)  # ZIP CRC checked by zipfile.
            tmp = target.with_suffix(".jpg.tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
            if (i + 1) % 20000 == 0:
                print(f"Extracted {i + 1}/{len(files)}", flush=True)
    manifest["image_count"] = len(files)
    manifest["annotation_archive_alignment"] = "exact ordered filenames; all extracted image CRCs verified"
    return files, y, z


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", choices=("cpu", "mps"), default=None,
                    help="Default matches notebook: MPS when available, otherwise CPU.")
    args = ap.parse_args()
    root, cache = args.root.resolve(), args.cache.resolve()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested original MPS device is unavailable in this execution environment")
    manifest_path = root / "preparation_manifest.json"
    manifest = {
        "dataset": "CelebA", "purpose": "original notebook reproduction",
        "official_page": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "checksum_source": "https://github.com/pytorch/vision/blob/main/torchvision/datasets/celeba.py",
        "official_download_attempt": "Google Drive image and attribute URLs returned Quota exceeded on 2026-10-25",
        "official_urls": {
            "img_align_celeba.zip": "https://drive.google.com/uc?id=0B7EVK8r0v71pZjFTYXZWM3FlRnM",
            "list_attr_celeba.txt": "https://drive.google.com/uc?id=0B7EVK8r0v71pblRyaVFSWGxPY0U",
        },
        "downloads": {
            "img_align_celeba.zip": {"source": "https://cseweb.ucsd.edu/~weijian/static/datasets/celeba/img_align_celeba.zip"},
            "list_attr_celeba.txt": {"source": "https://ftp.mi.fu-berlin.de/pub/cmb-data/celeba/list_attr_celeba.txt"},
        },
        "settings": {"target": "Smiling", "sensitive": "Male", "n_folds": 5,
                     "stratification": "Y only", "shuffle": True, "seed": 42,
                     "backbone": "resnet18", "weights": "IMAGENET1K_V1",
                     "feature_dim": 512, "feature_dtype": "float32", "batch_size": 128,
                     "device": device, "threads": args.threads,
                     "transforms": "Resize(256), CenterCrop(224), ToTensor(), Normalize([.485,.456,.406],[.229,.224,.225])"},
        "implementation_sha256": hashes(__file__)["sha256"],
        "original_cell_sha256": hashlib.sha256(json.loads((ROOT / "paperrepro/_orig_data_cells.json").read_text())["celeba"]["source"].encode()).hexdigest(),
        "torch_version": torch.__version__, "started_at_unix": time.time(), "pid": os.getpid(),
        "cache_path": str(cache), "status": "verifying_dataset",
    }
    atomic_json(manifest_path, manifest)
    files, y, z = verify_and_extract(root, manifest)
    weights_path = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    net, preprocess = original_model_and_transform(device)
    weights_hash = hashes(weights_path)["sha256"]
    if weights_hash != WEIGHTS_SHA256:
        raise ValueError("ResNet18 pretrained weights hash differs from the original ImageNet checkpoint")
    manifest["weights"] = {"path": str(weights_path), "sha256": weights_hash,
                           "source": "https://download.pytorch.org/models/resnet18-f37072fd.pth"}
    manifest["status"] = "embedding"
    atomic_json(manifest_path, manifest)
    progress_path = cache.with_suffix(".progress.json")
    mmap_path = cache.with_suffix(".features.mmp")
    identity = {"attribute_sha256": manifest["downloads"]["list_attr_celeba.txt"]["sha256"],
                "archive_md5": EXPECTED_MD5["img_align_celeba.zip"], "weights_sha256": weights_hash,
                "settings": manifest["settings"], "implementation_sha256": manifest["implementation_sha256"]}
    start = 0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["identity"] != identity:
            raise ValueError("Cannot resume features after a preparation configuration change")
        start = int(progress["completed_rows"])
        if start != len(files) and start % 128:
            raise ValueError("Feature checkpoint is not at an original batch boundary")
    feats = np.memmap(mmap_path, mode="r+" if start else "w+", shape=(len(files), 512), dtype="float32")
    began, initial = time.monotonic(), start
    print(f"Embedding start {start}/{len(files)}; pid={os.getpid()}; device={device}; threads={args.threads}", flush=True)
    with torch.no_grad():
        for start in range(start, len(files), 128):
            end = min(start + 128, len(files))
            paths = [root / "celeba/img_align_celeba" / name for name in files[start:end]]
            batch = torch.stack([preprocess(default_loader(str(path))) for path in paths]).to(device)
            feats[start:end] = net(batch).cpu().numpy()
            if not np.isfinite(feats[start:end]).all():
                raise ValueError(f"Nonfinite embeddings at rows {start}:{end}")
            feats.flush()
            atomic_json(progress_path, {"identity": identity, "completed_rows": end,
                                       "total_rows": len(files), "updated_at_unix": time.time(), "pid": os.getpid()})
            if start == initial or (end // 128) % 10 == 0 or end == len(files):
                elapsed = time.monotonic() - began
                rate = (end - initial) / max(elapsed, 1e-6)
                print(f"Embedded {end}/{len(files)}; {rate:.2f} images/s; remaining {(len(files)-end)/max(rate,1e-6)/60:.1f} min", flush=True)
    write_compact_cache(cache, np.asarray(feats), y, z)
    manifest["cache"] = {"format": CACHE_FORMAT, "bytes": cache.stat().st_size, **hashes(cache)}
    manifest["folds"] = [{"fold": k, "train_n": len(tr), "test_n": len(te),
                          "train_indices_sha256": hashlib.sha256(tr.tobytes()).hexdigest(),
                          "test_indices_sha256": hashlib.sha256(te.tobytes()).hexdigest()}
                         for k, (tr, te) in enumerate(original_indices(feats, y))]
    manifest["status"] = "complete"
    manifest["completed_at_unix"] = time.time()
    atomic_json(manifest_path, manifest)
    print(f"Complete: {cache}; {cache.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
