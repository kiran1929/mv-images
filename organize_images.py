#!/usr/bin/env python3
"""
Automated Image Analysis, Clustering, and Organization.

Scans `Sources/` (or `sources/`) recursively, analyzes visual content using
perceptual hashing and multi-feature descriptors (HSV color histogram, spatial
color layout, and gradient orientation histograms), clusters visually similar
images, copies them into `images/<6-CHAR-CODE>/` folders, and writes
`projects.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import string
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dct
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
CODE_ALPHABET = string.ascii_uppercase + string.digits
CODE_LENGTH = 6
DISTANCE_THRESHOLD = 0.08
NEAR_DUP_HASH_THRESHOLD = 6


def find_source_dir(root: Path) -> Path:
    for candidate in ("sources", "Sources"):
        p = root / candidate
        if p.is_dir():
            return p
    raise FileNotFoundError("Neither 'sources' nor 'Sources' directory found in project root.")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def compute_phash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    dct_coeff = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    low_freq = dct_coeff[:hash_size, :hash_size]
    med = np.median(low_freq[1:, 1:]) if hash_size > 1 else np.median(low_freq)
    bits = (low_freq > med).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_visual_features(img: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    rgb = img.convert("RGB")
    hsv = rgb.convert("HSV")

    # 1. HSV color histogram (8 x 4 x 4 = 128 dims)
    hsv_small = np.asarray(hsv.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
    h_bins = (hsv_small[:, :, 0].astype(np.int32) * 8) // 256
    s_bins = (hsv_small[:, :, 1].astype(np.int32) * 4) // 256
    v_bins = (hsv_small[:, :, 2].astype(np.int32) * 4) // 256
    flat_idx = h_bins * 16 + s_bins * 4 + v_bins
    hist = np.bincount(flat_idx.ravel(), minlength=128).astype(np.float32)
    hist /= np.linalg.norm(hist) + 1e-8

    # 2. Spatial color layout (4x4 grid mean RGB = 48 dims)
    grid_rgb = np.asarray(rgb.resize((4, 4), Image.Resampling.BILINEAR), dtype=np.float32).flatten() / 255.0
    grid_rgb /= np.linalg.norm(grid_rgb) + 1e-8

    # 3. Gradient orientation histogram (2x2 cells x 8 bins = 32 dims)
    gray = np.asarray(rgb.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)  # [0, 1]
    ang_bins = np.clip((ang * 8).astype(np.int32), 0, 7)

    hog_feats = []
    for cy in range(2):
        for cx in range(2):
            cell_mag = mag[cy * 32 : (cy + 1) * 32, cx * 32 : (cx + 1) * 32]
            cell_ang = ang_bins[cy * 32 : (cy + 1) * 32, cx * 32 : (cx + 1) * 32]
            cell_hist = np.bincount(cell_ang.ravel(), weights=cell_mag.ravel(), minlength=8).astype(np.float32)
            hog_feats.append(cell_hist)
    hog = np.concatenate(hog_feats)
    hog /= np.linalg.norm(hog) + 1e-8

    # Weighted concatenation
    feature = np.concatenate([hist * 0.45, grid_rgb * 0.25, hog * 0.30])
    feature /= np.linalg.norm(feature) + 1e-8

    # Dominant color name & brightness
    mean_rgb = np.asarray(rgb.resize((32, 32)), dtype=np.float32).mean(axis=(0, 1))
    brightness = float(gray.mean() / 255.0)
    color_label = classify_color(mean_rgb)

    meta = {
        "dominant_color": color_label,
        "mean_rgb": [round(float(c), 1) for c in mean_rgb],
        "brightness": round(brightness, 3),
    }
    return feature, meta


def classify_color(rgb: np.ndarray) -> str:
    r, g, b = rgb
    if r > 200 and g > 200 and b > 200:
        return "white/ivory"
    if r < 60 and g < 60 and b < 60:
        return "black/charcoal"
    if abs(r - g) < 18 and abs(g - b) < 18:
        return "neutral/gray"
    if r >= g and r >= b:
        if g > 150 and b < 110:
            return "yellow/gold"
        if g > 110 and b > 110:
            return "blush/pink"
        return "red/coral"
    if g >= r and g >= b:
        if b > 130:
            return "mint/aqua"
        return "green/emerald"
    if r > 130:
        return "lavender/purple"
    return "blue/navy"


def generate_unique_code(existing_codes: set[str], rng: random.Random) -> str:
    while True:
        code = "".join(rng.choices(CODE_ALPHABET, k=CODE_LENGTH))
        if code not in existing_codes:
            existing_codes.add(code)
            return code


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze, cluster, and organize images.")
    parser.add_argument("--source", default=None, help="Source directory (default: sources/Sources)")
    parser.add_argument("--dest", default="images", help="Destination images directory (default: images)")
    parser.add_argument("--output-json", default="projects.json", help="Output JSON file (default: projects.json)")
    args = parser.parse_args()

    root = Path.cwd()
    source_dir = (root / args.source) if args.source else find_source_dir(root)
    images_dir = root / args.dest
    images_dir.mkdir(parents=True, exist_ok=True)
    projects_path = root / args.output_json

    # Load existing projects.json if present for idempotency
    existing_data: dict[str, Any] = {}
    existing_source_to_code: dict[str, str] = {}
    used_codes: set[str] = set()
    if projects_path.exists():
        try:
            existing_data = json.loads(projects_path.read_text(encoding="utf-8"))
            for folder in existing_data.get("projects", []):
                code = folder.get("code")
                if code:
                    used_codes.add(code)
                for img_meta in folder.get("image_metadata", []):
                    src = img_meta.get("source_path")
                    dst = img_meta.get("destination_path")
                    if src and dst and (root / dst).exists():
                        existing_source_to_code[src] = code
        except Exception:
            existing_data = {}

    # Scan all files in Sources
    all_files = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )

    records: list[dict[str, Any]] = []
    features: list[np.ndarray] = []
    skipped_files: list[dict[str, str]] = []

    for path in all_files:
        rel_src = path.relative_to(root).as_posix()
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            skipped_files.append({"source_path": rel_src, "reason": f"Unsupported file format: {ext}"})
            continue
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                width, height = im.size
                dhash = compute_dhash(im)
                phash = compute_phash(im)
                feat, vis_meta = extract_visual_features(im)
        except Exception as exc:
            skipped_files.append({"source_path": rel_src, "reason": f"Corrupted or unreadable image: {exc}"})
            continue

        sha256 = compute_sha256(path)
        file_size = path.stat().st_size
        orientation = "square" if abs(width - height) <= 20 else ("portrait" if height > width else "landscape")

        records.append({
            "original_filename": path.name,
            "source_path": rel_src,
            "dimensions": {"width": width, "height": height},
            "orientation": orientation,
            "file_size": file_size,
            "sha256": sha256,
            "dhash": f"{dhash:016x}",
            "phash": f"{phash:016x}",
            "_dhash_int": dhash,
            "_phash_int": phash,
            "visual_analysis": vis_meta,
        })
        features.append(feat)

    if not records:
        print("No valid images found.")
        return

    feat_matrix = np.vstack(features)

    # Detect exact & near duplicates
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_sha: dict[str, int] = {}
    duplicates_detected = 0
    for i, rec in enumerate(records):
        sha = rec["sha256"]
        if sha in seen_sha:
            canon = seen_sha[sha]
            rec["is_duplicate"] = True
            rec["duplicate_of"] = records[canon]["source_path"]
            union(canon, i)
            duplicates_detected += 1
        else:
            seen_sha[sha] = i
            rec["is_duplicate"] = False
            rec["duplicate_of"] = None

    # Near-duplicate check via perceptual hashes
    for i in range(n):
        if records[i]["is_duplicate"]:
            continue
        for j in range(i + 1, n):
            if records[j]["is_duplicate"]:
                continue
            dh = hamming_distance(records[i]["_dhash_int"], records[j]["_dhash_int"])
            ph = hamming_distance(records[i]["_phash_int"], records[j]["_phash_int"])
            if dh <= NEAR_DUP_HASH_THRESHOLD or ph <= NEAR_DUP_HASH_THRESHOLD:
                records[j]["is_duplicate"] = True
                records[j]["duplicate_of"] = records[i]["source_path"]
                union(i, j)
                duplicates_detected += 1

    # Cluster using AgglomerativeClustering on visual features
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="complete",
        distance_threshold=DISTANCE_THRESHOLD,
    )
    raw_labels = clustering.fit_predict(feat_matrix)

    # Ensure near-duplicates share the same cluster label
    for i in range(n):
        root_i = find(i)
        raw_labels[i] = raw_labels[root_i]

    # Group indices by cluster
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(raw_labels):
        clusters[int(lbl)].append(idx)

    # Sort clusters deterministically by first source_path
    sorted_clusters = sorted(clusters.items(), key=lambda kv: records[kv[1][0]]["source_path"])

    rng = random.Random()
    sim_matrix = cosine_similarity(feat_matrix)

    projects_list: list[dict[str, Any]] = []
    for cluster_idx, (lbl, indices) in enumerate(sorted_clusters):
        # Reuse existing code if all/most images already mapped, else generate new
        existing_codes_for_cluster = [
            existing_source_to_code[records[i]["source_path"]]
            for i in indices
            if records[i]["source_path"] in existing_source_to_code
        ]
        if existing_codes_for_cluster:
            code = Counter(existing_codes_for_cluster).most_common(1)[0][0]
            used_codes.add(code)
        else:
            code = generate_unique_code(used_codes, rng)

        dest_folder = images_dir / code
        dest_folder.mkdir(parents=True, exist_ok=True)

        # Compute cluster centroid similarity
        if len(indices) > 1:
            sub_sim = sim_matrix[np.ix_(indices, indices)]
            avg_sim = float((sub_sim.sum() - len(indices)) / (len(indices) * (len(indices) - 1)))
        else:
            avg_sim = 1.0

        # Summarize category & description
        colors = Counter(records[i]["visual_analysis"]["dominant_color"] for i in indices)
        top_color = colors.most_common(1)[0][0]
        orientations = Counter(records[i]["orientation"] for i in indices)
        top_orient = orientations.most_common(1)[0][0]

        category = f"{top_color.replace('/', ' ').title()} ({top_orient.title()})"
        description = (
            f"Cluster of {len(indices)} visually similar {top_orient} image(s) "
            f"with predominantly {top_color} tones (avg cosine similarity: {avg_sim:.3f})."
        )

        image_paths: list[str] = []
        image_metadata: list[dict[str, Any]] = []
        used_filenames: set[str] = set()

        for i in indices:
            rec = records[i]
            src_path = root / rec["source_path"]
            fname = rec["original_filename"]
            if fname in used_filenames:
                stem = Path(fname).stem
                suffix = Path(fname).suffix
                counter = 1
                while f"{stem}_{counter}{suffix}" in used_filenames:
                    counter += 1
                fname = f"{stem}_{counter}{suffix}"
            used_filenames.add(fname)

            dst_path = dest_folder / fname
            rel_dst = dst_path.relative_to(root).as_posix()
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

            if len(indices) > 1:
                sim_to_group = float((sim_matrix[i, indices].sum() - 1.0) / (len(indices) - 1))
            else:
                sim_to_group = 1.0

            image_paths.append(rel_dst)
            image_metadata.append({
                "original_filename": rec["original_filename"],
                "source_path": rec["source_path"],
                "destination_path": rel_dst,
                "dimensions": rec["dimensions"],
                "orientation": rec["orientation"],
                "file_size": rec["file_size"],
                "sha256": rec["sha256"],
                "dhash": rec["dhash"],
                "phash": rec["phash"],
                "cluster_id": cluster_idx,
                "similarity_score": round(sim_to_group, 4),
                "is_duplicate": rec["is_duplicate"],
                "duplicate_of": rec["duplicate_of"],
                "visual_analysis": rec["visual_analysis"],
            })

        projects_list.append({
            "code": code,
            "category": category,
            "description": description,
            "image_count": len(image_paths),
            "images": image_paths,
            "image_metadata": image_metadata,
        })

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_images_scanned": len(all_files),
            "total_images_grouped": len(records),
            "total_folders_created": len(projects_list),
            "duplicates_detected": duplicates_detected,
            "skipped_files_count": len(skipped_files),
        },
        "skipped_files": skipped_files,
        "projects": projects_list,
    }

    projects_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
