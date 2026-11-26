#!/usr/bin/env python3
"""
Build `unified/` containing only images that appear (exact or visually similar)
in BOTH `catalogue/images/` and `scrapper/images/`, grouped into
`unified/images/<6-CHAR-CODE>/` with `unified/projects.json`.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics.pairwise import cosine_similarity

from organize_images import (
    CODE_LENGTH,
    NEAR_DUP_HASH_THRESHOLD,
    SUPPORTED_EXTENSIONS,
    compute_dhash,
    compute_phash,
    compute_sha256,
    extract_visual_features,
    generate_unique_code,
    hamming_distance,
)

CROSS_SIM_THRESHOLD = 0.92


def scan_images(folder: Path, origin: str, root: Path) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    records: list[dict[str, Any]] = []
    features: list[np.ndarray] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                width, height = im.size
                dhash = compute_dhash(im)
                phash = compute_phash(im)
                feat, vis_meta = extract_visual_features(im)
        except Exception:
            continue

        records.append({
            "origin": origin,
            "original_filename": path.name,
            "source_path": path.relative_to(root).as_posix(),
            "dimensions": {"width": width, "height": height},
            "orientation": "square" if abs(width - height) <= 20 else ("portrait" if height > width else "landscape"),
            "file_size": path.stat().st_size,
            "sha256": compute_sha256(path),
            "dhash": f"{dhash:016x}",
            "phash": f"{phash:016x}",
            "_dhash_int": dhash,
            "_phash_int": phash,
            "visual_analysis": vis_meta,
        })
        features.append(feat)
    return records, features


def main() -> None:
    root = Path.cwd()
    cat_dir = root / "catalogue" / "images"
    scr_dir = root / "scrapper" / "images"
    unified_dir = root / "unified"
    unified_images = unified_dir / "images"
    unified_images.mkdir(parents=True, exist_ok=True)
    projects_path = unified_dir / "projects.json"

    cat_recs, cat_feats = scan_images(cat_dir, "catalogue", root)
    scr_recs, scr_feats = scan_images(scr_dir, "scrapper", root)

    if not cat_recs or not scr_recs:
        print("One of the folders has no images.")
        return

    all_recs = cat_recs + scr_recs
    all_feats = np.vstack(cat_feats + scr_feats)
    n_cat = len(cat_recs)
    n_total = len(all_recs)

    # Cross-folder similarity matrix (catalogue x scrapper)
    sim_cross = cosine_similarity(np.vstack(cat_feats), np.vstack(scr_feats))

    # Union-Find to group matched catalogue <-> scrapper images
    parent = list(range(n_total))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_cat):
        ci = cat_recs[i]
        for j in range(len(scr_recs)):
            sj = scr_recs[j]
            is_match = (
                ci["sha256"] == sj["sha256"]
                or hamming_distance(ci["_dhash_int"], sj["_dhash_int"]) <= NEAR_DUP_HASH_THRESHOLD
                or hamming_distance(ci["_phash_int"], sj["_phash_int"]) <= NEAR_DUP_HASH_THRESHOLD
                or sim_cross[i, j] >= CROSS_SIM_THRESHOLD
            )
            if is_match:
                union(i, n_cat + j)

    # Collect components that have BOTH catalogue and scrapper images
    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_total):
        components[find(idx)].append(idx)

    matched_groups = [
        sorted(idxs)
        for idxs in components.values()
        if any(i < n_cat for i in idxs) and any(i >= n_cat for i in idxs)
    ]
    matched_groups.sort(key=lambda idxs: all_recs[idxs[0]]["source_path"])

    rng = random.Random()
    used_codes: set[str] = set()
    sim_all = cosine_similarity(all_feats)
    projects_list: list[dict[str, Any]] = []
    total_copied = 0

    for cluster_idx, idxs in enumerate(matched_groups):
        code = generate_unique_code(used_codes, rng)
        dest_folder = unified_images / code
        dest_folder.mkdir(parents=True, exist_ok=True)

        sub_sim = sim_all[np.ix_(idxs, idxs)]
        avg_sim = float((sub_sim.sum() - len(idxs)) / (len(idxs) * (len(idxs) - 1))) if len(idxs) > 1 else 1.0

        colors = Counter(all_recs[i]["visual_analysis"]["dominant_color"] for i in idxs)
        top_color = colors.most_common(1)[0][0]
        orientations = Counter(all_recs[i]["orientation"] for i in idxs)
        top_orient = orientations.most_common(1)[0][0]

        image_paths: list[str] = []
        image_metadata: list[dict[str, Any]] = []
        used_filenames: set[str] = set()

        for i in idxs:
            rec = all_recs[i]
            src_path = root / rec["source_path"]
            fname = rec["original_filename"]
            if fname in used_filenames:
                stem, suffix = Path(fname).stem, Path(fname).suffix
                c = 1
                while f"{stem}_{c}{suffix}" in used_filenames:
                    c += 1
                fname = f"{stem}_{c}{suffix}"
            used_filenames.add(fname)

            dst_path = dest_folder / fname
            rel_dst = dst_path.relative_to(unified_dir).as_posix()
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)
            total_copied += 1

            sim_to_group = float((sim_all[i, idxs].sum() - 1.0) / (len(idxs) - 1)) if len(idxs) > 1 else 1.0
            image_paths.append(rel_dst)
            image_metadata.append({
                "origin": rec["origin"],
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
                "visual_analysis": rec["visual_analysis"],
            })

        projects_list.append({
            "code": code,
            "category": f"{top_color.replace('/', ' ').title()} ({top_orient.title()})",
            "description": (
                f"Cross-matched cluster of {len(idxs)} image(s) present in both catalogue and scrapper "
                f"(avg cosine similarity: {avg_sim:.3f})."
            ),
            "image_count": len(image_paths),
            "images": image_paths,
            "image_metadata": image_metadata,
        })

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "catalogue_images_scanned": len(cat_recs),
            "scrapper_images_scanned": len(scr_recs),
            "matched_groups_created": len(projects_list),
            "total_matched_images": total_copied,
        },
        "projects": projects_list,
    }
    projects_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
