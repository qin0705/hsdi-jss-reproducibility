#!/usr/bin/env python3
"""Inventory inputs before moving HagDe experiments to HSDI + SPRC.

No training, APK execution, deserialization of pickle objects, feature-value
reads, label-value reads, split changes, or row pairing takes place. NPY headers
and small shape/format members of SciPy sparse NPZ files are inspected. Small
source/config files and a feature manifest are read as plain text.

Python 3.8+; NumPy is the only dependency (already in hagde_original).
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import re
import struct
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SUBSETS = {"train_sample", "test_sample", "attack_sample", "adv_sample",
           "feature", "features", "locked_splits"}
ID_PATTERN = re.compile(
    r"(?:^|[_\-.])(?:hash(?:es)?|sha1|sha256|md5|ids?|names?|filenames?|"
    r"mapping|map|index|indices|vocab(?:ulary)?|columns?|schema)(?:$|[_\-.])",
    re.IGNORECASE,
)
META_EXTENSIONS = {".txt", ".csv", ".tsv", ".json", ".npy", ".npz",
                   ".pkl", ".pickle"}
MAX_SMALL_BYTES = 2 * 1024 * 1024


def within(path, root):
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def walk_files(root):
    """Retain distinct symlink paths; prevent ancestor cycles."""
    pending = [(root, frozenset())]
    while pending:
        directory, ancestors = pending.pop()
        real = str(directory.resolve())
        if real in ancestors:
            continue
        with os.scandir(str(directory)) as stream:
            entries = sorted(stream, key=lambda e: e.name)
        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=True):
                if entry.name not in {"__MACOSX", "__pycache__", ".git"}:
                    pending.append((path, ancestors | {real}))
            elif entry.is_file(follow_symlinks=True) or entry.is_symlink():
                yield path


def npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
    elif version == (3, 0):
        raw = stream.read(4)
        if len(raw) != 4:
            raise ValueError("truncated NPY header length")
        length = struct.unpack("<I", raw)[0]
        if length > MAX_SMALL_BYTES:
            raise ValueError("NPY header exceeds size limit")
        raw = stream.read(length)
        if len(raw) != length:
            raise ValueError("truncated NPY header")
        item = ast.literal_eval(raw.decode("utf-8").strip())
        shape, order = item["shape"], item["fortran_order"]
        dtype = np.lib.format.descr_to_dtype(item["descr"])
    else:
        raise ValueError("unsupported NPY version: {}".format(version))
    return {"shape": [int(n) for n in shape], "dtype": str(dtype),
            "object_dtype": bool(dtype.hasobject), "fortran_order": bool(order)}


def small_member(archive, member):
    info = archive.getinfo(member)
    if info.file_size > MAX_SMALL_BYTES:
        raise ValueError("unexpectedly large sparse metadata member")
    return np.load(io.BytesIO(archive.read(member)), allow_pickle=False)


def array_metadata(path):
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            result = npy_header(stream)
        result["storage"] = "npy"
        return result
    with zipfile.ZipFile(str(path)) as archive:
        headers = {}
        for name in archive.namelist():
            if name.lower().endswith(".npy"):
                with archive.open(name) as stream:
                    headers[name] = npy_header(stream)
        result = {"storage": "npz", "members": headers}
        if {"shape.npy", "format.npy", "data.npy"}.issubset(headers):
            shape = small_member(archive, "shape.npy").reshape(-1)
            if len(shape) != 2 or not np.issubdtype(shape.dtype, np.integer):
                raise ValueError("invalid sparse matrix shape metadata")
            fmt = small_member(archive, "format.npy").reshape(-1)
            if len(fmt) != 1:
                raise ValueError("invalid sparse format metadata")
            fmt = fmt[0]
            if isinstance(fmt, bytes):
                fmt = fmt.decode("ascii")
            result.update(storage="scipy_sparse_npz", shape=[int(x) for x in shape],
                          dtype=headers["data.npy"]["dtype"], sparse_format=str(fmt))
        return result


def classify(path, root):
    rel = path.relative_to(root).as_posix()
    lower = rel.lower()
    parts = lower.split("/")
    subset = next((p for p in parts if p in SUBSETS), "unknown")
    stem = path.stem.lower()
    if re.search(r"(?:^|_)(?:labels?|y)(?:$|_)", stem):
        kind = "label_header_only"
    elif ID_PATTERN.search(stem):
        kind = "possible_id_or_schema"
    elif "hagde_features" in stem or "loss_trajectory" in stem:
        kind = "derived_hagde_features"
    elif "lid_features" in stem or "integrated_feature" in stem:
        kind = "derived_lid_features"
    elif subset in {"train_sample", "test_sample", "attack_sample", "adv_sample"}:
        kind = "upstream_feature_candidate"
    elif subset in {"feature", "features"}:
        kind = "derived_feature_or_cache"
    else:
        kind = "unclassified"
    views = []
    if "drebin" in lower:
        views.append("Drebin")
    if "mamadroid_family" in lower:
        views.append("MaF")
    elif "mamadroid_package" in lower:
        views.append("MaP")
    elif "mamadroid" in lower:
        views.append("MaMaDroid")
    if "apigraph" in lower:
        views.append("APIGraph")
    return {"relative_path": rel, "subset": subset, "kind": kind,
            "representation": "+".join(views) or "unknown"}


def inspect_file(path, root):
    row = classify(path, root)
    row.update(path=str(path), resolved_path=str(path.resolve()),
               status="OK", size_bytes=None)
    try:
        row["size_bytes"] = path.stat().st_size
        row.update(array_metadata(path))
    except Exception as error:
        row.update(status="ERROR", error="{}: {}".format(type(error).__name__, error))
    return row


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def source_evidence(project):
    out = {}
    keywords = re.compile(r"load_npz|np\.load|random\.sample|sample_num\s*=|"
                          r"random\.seed|y_normal\s*=|y_adv\s*=|X\s*=\s*np\.concatenate")
    for name in ("apks.py", "detection_hagDe.py"):
        path = project / name
        if not path.is_file() or path.stat().st_size > MAX_SMALL_BYTES:
            out[name] = {"status": "MISSING_OR_TOO_LARGE"}
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        out[name] = {"status": "OK", "evidence": [
            {"line": i + 1, "text": line.strip()}
            for i, line in enumerate(lines) if keywords.search(line)]}
    return out


def legacy_evidence(root):
    manifest = root / "ablation_manifest_portable.csv"
    result = {"root": str(root), "manifest_found": manifest.is_file(),
              "locked_split_headers": []}
    if manifest.is_file() and manifest.stat().st_size <= MAX_SMALL_BYTES:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            result["manifest_columns"] = list(reader.fieldnames or [])
            result["manifest_rows"] = list(reader)
    for path in sorted((root / "locked_splits").glob("*.npz")):
        result["locked_split_headers"].append(inspect_file(path, root))
    path = root / "locked_splits" / "split_metadata.json"
    result["split_metadata_found"] = path.is_file()
    if path.is_file() and path.stat().st_size <= MAX_SMALL_BYTES:
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            result["split_metadata_keys"] = sorted(meta) if isinstance(meta, dict) else []
            datasets = meta.get("datasets", []) if isinstance(meta, dict) else []
            if isinstance(datasets, list):
                result["split_records"] = [
                    {k: v for k, v in row.items() if k in {
                        "dataset", "n_samples", "labels_sha256", "seed",
                        "sample_ids_sha256", "development_size", "final_test_size"}}
                    for row in datasets if isinstance(row, dict)]
        except (ValueError, OSError) as error:
            result["split_metadata_error"] = str(error)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
                        default=Path("/root/autodl-fs/hagde_original_full/hagDe"))
    parser.add_argument("--legacy-root", type=Path,
                        default=Path("/root/autodl-fs/hagde_mtlt_cada"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    project = args.project_root.expanduser().resolve()
    legacy = args.legacy_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    data_root = project / "dataset"
    if not data_root.is_dir():
        parser.error("dataset directory not found: {}".format(data_root))
    if within(output, project) or within(output, legacy):
        parser.error("output must be outside both source project directories")
    if output.exists() and any(output.iterdir()):
        parser.error("output directory is not empty; choose a new output path")
    output.mkdir(parents=True, exist_ok=True)

    inventory, candidates, errors = [], [], []
    print("Reading array headers; feature and label payloads are not loaded.", flush=True)
    try:
        for path in walk_files(data_root):
            suffix = path.suffix.lower()
            if suffix in {".npy", ".npz"}:
                inventory.append(inspect_file(path, data_root))
                if len(inventory) % 50 == 0:
                    print("Inspected {} array files".format(len(inventory)), flush=True)
            if suffix in META_EXTENSIONS and ID_PATTERN.search(path.stem):
                candidates.append({"path": str(path), "scope": "upstream_dataset",
                                   "evidence": "filename_candidate_only_not_verified"})
    except OSError as error:
        errors.append("directory scan: {}".format(error))
    if legacy.is_dir():
        try:
            for path in walk_files(legacy):
                relative = path.relative_to(legacy)
                if relative.parts[0] in {"results", "logs"}:
                    continue
                if path.suffix.lower() in META_EXTENSIONS and ID_PATTERN.search(path.stem):
                    candidates.append({"path": str(path), "scope": "legacy_project",
                                       "evidence": "filename_candidate_only_not_verified"})
        except OSError as error:
            errors.append("legacy metadata scan: {}".format(error))
    kinds = Counter(row["kind"] for row in inventory)
    ready = [r for r in inventory if r["status"] == "OK"
             and r["kind"] == "upstream_feature_candidate"]
    view_counts = Counter(r["representation"] for r in ready)
    failed_headers = [r for r in inventory if r["status"] != "OK"]
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "proposed_model": "HSDI + shared/private cross-attack risk adaptation (SPRC)",
        "task": "adversarial_example_detection; confirm against source evidence",
        "project_root": str(project), "legacy_root": str(legacy),
        "counts": {"arrays": len(inventory), "header_errors": len(failed_headers),
                   "upstream_candidates": len(ready), "kinds": dict(kinds),
                   "upstream_views": dict(view_counts), "metadata_candidates": len(candidates)},
        "source_evidence": source_evidence(project),
        "legacy": legacy_evidence(legacy),
        "metadata_candidates": candidates,
        "header_errors": failed_headers,
        "scan_errors": errors,
        "training_ready": False,
        "still_to_verify": [
            "Drebin and MaMaDroid rows identify the same APK variant (do not pair by row count).",
            "A parent/origin APK ID links normal samples and attack variants across attack settings.",
            "Feature column names and MaMaDroid state order agree across the attacks to be pooled.",
            "Detector labels are normal-vs-adversarial, distinct from source malware-class labels.",
            "Upstream row indices map exactly to the existing locked detector splits.",
            "All variants of any locked final-test origin remain outside development training.",
        ],
        "policy": {"feature_values_read": False, "label_values_read": False,
                   "final_test_evaluated": False, "input_files_modified": False,
                   "row_pairing_inferred": False, "pickle_objects_loaded": False},
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    write_csv(output / "array_inventory.csv", inventory,
              ["relative_path", "path", "resolved_path", "subset", "kind", "representation",
               "storage", "shape", "dtype", "sparse_format", "size_bytes", "status", "error",
               "members"])
    write_csv(output / "metadata_candidates.csv", candidates, ["path", "scope", "evidence"])
    lines = [
        "HSDI + SPRC 数据接入检查（不训练模型）",
        "原始工程: {}".format(project),
        "数组文件: {}；读取异常: {}".format(len(inventory), len(failed_headers)),
        "上游特征候选: {}".format(len(ready)),
        "各表示: {}".format(json.dumps(dict(view_counts), ensure_ascii=False)),
        "样本ID/特征字典候选文件: {}".format(len(candidates)),
        "锁定划分: {} 个".format(len(report["legacy"]["locked_split_headers"])),
        "未读取特征或标签值；未改动输入和划分；未运行 final-test。",
        "文件存在和维度相同不能证明跨视图样本配对。",
        "需核对 APK 变体ID、原始APK ID、特征列字典以及旧划分行号映射。",
        "原始 train/test 标签可能是恶意/良性标签，不能直接当对抗检测标签。",
        "请返回 hsdi_input_report.zip，用于完成真实数据接入。",
    ]
    if errors:
        lines.extend(errors)
    text = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(text, encoding="utf-8")
    archive_path = output / "hsdi_input_report.zip"
    with zipfile.ZipFile(str(archive_path), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("report.json", "array_inventory.csv", "metadata_candidates.csv", "summary.txt"):
            archive.write(str(output / name), arcname=name)
    print(text, flush=True)
    print("报告: {}".format(archive_path), flush=True)
    return 1 if errors or failed_headers else 0


if __name__ == "__main__":
    sys.exit(main())
