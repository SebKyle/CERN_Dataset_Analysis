"""Download the CERT Insider Threat r4.2 dataset from Kaggle into data/data_raw.

The dataset is public, so no Kaggle API token is needed. Files are downloaded one
at a time so a partial run can be resumed: files already on disk with the expected
size are skipped.

Command line:
    python src/download_data.py                      # everything (~16 GB)
    python src/download_data.py --skip http          # everything except http.csv (~1.7 GB)
    python src/download_data.py --only logon device ldap answers

From a notebook:
    from download_data import download_dataset
    paths = download_dataset(skip=["http"])
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

DATASET = "andrihjonior/cert-insider-threat-dataset-r4-2"
LIST_URL = f"https://www.kaggle.com/api/v1/datasets/list/{DATASET}?pageSize=200"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "data_raw"

# Logical groups -> predicate on the path inside the Kaggle dataset.
GROUPS = {
    "logon": lambda p: p == "r4.2/logon.csv",
    "device": lambda p: p == "r4.2/device.csv",
    "file": lambda p: p == "r4.2/file.csv",
    "email": lambda p: p == "r4.2/email.csv",
    "http": lambda p: p == "r4.2/http.csv",
    "psychometric": lambda p: p == "r4.2/psychometric.csv",
    "ldap": lambda p: p.startswith("r4.2/LDAP/"),
    "answers": lambda p: p.startswith("answers/"),
    "docs": lambda p: p in ("r4.2/readme.txt", "r4.2/license.txt"),
}


def list_remote_files() -> dict[str, int]:
    """Return {path_in_dataset: size_in_bytes} for every file in the Kaggle dataset."""
    with urllib.request.urlopen(LIST_URL, timeout=60) as resp:
        payload = json.load(resp)
    return {f["name"]: int(f["totalBytes"]) for f in payload.get("datasetFiles", [])}


def select_files(remote: dict[str, int], only=None, skip=None) -> dict[str, int]:
    """Filter the remote listing down to the requested groups."""
    unknown = set(only or []) | set(skip or [])
    unknown -= GROUPS.keys()
    if unknown:
        raise ValueError(f"Unknown group(s) {sorted(unknown)}; choose from {sorted(GROUPS)}")

    groups = list(only) if only else list(GROUPS)
    groups = [g for g in groups if g not in set(skip or [])]
    return {p: s for p, s in remote.items() if any(GROUPS[g](p) for g in groups)}


def _fmt(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024 or unit == "GB":
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024


def download_dataset(dest: str | Path = RAW_DIR, only=None, skip=None, force: bool = False) -> Path:
    """Download (or resume downloading) the selected parts of the dataset.

    Args:
        dest: Output directory. Files land at dest/r4.2/... and dest/answers/...
        only: Group names to download (default: all). See GROUPS.
        skip: Group names to exclude, e.g. ["http"] for a lighter dev setup.
        force: Re-download files even if they already exist with the right size.

    Returns:
        The destination directory.
    """
    import kagglehub  # imported here so `--help` works before dependencies are installed

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    wanted = select_files(list_remote_files(), only=only, skip=skip)
    todo = {
        p: s for p, s in wanted.items()
        if force or not (dest / p).exists() or (dest / p).stat().st_size != s
    }

    print(f"{len(wanted)} files selected ({_fmt(sum(wanted.values()))}); "
          f"{len(wanted) - len(todo)} already present, {len(todo)} to download ({_fmt(sum(todo.values()))}).")
    if not todo:
        return dest

    free = shutil.disk_usage(dest).free
    # Large files may arrive zipped and get extracted, so leave headroom.
    if free < sum(todo.values()) * 1.2:
        raise OSError(f"Not enough disk space in {dest}: need ~{_fmt(sum(todo.values()) * 1.2)}, have {_fmt(free)}.")

    # Small files first so the labels/LDAP are usable even if the big logs are interrupted.
    for i, (path, size) in enumerate(sorted(todo.items(), key=lambda kv: kv[1]), 1):
        print(f"[{i}/{len(todo)}] {path} ({_fmt(size)})")
        kagglehub.dataset_download(DATASET, path=path, output_dir=str(dest), force_download=True)
        got = (dest / path).stat().st_size
        if got != size:
            print(f"  warning: expected {size} bytes, got {got}", file=sys.stderr)

    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=str(RAW_DIR), help="output directory (default: data/data_raw)")
    parser.add_argument("--only", nargs="+", metavar="GROUP", help=f"groups to download: {', '.join(GROUPS)}")
    parser.add_argument("--skip", nargs="+", metavar="GROUP", help="groups to exclude, e.g. --skip http")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()
    download_dataset(args.dest, only=args.only, skip=args.skip, force=args.force)


if __name__ == "__main__":
    main()
