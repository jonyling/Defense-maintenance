"""Dataset helpers for MVTec AD, VisA PCB, and MPDD (download, layout, listing)."""

from __future__ import annotations

import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable

from PIL import Image

from src.config import (
    CATEGORIES,
    CATEGORY_SOURCE,
    COLLECTED_DIR,
    DATA_DIR,
    MPDD_CATEGORIES,
    MPDD_DIR,
    MVTEC_CATEGORIES,
    MVTEC_DIR,
    VISA_CATEGORIES,
    VISA_DIR,
)

MVTEC_HF_REPO = "ProgrammerGnome/MVTecAD"
MVTEC_HF_FILE = "mvtec_anomaly_detection.tar.xz"
VISA_HF_REPO = "imaadd05/visa-anomaly-detection"
MPDD_HF_REPO = "meksamiao/mpdd"
MPDD_HF_FILE = "MPDD.zip"

VISA_TRAIN_FRACTION = 0.8
VISA_MAX_NORMAL = 150
VISA_MAX_ANOMALY = 100


def category_root(category: str) -> Path:
    """
    Where a category's MVTec-style train/test tree lives.

    Anything not in the public proxy taxonomy is an operator-collected category,
    which is how a new part gets added during a study.
    """
    source = CATEGORY_SOURCE.get(category)
    if source == "visa":
        return VISA_DIR / category
    if source == "mpdd":
        return MPDD_DIR / category
    if source == "mvtec":
        return MVTEC_DIR / category
    return COLLECTED_DIR / category


def _has_train_good(root: Path) -> bool:
    good = root / "train" / "good"
    return good.exists() and any(good.iterdir())


def _mvtec_present(category: str) -> bool:
    return _has_train_good(MVTEC_DIR / category)


def download_mvtec(categories: Iterable[str] | None = None, force: bool = False) -> Path:
    """Download the MVTec AD archive (HF mirror) and extract selected categories."""
    categories = [c for c in (categories or MVTEC_CATEGORIES) if c in MVTEC_CATEGORIES]
    MVTEC_DIR.mkdir(parents=True, exist_ok=True)
    archives_dir = DATA_DIR / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    missing = [c for c in categories if force or not _mvtec_present(c)]
    if not missing:
        print(f"MVTec categories already present under {MVTEC_DIR}")
        return MVTEC_DIR

    archive = archives_dir / MVTEC_HF_FILE
    if force or not archive.exists():
        from huggingface_hub import hf_hub_download

        print(f"Downloading {MVTEC_HF_FILE} from hf://datasets/{MVTEC_HF_REPO} ...")
        archive = Path(
            hf_hub_download(
                repo_id=MVTEC_HF_REPO,
                filename=MVTEC_HF_FILE,
                repo_type="dataset",
                local_dir=str(archives_dir),
            )
        )

    print(f"Extracting {missing} ...")
    with tarfile.open(archive, "r:xz") as tar:
        members = [m for m in tar.getmembers() if m.name.split("/", 1)[0] in missing]
        tar.extractall(path=MVTEC_DIR, members=members)

    for cat in missing:
        if not _mvtec_present(cat):
            raise RuntimeError(f"Extraction failed for MVTec category '{cat}'")
        print(f"[ok] mvtec/{cat}")
    return MVTEC_DIR


def _visa_present(category: str) -> bool:
    return _has_train_good(VISA_DIR / category)


def download_visa(categories: Iterable[str] | None = None, force: bool = False) -> Path:
    """Download selected VisA categories and convert to MVTec-style layout."""
    categories = [c for c in (categories or VISA_CATEGORIES) if c in VISA_CATEGORIES]
    VISA_DIR.mkdir(parents=True, exist_ok=True)

    missing = [c for c in categories if force or not _visa_present(c)]
    if not missing:
        print(f"VisA categories already present under {VISA_DIR}")
        return VISA_DIR

    from huggingface_hub import list_repo_files

    raw_root = DATA_DIR / "visa_raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    all_files = list_repo_files(VISA_HF_REPO, repo_type="dataset")

    for cat in missing:
        normal = [f for f in all_files if f.startswith(f"{cat}/Data/Images/Normal/")]
        anomaly = [f for f in all_files if f.startswith(f"{cat}/Data/Images/Anomaly/")]
        wanted = sorted(normal)[:VISA_MAX_NORMAL] + sorted(anomaly)[:VISA_MAX_ANOMALY]
        print(f"Downloading VisA/{cat}: {len(wanted)} files ...")
        _fetch_files(wanted, raw_root)
        _convert_visa_category(raw_root / cat, VISA_DIR / cat)
        if not _visa_present(cat):
            raise RuntimeError(f"Conversion failed for VisA category '{cat}'")
        print(f"[ok] visa/{cat}")
    return VISA_DIR


def _fetch_files(files: list[str], local_dir: Path, max_retries: int = 6) -> None:
    """Download files one by one with backoff (public mirror rate-limits bursts)."""
    import time

    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    for name in tqdm(files, desc="visa"):
        target = local_dir / name
        if target.exists():
            continue
        delay = 2.0
        for attempt in range(max_retries):
            try:
                hf_hub_download(
                    repo_id=VISA_HF_REPO,
                    filename=name,
                    repo_type="dataset",
                    local_dir=str(local_dir),
                )
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == max_retries - 1:
                    raise
                if "429" in str(exc) or "Too Many Requests" in str(exc):
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                else:
                    time.sleep(1.0)


def _convert_visa_category(src: Path, dest: Path) -> None:
    """VisA Normal/Anomaly folders -> MVTec-style train/good, test/good, test/anomaly."""
    normal = sorted((src / "Data" / "Images" / "Normal").glob("*.*"))
    anomaly = sorted((src / "Data" / "Images" / "Anomaly").glob("*.*"))
    if not normal:
        raise FileNotFoundError(f"No VisA normal images under {src}")

    n_train = int(len(normal) * VISA_TRAIN_FRACTION)
    train_good = normal[:n_train]
    test_good = normal[n_train:]

    for split_dir, files in (
        (dest / "train" / "good", train_good),
        (dest / "test" / "good", test_good),
        (dest / "test" / "anomaly", anomaly),
    ):
        split_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            target = split_dir / f.name
            if not target.exists():
                shutil.copy2(f, target)


def _mpdd_present(category: str) -> bool:
    return _has_train_good(MPDD_DIR / category)


def download_mpdd(categories: Iterable[str] | None = None, force: bool = False) -> Path:
    """
    Download MPDD (metal parts defect detection) and normalise to MVTec layout.

    Source: hf://datasets/meksamiao/mpdd (MPDD.zip mirror of the Brno MPDD release).
    """
    wanted = [c for c in (categories or MPDD_CATEGORIES) if c in MPDD_CATEGORIES]
    MPDD_DIR.mkdir(parents=True, exist_ok=True)
    archives_dir = DATA_DIR / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    missing = [c for c in wanted if force or not _mpdd_present(c)]
    if not missing and all(_mpdd_present(c) for c in wanted):
        print(f"MPDD categories already present under {MPDD_DIR}")
        return MPDD_DIR

    archive = archives_dir / MPDD_HF_FILE
    if force or not archive.exists():
        from huggingface_hub import hf_hub_download

        print(f"Downloading {MPDD_HF_FILE} from hf://datasets/{MPDD_HF_REPO} ...")
        archive = Path(
            hf_hub_download(
                repo_id=MPDD_HF_REPO,
                filename=MPDD_HF_FILE,
                repo_type="dataset",
                local_dir=str(archives_dir),
            )
        )

    extract_root = DATA_DIR / "mpdd_raw"
    if force and extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    marker = extract_root / ".extracted"
    if force or not marker.exists():
        print(f"Extracting {archive.name} ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_root)
        marker.write_text("ok", encoding="utf-8")

    # MPDD zip layouts vary; find per-category train/test (or OK/NG) trees.
    discovered = _discover_mpdd_categories(extract_root)
    if not discovered:
        raise RuntimeError(f"Could not locate MPDD categories under {extract_root}")

    for cat in missing or wanted:
        src = discovered.get(cat)
        if src is None:
            # tolerate unknown names if the zip uses different labels
            print(f"[skip] mpdd/{cat} not in archive (have: {sorted(discovered)})")
            continue
        _convert_mpdd_category(src, MPDD_DIR / cat)
        if not _mpdd_present(cat):
            raise RuntimeError(f"Conversion failed for MPDD category '{cat}'")
        print(f"[ok] mpdd/{cat}")
    return MPDD_DIR


def _discover_mpdd_categories(root: Path) -> dict[str, Path]:
    """
    Return {category_name: path_to_category_root} for MPDD trees that already
    look like MVTec (train/good + test/...) or OK/NG style.
    """
    found: dict[str, Path] = {}
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        name = path.name
        # Classic MPDD / anomalib layout
        if (path / "train" / "good").exists() or (path / "train" / "OK").exists():
            found[name] = path
            continue
        if (path / "OK").exists() and (path / "NG").exists():
            found[name] = path
    return found


def _convert_mpdd_category(src: Path, dest: Path) -> None:
    """Normalise an MPDD category folder into train/good + test/{good,anomaly*}."""
    if dest.exists() and _has_train_good(dest):
        return

    # Case A: already MVTec-like
    train_good = src / "train" / "good"
    if not train_good.exists():
        train_good = src / "train" / "OK"
    test_root = src / "test"

    if train_good.exists() and test_root.exists():
        for split_src, split_dst_name in ((train_good, "train/good"),):
            out = dest / split_dst_name
            out.mkdir(parents=True, exist_ok=True)
            for f in _image_files(split_src):
                shutil.copy2(f, out / f.name)
        for sub in sorted(test_root.iterdir()):
            if not sub.is_dir():
                continue
            label = "good" if sub.name.lower() in {"good", "ok"} else sub.name
            out = dest / "test" / label
            out.mkdir(parents=True, exist_ok=True)
            for f in _image_files(sub):
                shutil.copy2(f, out / f.name)
        return

    # Case B: flat OK / NG
    ok = src / "OK"
    ng = src / "NG"
    if ok.exists():
        normals = _image_files(ok)
        n_train = max(1, int(len(normals) * 0.8))
        for f in normals[:n_train]:
            out = dest / "train" / "good"
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f.name)
        for f in normals[n_train:]:
            out = dest / "test" / "good"
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f.name)
        if ng.exists():
            out = dest / "test" / "anomaly"
            out.mkdir(parents=True, exist_ok=True)
            for f in _image_files(ng):
                shutil.copy2(f, out / f.name)
        return

    raise FileNotFoundError(f"Unrecognised MPDD layout at {src}")


def _image_files(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )


def download_all(categories: Iterable[str] | None = None, force: bool = False) -> None:
    cats = list(categories or CATEGORIES)
    mvtec = [c for c in cats if CATEGORY_SOURCE.get(c) == "mvtec"]
    visa = [c for c in cats if CATEGORY_SOURCE.get(c) == "visa"]
    mpdd = [c for c in cats if CATEGORY_SOURCE.get(c) == "mpdd"]
    if mvtec:
        download_mvtec(mvtec, force=force)
    if visa:
        download_visa(visa, force=force)
    if mpdd:
        try:
            download_mpdd(mpdd, force=force)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] MPDD download/convert failed ({exc}). Continuing without MPDD.")


def list_images(category: str, split: str = "train", defect: str = "good") -> list[Path]:
    """
    Images for one split, or an empty list if that split does not exist.

    Absence is normal, not an error: an operator-collected category starts with only
    train/good and grows a test split as defects are confirmed. Callers that need
    images present must check — see categories_with_data().
    """
    root = category_root(category) / split
    if not root.is_dir():
        return []

    def _glob(folder: Path) -> list[Path]:
        if not folder.is_dir():
            return []
        return sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )

    if split == "train":
        return _glob(root / "good")
    if defect == "*":
        out: list[Path] = []
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                out.extend(_glob(sub))
        return out
    return _glob(root / defect)


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def test_label(path: Path) -> int:
    return 0 if path.parent.name == "good" else 1


def category_defect_types(category: str) -> list[str]:
    test_root = category_root(category) / "test"
    if not test_root.exists():
        return []
    return sorted(d.name for d in test_root.iterdir() if d.is_dir() and d.name != "good")


def all_categories() -> list[str]:
    """Public proxy taxonomy plus every operator-collected category, in that order."""
    from src.pipeline.collect import collected_categories

    extra = [c for c in collected_categories() if c not in CATEGORIES]
    return list(CATEGORIES) + extra


def train_normal_paths(category: str) -> tuple[list[Path], list[Path]]:
    """Defect-free training images as (public, collected-pool)."""
    from src.pipeline.collect import collected_normal_split

    public = list_images(category, "train", "good") if category in CATEGORY_SOURCE else []
    pool, _held = collected_normal_split(category)
    return public, pool


def test_normal_paths(category: str) -> list[Path]:
    """Held-out collected goods first, then public test normals."""
    from src.pipeline.collect import collected_normal_split

    _pool, held = collected_normal_split(category)
    return held + list_images(category, "test", "good")


def test_defect_paths(category: str) -> list[Path]:
    """Collected defects first, then public test defects."""
    from src.pipeline.collect import LABEL_DEFECT, list_collected

    public = [p for p in list_images(category, "test", "*") if p.parent.name != "good"]
    return list_collected(category, LABEL_DEFECT) + public


def split_train_calibration(
    category: str, max_train: int, max_calib: int
) -> tuple[list[Path], list[Path]]:
    """Split defect-free images into non-overlapping bank and calibration sets."""
    public, collected = train_normal_paths(category)
    ordered = collected + public
    bank = ordered[:max_train] if max_train else ordered
    calib = ordered[len(bank) : len(bank) + max_calib] if max_calib else []
    return bank, calib


def categories_with_data(categories: Iterable[str] | None = None) -> list[str]:
    """Categories with defect-free training images (even before a bank exists)."""
    return [
        c
        for c in (categories or all_categories())
        if any(len(part) for part in train_normal_paths(c))
    ]


def available_categories() -> list[str]:
    """Categories with both training images and a PatchCore memory bank."""
    from src.config import CHECKPOINTS_DIR

    return [
        c
        for c in categories_with_data()
        if (CHECKPOINTS_DIR / c / "memory_bank.npy").exists()
    ]
