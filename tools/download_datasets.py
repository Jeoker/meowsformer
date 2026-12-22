"""
Meowsformer — Data Acquisition & Metadata Indexing Pipeline
============================================================
Downloads cat vocalisation corpora from Zenodo, extracts audio assets,
parses the CatMeows naming convention, pre-assigns Valence/Arousal
values, and writes a consolidated ``registry.json``.

Usage::

    python -m tools.download_datasets            # full pipeline
    python -m tools.download_datasets --skip-download  # index only
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional

from loguru import logger

# ──────────────────────────────── paths ─────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
RAW_DATA_DIR = ASSETS_DIR / "raw_data"
AUDIO_DB_DIR = ASSETS_DIR / "audio_db"

CATMEOWS_DIR = RAW_DATA_DIR / "catmeows"
MEOWSIC_DIR = RAW_DATA_DIR / "meowsic"
EXCLUDED_CATMEOWS_DIRS = ("other_vocalizations", "sequences")

REGISTRY_PATH = AUDIO_DB_DIR / "registry.json"

# ──────────────────────────────── DOIs ──────────────────────────────────
CATMEOWS_DOI = "10.5281/zenodo.4007940"
# This Zenodo record holds only the Meowsic conference paper (a PDF), no audio,
# so it contributes no samples to the registry.
MEOWSIC_DOI = "10.5281/zenodo.3245999"

# ───────────────────── Valence / Arousal presets ────────────────────────
#   Food     → positive anticipation, high arousal
#   Isolation → negative distress, moderately high arousal
#   Brushing  → neutral baseline (per-individual variation injected later)
CONTEXT_VA_PRESETS: dict[str, dict[str, float]] = {
    "F": {"valence": 0.5, "arousal": 0.9},
    "I": {"valence": -0.8, "arousal": 0.7},
    "B": {"valence": 0.0, "arousal": 0.5},   # overridden per individual
}

# ───────────────────── code → label mappings ────────────────────────────
CONTEXT_LABELS: dict[str, str] = {
    "B": "Brushing",
    "F": "Food",
    "I": "Isolation",
}

BREED_LABELS: dict[str, str] = {
    "MC": "Maine Coon",
    "EU": "European Shorthair",
}

SEX_LABELS: dict[str, str] = {
    "FN": "Female Neutered",
    "FI": "Female Intact",
    "MN": "Male Neutered",
    "MI": "Male Intact",
}

# ───────────── CatMeows filename regex ──────────────────────────────────
# Documented convention: C_NNNNN_BB_SS_OOOOO_RXX
# Actual files use alphanumeric IDs and plain-numeric recordings, e.g.:
#   B_ANI01_MC_FN_SIM01_101.wav      (standard)
#   I_BLE01_EU_FN_DEL01_1SEQ1.wav    (sequence variant)
CATMEOWS_PATTERN = re.compile(
    r"^(?P<context>[BFI])_"
    r"(?P<cat_id>[A-Za-z]+\d+)_"
    r"(?P<breed>[A-Z]{2})_"
    r"(?P<sex>[A-Z]{2})_"
    r"(?P<name>[A-Za-z]+\d+)_"
    r"(?P<recording>\d+(?:SEQ\d+)?)$"
)

# ════════════════════════════════════════════════════════════════════════
#  Helper utilities
# ════════════════════════════════════════════════════════════════════════


def ensure_directories() -> None:
    """Create the full directory tree required by the pipeline."""
    for directory in (CATMEOWS_DIR, MEOWSIC_DIR, AUDIO_DB_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        logger.info("Ensured directory: {}", directory)


def brushing_va_for_individual(cat_id: str) -> dict[str, float]:
    """Return a deterministic but per-cat Valence/Arousal for *Brushing*.

    Uses a stable hash so values look "random" yet are reproducible
    for the same ``cat_id`` string (e.g. ``"ANI01"``).
    """
    # deterministic hash: sum of ord values × Knuth constant
    KNUTH_CONST = 2654435761
    raw = sum(ord(c) for c in cat_id)
    hashed = (raw * KNUTH_CONST) % (2**32)
    t = (hashed % 1000) / 1000.0          # normalise → [0, 1)
    return {
        "valence": round(-0.2 + t * 0.6, 2),   # range −0.20 … +0.40
        "arousal": round(0.3 + t * 0.4, 2),     # range  0.30 …  0.70
    }


# ════════════════════════════════════════════════════════════════════════
#  Download
# ════════════════════════════════════════════════════════════════════════


def download_zenodo_dataset(doi: str, output_dir: Path) -> bool:
    """Download a Zenodo record via ``zenodo_get``.

    Returns ``True`` on success, ``False`` otherwise.
    """
    logger.info("⬇  Downloading DOI {} → {}", doi, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            ["zenodo_get", "-d", doi, "-o", str(output_dir)],
            capture_output=True,
            text=True,
            timeout=1200,  # 20-minute safety net for large files
        )
        if result.returncode != 0:
            logger.error("zenodo_get stderr:\n{}", result.stderr)
            return False
        logger.success("Download complete for DOI {}", doi)
        return True

    except FileNotFoundError:
        logger.error(
            "zenodo_get not found. Install with: pip install zenodo-get"
        )
        return False
    except subprocess.TimeoutExpired:
        logger.error("Download timed out for DOI {}", doi)
        return False


# ════════════════════════════════════════════════════════════════════════
#  Archive extraction
# ════════════════════════════════════════════════════════════════════════


def _validate_archive_member_path(member_name: str, dest_root: Path) -> Path:
    """Validate that an archive member resolves strictly inside ``dest_root``."""
    normalized = member_name.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        raise ValueError(f"Unsafe absolute archive path: {member_name!r}")

    posix_path = PurePosixPath(normalized)
    win_path = PureWindowsPath(member_name)
    if posix_path.is_absolute() or win_path.is_absolute() or win_path.drive:
        raise ValueError(f"Unsafe rooted archive path: {member_name!r}")

    if any(part == ".." for part in posix_path.parts):
        raise ValueError(f"Path traversal detected in archive member: {member_name!r}")

    resolved = (dest_root / normalized).resolve()
    try:
        resolved.relative_to(dest_root)
    except ValueError as exc:
        raise ValueError(
            f"Archive member escapes target directory: {member_name!r}"
        ) from exc
    return resolved


def _safe_extract_zip(zf: zipfile.ZipFile, target_dir: Path) -> None:
    """Safely extract a ZIP archive, rejecting path traversal and symlinks."""
    dest_root = target_dir.resolve()
    validated: list[tuple[zipfile.ZipInfo, Path]] = []

    for info in zf.infolist():
        mode = (info.external_attr >> 16) & 0o170000
        if mode == stat.S_IFLNK:
            raise ValueError(f"Symlink entry rejected in ZIP: {info.filename!r}")
        dest_path = _validate_archive_member_path(info.filename, dest_root)
        validated.append((info, dest_path))

    for info, dest_path in validated:
        if info.is_dir():
            dest_path.mkdir(parents=True, exist_ok=True)
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _safe_extract_tar(tf: tarfile.TarFile, target_dir: Path) -> None:
    """Safely extract a TAR archive, rejecting traversal, links, and special files."""
    dest_root = target_dir.resolve()
    members = tf.getmembers()

    for member in members:
        if (
            member.issym()
            or member.islnk()
            or member.isdev()
            or member.ischr()
            or member.isblk()
            or member.isfifo()
        ):
            raise ValueError(f"Unsafe non-file TAR entry rejected: {member.name!r}")
        _validate_archive_member_path(member.name, dest_root)

    try:
        tf.extractall(dest_root, members=members, filter="data")
    except TypeError:
        tf.extractall(dest_root, members=members)


def extract_archives(target_dir: Path) -> int:
    """Safely extract all ``.zip`` and ``.tar.gz`` archives found in *target_dir*.

    Rejects unsafe archives containing path traversal, absolute paths,
    symlinks/hard links, or special device files.
    Returns the number of archives successfully extracted.
    """
    extracted = 0

    for archive in sorted(target_dir.iterdir()):
        if archive.suffix == ".zip":
            logger.info("Extracting ZIP: {}", archive.name)
            try:
                with zipfile.ZipFile(archive, "r") as zf:
                    _safe_extract_zip(zf, target_dir)
                extracted += 1
            except (zipfile.BadZipFile, ValueError) as exc:
                logger.warning("Unsafe or bad ZIP — skipping {} ({})", archive.name, exc)

        elif archive.name.endswith(".tar.gz") or archive.name.endswith(".tgz"):
            logger.info("Extracting TAR: {}", archive.name)
            try:
                with tarfile.open(archive, "r:gz") as tf:
                    _safe_extract_tar(tf, target_dir)
                extracted += 1
            except (tarfile.TarError, ValueError) as exc:
                logger.warning("Unsafe or bad TAR — skipping {} ({})", archive.name, exc)

    logger.info("Extracted {} archive(s) in {}", extracted, target_dir)
    return extracted


# ════════════════════════════════════════════════════════════════════════
#  WAV collection
# ════════════════════════════════════════════════════════════════════════


def collect_wav_files(source_dir: Path) -> list[Path]:
    """Recursively gather all ``.wav`` files under *source_dir*."""
    if not source_dir.exists():
        logger.warning("Source directory does not exist: {}", source_dir)
        return []
    wavs = sorted(source_dir.rglob("*.wav"))
    logger.info("Found {} .wav file(s) in {}", len(wavs), source_dir)
    return wavs


# ════════════════════════════════════════════════════════════════════════
#  Filename parsing
# ════════════════════════════════════════════════════════════════════════


def parse_catmeows_filename(filename: str) -> Optional[dict[str, Any]]:
    """Parse a CatMeows filename and return structured metadata.

    Naming convention ``C_NNNNN_BB_SS_OOOOO_RXX``:

    * **C**       — Context: ``B`` (Brushing), ``F`` (Food), ``I`` (Isolation)
    * **NNNNN**   — Cat's unique ID, stored as ``cat_id``
    * **BB**      — Breed: ``MC`` (Maine Coon), ``EU`` (European Shorthair)
    * **SS**      — Sex / neuter status (e.g. ``FN``, ``MI``)
    * **OOOOO**   — Cat owner's unique ID, stored as ``cat_name``; one owner
      can have several cats, so this field does not identify a cat
    * **RXX**     — Recording session ``R`` and vocalisation counter ``XX``

    Returns ``None`` when the filename does not match the pattern.
    """
    stem = Path(filename).stem
    match = CATMEOWS_PATTERN.match(stem)
    if not match:
        logger.debug("No CatMeows match for '{}'", filename)
        return None

    g = match.groupdict()
    ctx = g["context"]

    # Valence / Arousal assignment
    if ctx == "B":
        va = brushing_va_for_individual(g["cat_id"])
    else:
        va = CONTEXT_VA_PRESETS[ctx]

    return {
        "context_code": ctx,
        "context": CONTEXT_LABELS.get(ctx, "Unknown"),
        "cat_id": g["cat_id"],
        "breed_code": g["breed"],
        "breed": BREED_LABELS.get(g["breed"], g["breed"]),
        "sex_code": g["sex"],
        "sex": SEX_LABELS.get(g["sex"], g["sex"]),
        "cat_name": g["name"],
        "recording": g["recording"],
        "valence": va["valence"],
        "arousal": va["arousal"],
    }


# ════════════════════════════════════════════════════════════════════════
#  Registry builder
# ════════════════════════════════════════════════════════════════════════


def build_registry(
    catmeows_dir: Path,
    meowsic_dir: Path,
) -> dict[str, Any]:
    """Scan dataset directories and build a complete metadata registry.

    Returns a dict ready for JSON serialisation::

        {
            "version": "1.0",
            "generated_at": "<ISO timestamp>",
            "datasets": { ... summary ... },
            "total_samples": N,
            "samples": [ ... ]
        }
    """
    samples: list[dict[str, Any]] = []

    # ── CatMeows ──────────────────────────────────────────────────────
    # The CatMeows corpus is the 440 files under dataset/. The authors keep
    # other_vocalizations/ (not meows) and sequences/ (uncut recordings of several
    # calls) apart from it. Whether a clip is an ordinary sample is a property of
    # the data, so it is decided here, in the index, not by the matcher.
    catmeow_wavs = [
        wav
        for wav in collect_wav_files(catmeows_dir)
        if not any(
            part in EXCLUDED_CATMEOWS_DIRS for part in wav.relative_to(catmeows_dir).parts
        )
    ]
    for wav in catmeow_wavs:
        try:
            rel = wav.relative_to(ASSETS_DIR)
        except ValueError:
            rel = wav
        entry: dict[str, Any] = {
            "id": wav.stem,
            "dataset": "catmeows",
            "file_path": rel.as_posix(),
            "filename": wav.name,
        }
        parsed = parse_catmeows_filename(wav.name)
        if parsed:
            entry.update(parsed)
        else:
            entry.update({"context": "Unknown", "valence": 0.0, "arousal": 0.5})
        samples.append(entry)

    # ── Meowsic ───────────────────────────────────────────────────────
    meowsic_wavs = collect_wav_files(meowsic_dir)
    for wav in meowsic_wavs:
        try:
            rel = wav.relative_to(ASSETS_DIR)
        except ValueError:
            rel = wav
        entry = {
            "id": wav.stem,
            "dataset": "meowsic",
            "file_path": rel.as_posix(),
            "filename": wav.name,
            "context": "Meowsic",
            "valence": 0.0,
            "arousal": 0.5,
        }
        samples.append(entry)

    registry: dict[str, Any] = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "catmeows": {
                "doi": CATMEOWS_DOI,
                "total_samples": len(catmeow_wavs),
            },
            "meowsic": {
                "doi": MEOWSIC_DOI,
                "total_samples": len(meowsic_wavs),
            },
        },
        "total_samples": len(samples),
        "samples": samples,
    }

    logger.info(
        "Registry built — {} CatMeows + {} Meowsic = {} total",
        len(catmeow_wavs),
        len(meowsic_wavs),
        len(samples),
    )
    return registry


def save_registry(registry: dict[str, Any], output_path: Path) -> None:
    """Persist the registry dict to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(registry, fh, indent=2, ensure_ascii=False)
    logger.success(
        "Registry saved → {} ({} samples)",
        output_path,
        registry.get("total_samples", "?"),
    )


# ════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ════════════════════════════════════════════════════════════════════════


def run_pipeline(*, skip_download: bool = False) -> bool:
    """Execute the full data-acquisition pipeline.

    Parameters
    ----------
    skip_download : bool
        When ``True`` skip the ``zenodo_get`` step and only
        (re-)build the metadata index from existing files.
    """
    logger.info("=== Meowsformer Data Acquisition Pipeline ===")

    # 1. Directory scaffold
    ensure_directories()

    # 2. Download (optional)
    if not skip_download:
        cat_ok = download_zenodo_dataset(CATMEOWS_DOI, CATMEOWS_DIR)
        meo_ok = download_zenodo_dataset(MEOWSIC_DOI, MEOWSIC_DIR)
        if not (cat_ok or meo_ok):
            logger.error("Both downloads failed — aborting.")
            return False

        # 3. Extract
        extract_archives(CATMEOWS_DIR)
        extract_archives(MEOWSIC_DIR)
    else:
        logger.info("--skip-download active; working with existing files")

    # 4. Build & save registry
    registry = build_registry(CATMEOWS_DIR, MEOWSIC_DIR)
    save_registry(registry, REGISTRY_PATH)

    logger.success("=== Pipeline complete ===")
    return True


# ════════════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Meowsformer — download & index cat vocalisation datasets",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Zenodo download; only rebuild the metadata index",
    )
    args = parser.parse_args()
    success = run_pipeline(skip_download=args.skip_download)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
