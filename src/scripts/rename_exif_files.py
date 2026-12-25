import argparse
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".m4v",
    ".jpg", ".jpeg", ".heic", ".heif", ".cr3",
}


def get_exiftool_date(path: Path) -> datetime | None:
    """Optional: read embedded camera/Exif/QuickTime creation date via exiftool."""
    if not shutil.which("exiftool"):
        return None
    try:
        res = subprocess.run(
            [
                "exiftool",
                "-s", "-s", "-s",
                "-DateTimeOriginal",
                "-CreateDate",
                "-MediaCreateDate",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in res.stdout.splitlines():
            raw = line.strip()
            if not raw or raw.startswith("0000:00:00"):
                continue
            # Strip timezone offsets like +02:00 or Z if present
            cleaned = re.sub(r"([+-]\d{2}:?\d{2}|Z)$", "", raw).strip()
            for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    return datetime.strptime(cleaned, fmt)
                except ValueError:
                    continue
    except OSError:
        return None
    return None


def get_timestamp(path: Path, use_exiftool: bool) -> datetime:
    if use_exiftool:
        dt = get_exiftool_date(path)
        if dt is not None:
            return dt

    stat = path.stat()
    # Prefer birthtime (macOS/Windows) when available, else mtime
    ts = getattr(stat, "st_birthtime", None)
    if ts is None or ts <= 0:
        ts = stat.st_mtime
    return datetime.fromtimestamp(ts)


def build_target_name(path: Path, dt: datetime, include_time: bool) -> str:
    prefix = dt.strftime("%Y-%m-%d_%H-%M-%S") if include_time else dt.strftime("%Y-%m-%d")
    ext = path.suffix.lower()  # normalize .MP4 -> .mp4 or keep original via path.suffix
    stem = path.stem
    if re.match(r"^\d{4}-\d{2}-\d{2}(_\d{2}-\d{2}-\d{2})?_", stem):
        return path.name
    return f"{prefix}_{stem}{path.suffix}"


def rename_media(folder: Path, recursive: bool, apply: bool, use_exiftool: bool, include_time: bool) -> None:
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS),
        key=lambda p: str(p).lower(),
    )

    renamed = 0
    skipped = 0

    for src in files:
        dt = get_timestamp(src, use_exiftool=use_exiftool)
        target_name = build_target_name(src, dt, include_time=include_time)
        dst = src.with_name(target_name)

        if dst == src:
            skipped += 1
            continue

        # Avoid collisions if two files share the exact same second
        counter = 1
        while dst.exists():
            base, ext = os.path.splitext(target_name)
            dst = src.with_name(f"{base}_{counter}{ext}")
            counter += 1

        mode = "RENAME" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")

        if apply:
            src.rename(dst)
        renamed += 1

    print(f"\nDone. {'Renamed' if apply else 'Would rename'}: {renamed}, skipped: {skipped}")
    if not apply and renamed > 0:
        print("Re-run with --apply to make these changes permanent.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-rename Canon V10 media with date prefixes.")
    parser.add_argument("folder", type=Path, help="Path to folder containing imported clips/photos")
    parser.add_argument("--apply", action="store_true", help="Actually rename files (default is dry-run)")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders (e.g., 100CANON)")
    parser.add_argument("--no-time", action="store_true", help="Use YYYY-MM-DD only instead of date + time")
    parser.add_argument("--exiftool", action="store_true", help="Use exiftool metadata if installed")
    args = parser.parse_args()

    rename_media(
        folder=args.folder,
        recursive=args.recursive,
        apply=args.apply,
        use_exiftool=args.exiftool,
        include_time=not args.no_time,
    )


if __name__ == "__main__":
    main()
