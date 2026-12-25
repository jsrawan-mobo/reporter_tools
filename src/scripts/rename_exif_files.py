import argparse
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".m4v",
    ".jpg", ".jpeg", ".heic", ".heif", ".cr3",
}

PREFIX_RE = re.compile(r"^\d{8}_\d{6}_")


def parse_offset_tz(offset_str: str) -> timezone:
    s = offset_str.strip().upper()
    if s == "Z":
        return timezone.utc
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", s)
    if not m:
        raise argparse.ArgumentTypeError(
            f"Invalid timezone '{offset_str}'. Use formats like +02:00, -05:00, +0530, or Z."
        )
    sign = 1 if m.group(1) == "+" else -1
    hours = int(m.group(2))
    minutes = int(m.group(3))
    if hours > 23 or minutes > 59:
        raise argparse.ArgumentTypeError(f"Invalid timezone offset '{offset_str}'.")
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def parse_exif_datetime(raw: str, default_tz: timezone) -> datetime | None:
    val = raw.strip()
    if not val or val.startswith("0000:00:00"):
        return None

    m = re.search(r"(Z|([+-])(\d{2}):?(\d{2}))$", val)
    if m:
        token = m.group(1)
        base_str = val[: m.start()].strip()
        if token == "Z":
            dt_tz = timezone.utc
        else:
            sign = 1 if m.group(2) == "+" else -1
            dt_tz = timezone(sign * timedelta(hours=int(m.group(3)), minutes=int(m.group(4))))
    else:
        base_str = val
        # Treat naive Exif/QuickTime timestamps as UTC so --tz shifts them to local time
        dt_tz = timezone.utc

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt_aware = datetime.strptime(base_str, fmt).replace(tzinfo=dt_tz)
            return dt_aware.astimezone(default_tz)
        except ValueError:
            continue
    return None


def get_exiftool_local_datetime(path: Path, target_tz: timezone) -> datetime | None:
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
            dt = parse_exif_datetime(line, target_tz)
            if dt is not None:
                return dt
    except OSError:
        return None
    return None


def get_timestamp(path: Path, target_tz: timezone) -> datetime:
    dt = get_exiftool_local_datetime(path, target_tz)
    if dt is not None:
        return dt

    stat = path.stat()
    ts = getattr(stat, "st_birthtime", None)
    if ts is None or ts <= 0:
        ts = stat.st_mtime
    return datetime.fromtimestamp(ts, tz=target_tz)


def rename_media(folder: Path, recursive: bool, apply: bool, target_tz: timezone) -> None:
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
        if PREFIX_RE.match(src.name):
            skipped += 1
            continue

        dt = get_timestamp(src, target_tz=target_tz)
        stamp = dt.strftime("%Y%m%d_%H%M%S")
        ext = src.suffix.lower()
        target_name = f"{stamp}_{src.stem}{ext}"
        dst = src.with_name(target_name)

        counter = 1
        while dst.exists() and dst != src:
            dst = src.with_name(f"{stamp}_{src.stem}_{counter}{ext}")
            counter += 1

        if dst == src:
            skipped += 1
            continue

        mode = "RENAME" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")

        if apply:
            src.rename(dst)
        renamed += 1

    print(f"\nDone. {'Renamed' if apply else 'Would rename'}: {renamed}, skipped: {skipped}")
    if not apply and renamed > 0:
        print("Re-run with --apply to make these changes permanent.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rename Canon V10 media to YYYYMMDD_HHMMSS_<original>.ext using Exif/UTC converted to --tz."
    )
    parser.add_argument("folder", type=Path, help="Folder containing imported photos/videos")
    parser.add_argument(
        "--tz",
        type=parse_offset_tz,
        default=timezone.utc,
        help="Target timezone offset (e.g., +02:00, -05:00, Z). Default: UTC",
    )
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--apply", action="store_true", help="Apply renames (default is dry-run)")
    args = parser.parse_args()

    rename_media(folder=args.folder, recursive=args.recursive, apply=args.apply, target_tz=args.tz)


if __name__ == "__main__":
    main()