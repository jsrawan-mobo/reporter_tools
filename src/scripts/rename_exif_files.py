"""
This file renames files in bulk from various cameras.

Our target format to on google drive is

yyyymmmdd_hhmmss_<tags>.mpeg
ex
20261217_230426_MVI_0012.mp4

The target format should be the time in the LOCAL timezone of the capture photo so we can understand 08:00 is morning
13:00 is afternoon and 18:00 is night.   This makes it easy to index and take MULTIPLE camera shots.

To do a dry run and then apply change and shift the timezone also:
python src/scripts/rename_exif_files.py --tz="+12:00" /Volumes/Media-1/100CANON/EEST/
python src/scripts/rename_exif_files.py --apply --tz="+12:00" /Volumes/Media-1/100CANON/EEST/

To undo a rename that you did not like the output:
python src/scripts/rename_exif_files.py --undo  /Volumes/Media-1/100CANON/EEST/
python src/scripts/rename_exif_files.py --undo --apply /Volumes/Media-1/100CANON/EEST/


To strip a prefix - for example copied Google Drive names that need to be restored.
python src/scripts/rename_exif_files.py --strip-text="Copy of " "/Users/jsrawan/jag@hfunds.org - Google Drive/Shared drives/HFundsMarketing/content/SaveIrinasSchool/Dec_23_2026_A_Very_MJ_Xmas/AVeryMjChristmas-reactions"
python src/scripts/rename_exif_files.py --apply --strip-text="Copy of " "/Users/jsrawan/jag@hfunds.org - Google Drive/Shared drives/HFundsMarketing/content/SaveIrinasSchool/Dec_23_2026_A_Very_MJ_Xmas/AVeryMjChristmas-reactions"
"""
import argparse
import csv
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".m4v",
    ".jpg", ".jpeg", ".heic", ".heif", ".cr3",
}

DEFAULT_LOG_NAME = "rename_exif_log.csv"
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


def append_rename_log(log_path: Path, records: list[tuple[Path, Path]]) -> None:
    if not records:
        return
    write_header = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["logged_at", "old_path", "new_path"])
        now = datetime.now().isoformat(timespec="seconds")
        for old_path, new_path in records:
            writer.writerow([now, str(old_path), str(new_path)])


def undo_from_log(log_path: Path, apply: bool) -> None:
    if not log_path.is_file():
        raise SystemExit(f"Log file not found: {log_path}")

    with log_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    restored = 0
    skipped = 0

    for row in reversed(rows):
        src = Path(row["new_path"])
        dst = Path(row["old_path"])

        if not src.exists():
            print(f"[SKIP:MISSING] {src}")
            skipped += 1
            continue
        if dst.exists() and dst != src:
            print(f"[SKIP:EXISTS]  {src.name} -> {dst.name}")
            skipped += 1
            continue

        mode = "UNDO" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")
        if apply:
            src.rename(dst)
        restored += 1

    print(f"\nDone. {'Restored' if apply else 'Would restore'}: {restored}, skipped: {skipped}")
    if not apply and restored > 0:
        print("Re-run with --apply to restore files.")


def strip_prefixes(folder: Path, recursive: bool, apply: bool, log_path: Path) -> None:
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(p for p in iterator if p.is_file() and PREFIX_RE.match(p.name))

    reverted = 0
    skipped = 0
    applied_pairs: list[tuple[Path, Path]] = []

    for src in files:
        restored_name = PREFIX_RE.sub("", src.name, count=1)
        dst = src.with_name(restored_name)

        if dst.exists() and dst != src:
            print(f"[SKIP:EXISTS]  {src.name} -> {dst.name}")
            skipped += 1
            continue

        mode = "REVERT" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")
        if apply:
            src.rename(dst)
            applied_pairs.append((src, dst))
        reverted += 1

    if apply:
        append_rename_log(log_path, applied_pairs)

    print(f"\nDone. {'Reverted' if apply else 'Would revert'}: {reverted}, skipped: {skipped}")
    if not apply and reverted > 0:
        print("Re-run with --apply to revert files.")


def strip_custom_prefix(
    folder: Path,
    prefix: str,
    recursive: bool,
    apply: bool,
    log_path: Path,
    case_sensitive: bool = False,
) -> None:
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    if not prefix:
        raise SystemExit("--strip-text requires a non-empty string.")

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(p for p in iterator if p.is_file())

    compare_prefix = prefix if case_sensitive else prefix.lower()
    reverted = 0
    skipped = 0
    applied_pairs: list[tuple[Path, Path]] = []

    for src in files:
        name = src.name
        compare_name = name if case_sensitive else name.lower()
        if not compare_name.startswith(compare_prefix):
            continue

        restored_name = re.sub(
            rf"^{re.escape(prefix)}\s*",
            "",
            name,
            count=1,
            flags=0 if case_sensitive else re.IGNORECASE,
        )
        if not restored_name or restored_name == name:
            skipped += 1
            continue

        dst = src.with_name(restored_name)
        if dst.exists() and dst != src:
            print(f"[SKIP:EXISTS]  {src.name} -> {dst.name}")
            skipped += 1
            continue

        mode = "REVERT" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")
        if apply:
            src.rename(dst)
            applied_pairs.append((src, dst))
        reverted += 1

    if apply:
        append_rename_log(log_path, applied_pairs)

    print(f"\nDone. {'Reverted' if apply else 'Would revert'}: {reverted}, skipped: {skipped}")
    if not apply and reverted > 0:
        print("Re-run with --apply to rename files.")


def rename_media(
    folder: Path,
    recursive: bool,
    apply: bool,
    target_tz: timezone,
    log_path: Path,
) -> None:
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS),
        key=lambda p: str(p).lower(),
    )

    renamed = 0
    skipped = 0
    applied_pairs: list[tuple[Path, Path]] = []

    for src in files:
        if PREFIX_RE.match(src.name):
            print(f"[SKIP:PREFIX]  {src.name}")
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
            print(f"[SKIP:SAME]    {src.name}")
            skipped += 1
            continue

        mode = "RENAME" if apply else "DRY-RUN"
        print(f"[{mode}] {src.name}  ->  {dst.name}")

        if apply:
            src.rename(dst)
            applied_pairs.append((src, dst))
        renamed += 1

    if apply:
        append_rename_log(log_path, applied_pairs)

    print(f"\nDone. {'Renamed' if apply else 'Would rename'}: {renamed}, skipped: {skipped}")
    if not apply and renamed > 0:
        print("Re-run with --apply to make these changes permanent.")


def normalize_negative_tz_argv(argv: list[str]) -> list[str]:
    """Allow `--tz -02:00` in addition to `--tz=-02:00`."""
    normalized: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--tz" and i + 1 < len(argv) and re.fullmatch(r"-\d{2}:?\d{2}", argv[i + 1]):
            normalized.append(f"--tz={argv[i + 1]}")
            i += 2
            continue
        normalized.append(token)
        i += 1
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rename Canon V10 media to YYYYMMDD_HHMMSS_<original>.ext, "
            "with --undo, --strip-prefix, and --strip-text."
        )
    )
    parser.add_argument("folder", type=Path, nargs="?", help="Folder containing imported photos/videos")
    parser.add_argument(
        "--tz",
        type=parse_offset_tz,
        default=timezone.utc,
        help="Target timezone offset (e.g., +02:00, -02:00, Z). Default: UTC",
    )
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--apply", action="store_true", help="Apply changes (default is dry-run)")
    parser.add_argument("--log-file", type=Path, help="Path to CSV rename log")
    parser.add_argument("--undo", action="store_true", help="Revert renames using the CSV log")
    parser.add_argument("--strip-prefix", action="store_true", help="Strip leading YYYYMMDD_HHMMSS_ from files")
    parser.add_argument(
        "--strip-text",
        type=str,
        metavar="TEXT",
        help='Remove a custom leading prefix (e.g., "Copy of ") from filenames',
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Match --strip-text case-sensitively",
    )

    args = parser.parse_args(normalize_negative_tz_argv(sys.argv[1:]))

    if args.undo:
        log_path = args.log_file or (
            args.folder / DEFAULT_LOG_NAME if args.folder else Path(DEFAULT_LOG_NAME)
        )
        undo_from_log(log_path=log_path, apply=args.apply)
        return

    if not args.folder:
        parser.error("folder is required unless using --undo with --log-file")

    log_path = args.log_file or (args.folder / DEFAULT_LOG_NAME)

    if args.strip_prefix:
        strip_prefixes(folder=args.folder, recursive=args.recursive, apply=args.apply, log_path=log_path)
        return

    if args.strip_text is not None:
        strip_custom_prefix(
            folder=args.folder,
            prefix=args.strip_text,
            recursive=args.recursive,
            apply=args.apply,
            log_path=log_path,
            case_sensitive=args.case_sensitive,
        )
        return

    rename_media(
        folder=args.folder,
        recursive=args.recursive,
        apply=args.apply,
        target_tz=args.tz,
        log_path=log_path,
    )


if __name__ == "__main__":
    main()