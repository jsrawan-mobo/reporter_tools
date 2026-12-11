"""Make sure a Google Drive for Desktop file is on this computer before it's read, with progress.

Drive for Desktop keeps most files "online only" (0 bytes on disk) until they're opened.
- On your computer: reading the file makes Drive download it. We read it in a background thread and
  report progress from how much of it is on disk.
- In Docker: Drive can't be asked from inside the container (a read fails with "Resource deadlock
  avoided"). docker-up.sh starts docker/drive-helper.sh on your computer; we ask it through a shared
  folder (DRIVE_HELPER_DIR) and it reports progress back.

Files are only read, never written: nothing is changed in Drive.

    from drive_local import online_only, make_local
    if online_only(video):
        make_local(video, "HearOurStories/x/x.mp4", on_progress=lambda done, total: ...)
"""
from __future__ import annotations

import errno
import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Callable

SF_DATALESS = 0x40000000          # macOS file flag: "contents not on disk yet" (online-only)
HELPER_DIR = os.environ.get("DRIVE_HELPER_DIR") or None  # set in docker-compose.yml

Progress = Callable[[int, int], None]   # (bytes on disk, total bytes)


class DriveDownloadError(RuntimeError):
    pass


def online_only(path: Path) -> bool:
    """True if the file's contents aren't on this computer yet."""
    path = Path(path)
    if HELPER_DIR:  # in Docker: try a small read
        try:
            with open(path, "rb") as fh:
                fh.read(4096)
            return False
        except OSError as exc:
            return exc.errno == errno.EDEADLK or "deadlock" in str(exc).lower()
    return bool(getattr(os.stat(path), "st_flags", 0) & SF_DATALESS)  # macOS; other systems: False


def helper_running(max_age_s: float = 15.0) -> bool:
    """Is docker/drive-helper.sh running on the computer (Docker only)?"""
    if not HELPER_DIR:
        return False
    try:
        return time.time() - float((Path(HELPER_DIR) / "helper.alive").read_text().strip()) < max_age_s
    except (OSError, ValueError):
        return False


def make_local(path: Path, rel_path: str, on_progress: Progress | None = None,
               poll_s: float = 1.0, timeout_s: float = 4 * 3600) -> None:
    """Download an online-only Drive file to this computer; returns when it's fully there.

    rel_path: the file's path inside the Drive content folder (used by the Docker helper).
    """
    on_progress = on_progress or (lambda done, total: None)
    if HELPER_DIR:
        _via_helper(Path(path), rel_path, on_progress, poll_s, timeout_s)
    else:
        _direct(Path(path), on_progress, poll_s)


def _direct(path: Path, on_progress: Progress, poll_s: float) -> None:
    total = os.stat(path).st_size
    error: list[BaseException] = []

    def read_all():
        try:
            with open(path, "rb") as fh:
                while fh.read(8 << 20):
                    pass
        except BaseException as exc:  # noqa: BLE001
            error.append(exc)

    reader = threading.Thread(target=read_all, daemon=True)
    reader.start()
    while reader.is_alive():
        on_progress(min(os.stat(path).st_blocks * 512, total), total)
        reader.join(poll_s)
    if error:
        raise DriveDownloadError(f"Couldn't download {path.name} from Google Drive: {error[0]}")
    on_progress(total, total)


def _via_helper(path: Path, rel_path: str, on_progress: Progress, poll_s: float, timeout_s: float) -> None:
    if not helper_running():
        raise DriveDownloadError(
            "The Drive download helper isn't running on your computer. Start it by running ./docker-up.sh "
            "again (it doesn't rebuild), or download the video yourself: ./drive-make-local.sh \"" + rel_path + "\""
        )
    queue = Path(HELPER_DIR)
    job = hashlib.sha1(rel_path.encode()).hexdigest()[:16]
    status_file = queue / f"{job}.status"
    status_file.unlink(missing_ok=True)
    tmp = queue / f"{job}.req.tmp"
    tmp.write_text(rel_path)
    tmp.rename(queue / f"{job}.req")

    started = last_change = time.time()
    last = None
    while time.time() - started < timeout_s:
        try:
            parts = status_file.read_text().split(maxsplit=1)
        except OSError:
            parts = []
        if parts and parts != last:
            last, last_change = parts, time.time()
        if parts[:1] == ["done"]:
            if not online_only(path):
                total = os.stat(path).st_size
                on_progress(total, total)
                return
        elif parts[:1] == ["error"]:
            raise DriveDownloadError(f"Couldn't download {path.name}: {parts[1] if len(parts) > 1 else 'unknown'}")
        elif parts[:1] == ["downloading"] and len(parts) > 1:
            done, total = (int(x) for x in parts[1].split()[:2])
            on_progress(done, total)
        if time.time() - last_change > 60 and not helper_running():
            raise DriveDownloadError("The Drive download helper stopped. Run ./docker-up.sh again, then Generate.")
        time.sleep(poll_s)
    raise DriveDownloadError(f"Downloading {path.name} took longer than {timeout_s / 3600:.0f} h.")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit == "GB" else f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
