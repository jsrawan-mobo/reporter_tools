"""Get individual files from the company's private Google Drive folder, by path.

Nothing is synced or bulk-downloaded: you ask for one file and only that file is
fetched, either into memory or (if a tool needs a real file, e.g. ffmpeg) to disk.

From Python
-----------
  from google_drive import DriveFolder

  drive = DriveFolder("<company folder link>")      # or set DRIVE_ROOT_FOLDER in .env

  text = drive.read_text("Interviews/Day 1/speaker_a.srt")       # into memory, nothing saved
  data = drive.read_bytes("Interviews/Day 1/speaker_a.srt")
  path = drive.download("Interviews/Day 1/speaker_a.mp4")        # temp file, returns its path
  path = drive.download("Interviews/Day 1/speaker_a.mp4", "videos/speaker_a.mp4")  # to a chosen path

  drive.exists("Interviews/Day 1/speaker_a.srt")                 # True / False
  drive.list("Interviews/Day 1")                            # names in that folder

Paths are relative to the root folder and use "/" like normal paths. A Drive file
link works anywhere a path does: drive.read_text("https://drive.google.com/file/d/...")

Command line (run from src/scripts)
-----------------------------------
  python google_drive.py ls   "Interviews/Day 1"
  python google_drive.py cat  "Interviews/Day 1/speaker_a.srt"
  python google_drive.py get  "Interviews/Day 1/speaker_a.mp4" -o speaker_a.mp4
  (add --root "<folder link>" if DRIVE_ROOT_FOLDER isn't set)

Access
------
Signs in as YOU with your company Google account, so it sees exactly what you can
see in Drive. Read-only.
1. Save the company's OAuth client file ("Desktop app" client from the Google Cloud
   project, Google Drive API enabled) as `credentials.json` in the repo root.
2. The first run opens a browser to sign in; the login is saved to `token.json`
   (personal, don't share) and reused after that.

Settings (.env or shell, all optional):
  DRIVE_ROOT_FOLDER             default root folder link/ID
  GOOGLE_OAUTH_CLIENT_FILE      OAuth client file   (default: credentials.json)
  GOOGLE_TOKEN_FILE             saved login         (default: token.json)
  GOOGLE_SERVICE_ACCOUNT_FILE   use a service account instead of signing in
"""
import argparse
import io
import os
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

try:  # config.toml in the repo root ([google_drive_api] root_folder), env var DRIVE_ROOT_FOLDER wins
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from project_config import setting as _setting
except ImportError:  # used on its own: env vars only
    def _setting(section, key, default=None, env=None):
        return os.environ.get(env) or default

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
GOOGLE_APPS_PREFIX = "application/vnd.google-apps."  # Docs/Sheets/Slides: no file to fetch
FIELDS = "id, name, mimeType, size, modifiedTime, shortcutDetails(targetId, targetMimeType)"

_ID = r"[A-Za-z0-9_-]{10,}"


# --------------------------------------------------------------------------- auth

def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name) or default).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def get_credentials():
    """Service account if GOOGLE_SERVICE_ACCOUNT_FILE is set, otherwise sign in as you (OAuth)."""
    load_dotenv()

    if os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE"):
        from google.oauth2 import service_account

        key_file = _path_from_env("GOOGLE_SERVICE_ACCOUNT_FILE", "")
        return service_account.Credentials.from_service_account_file(str(key_file), scopes=SCOPES)

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_file = _path_from_env("GOOGLE_TOKEN_FILE", "token.json")
    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    else:
        client_file = _path_from_env("GOOGLE_OAUTH_CLIENT_FILE", "credentials.json")
        if not client_file.exists():
            raise FileNotFoundError(
                f"OAuth client file not found: {client_file}\n"
                "Ask your admin for the Google Cloud 'Desktop app' OAuth client JSON and save it there, "
                "or set GOOGLE_OAUTH_CLIENT_FILE."
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(client_file), SCOPES)
        creds = flow.run_local_server(port=0)  # opens a browser to sign in

    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(creds.to_json())
    return creds


def get_drive_service():
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=get_credentials(), cache_discovery=False)


# --------------------------------------------------------------------------- links

def is_drive_link(value: str) -> bool:
    parsed = urlparse(value.strip())
    return parsed.scheme in ("http", "https") and parsed.netloc.endswith(("drive.google.com", "docs.google.com"))


def parse_drive_id(link_or_id: str) -> str:
    """Folder/file ID from a Drive link (or a bare ID)."""
    value = link_or_id.strip()
    if re.fullmatch(_ID, value):
        return value
    parsed = urlparse(value)
    for pattern in (rf"/folders/({_ID})", rf"/d/({_ID})"):
        match = re.search(pattern, parsed.path)
        if match:
            return match.group(1)
    ids = parse_qs(parsed.query).get("id")
    if ids and re.fullmatch(_ID, ids[0]):
        return ids[0]
    raise ValueError(f"Can't find a Google Drive ID in: {link_or_id!r}")


def _quote(name: str) -> str:
    """Escape a file name for a Drive search query."""
    return name.replace("\\", "\\\\").replace("'", "\\'")


# --------------------------------------------------------------------------- folder

class DriveFolder:
    """A Drive folder you can read single files from by path, like a local folder."""

    def __init__(self, root: Optional[str] = None, service=None):
        load_dotenv()
        root = root or _setting("google_drive_api", "root_folder", None, env="DRIVE_ROOT_FOLDER")
        if not root:
            raise ValueError("Give the root folder link, or set root_folder under [google_drive_api] in config.toml")
        self.root_id = parse_drive_id(root)
        self.service = service or get_drive_service()
        self._folder_ids: Dict[str, str] = {"": self.root_id}  # path -> folder id cache

    # ---- lookups

    def _get(self, item_id: str) -> dict:
        return self.service.files().get(fileId=item_id, fields=FIELDS, supportsAllDrives=True).execute()

    def _follow_shortcut(self, item: dict) -> dict:
        if item.get("mimeType") == SHORTCUT_MIME:
            return self._get(item["shortcutDetails"]["targetId"])
        return item

    def _children(self, folder_id: str, name: Optional[str] = None) -> List[dict]:
        query = f"'{folder_id}' in parents and trashed = false"
        if name is not None:
            query = f"name = '{_quote(name)}' and " + query
        found, page_token = [], None
        while True:
            response = self.service.files().list(
                q=query,
                fields=f"nextPageToken, files({FIELDS})",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,  # needed for shared drives
                includeItemsFromAllDrives=True,
            ).execute()
            found.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                return found

    def _child(self, folder_id: str, name: str, where: str) -> dict:
        matches = self._children(folder_id, name)
        if not matches:
            raise FileNotFoundError(f"Not found in Drive: {where}")
        if len(matches) > 1:  # Drive allows duplicate names; use the newest
            matches.sort(key=lambda m: m.get("modifiedTime", ""), reverse=True)
            print(f"Note: {len(matches)} items named {where!r}; using the newest", file=sys.stderr)
        return self._follow_shortcut(matches[0])

    def _parts(self, path: str) -> List[str]:
        parts = [p for p in PurePosixPath(path.strip().strip("/")).parts if p not in ("", ".")]
        if ".." in parts:
            raise ValueError(f"'..' isn't supported in Drive paths: {path!r}")
        return parts

    def _folder_id(self, parts: List[str]) -> str:
        key = "/".join(parts)
        if key not in self._folder_ids:
            parent = self._folder_id(parts[:-1])
            item = self._child(parent, parts[-1], key)
            if item["mimeType"] != FOLDER_MIME:
                raise NotADirectoryError(f"Not a folder in Drive: {key}")
            self._folder_ids[key] = item["id"]
        return self._folder_ids[key]

    def find(self, path: str) -> dict:
        """Drive metadata (id, name, mimeType, size, modifiedTime) for a path or a Drive link."""
        if is_drive_link(path):
            return self._follow_shortcut(self._get(parse_drive_id(path)))
        parts = self._parts(path)
        if not parts:
            return self._get(self.root_id)
        return self._child(self._folder_id(parts[:-1]), parts[-1], "/".join(parts))

    def exists(self, path: str) -> bool:
        try:
            self.find(path)
            return True
        except (FileNotFoundError, NotADirectoryError):
            return False

    def list(self, folder: str = "") -> List[str]:
        """Names directly inside a folder; subfolders end with "/"."""
        folder_id = self._folder_id(self._parts(folder)) if not is_drive_link(folder) else parse_drive_id(folder)
        items = sorted(self._children(folder_id), key=lambda i: i["name"].lower())
        def is_folder(i):
            target = (i.get("shortcutDetails") or {}).get("targetMimeType")
            return i["mimeType"] == FOLDER_MIME or target == FOLDER_MIME

        return [i["name"] + ("/" if is_folder(i) else "") for i in items]

    # ---- reading

    def _fetch(self, path: str, fh) -> dict:
        from googleapiclient.http import MediaIoBaseDownload

        item = self.find(path)
        if item["mimeType"] == FOLDER_MIME:
            raise IsADirectoryError(f"That's a folder, not a file: {path}")
        if item["mimeType"].startswith(GOOGLE_APPS_PREFIX):
            raise ValueError(f"{path} is a Google Doc/Sheet/Slides file, not a downloadable file")
        request = self.service.files().get_media(fileId=item["id"], supportsAllDrives=True)
        downloader = MediaIoBaseDownload(fh, request, chunksize=10 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return item

    def read_bytes(self, path: str) -> bytes:
        """The file's content, in memory. Nothing is written to disk."""
        buffer = io.BytesIO()
        self._fetch(path, buffer)
        return buffer.getvalue()

    def read_text(self, path: str, encoding: str = "utf-8-sig") -> str:
        """The file's text, in memory (utf-8-sig also handles a BOM, common in .srt files)."""
        return self.read_bytes(path).decode(encoding)

    def download(self, path: str, dest: Optional[str] = None) -> Path:
        """Save one file to disk and return where it went.

        dest: a file path, or an existing folder (keeps the Drive name).
              Default: a temporary folder (for tools like ffmpeg that need a real file).
        """
        name = PurePosixPath(path).name if not is_drive_link(path) else None
        if dest is None:
            target = Path(tempfile.mkdtemp(prefix="drive_")) / (name or "download")
        else:
            target = Path(dest).expanduser()
            if target.is_dir():
                target = target / (name or "download")
        target.parent.mkdir(parents=True, exist_ok=True)

        partial = target.with_name(target.name + ".part")
        try:
            with partial.open("wb") as fh:
                item = self._fetch(path, fh)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        if name is None:  # a link: we only learn the real name now
            target = target.with_name(item["name"]) if target.name == "download" else target
        partial.replace(target)  # only a complete file gets the real name
        return target


# --------------------------------------------------------------------------- CLI

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read single files from a private Google Drive folder by path.",
        epilog='Example: python google_drive.py cat "Interviews/Day 1/speaker_a.srt"',
    )
    parser.add_argument("--root", help="Root folder link/ID (default: DRIVE_ROOT_FOLDER)")
    sub = parser.add_subparsers(dest="command", required=True)

    ls_cmd = sub.add_parser("ls", help="List a folder")
    ls_cmd.add_argument("path", nargs="?", default="", help="Folder path (default: root)")

    cat_cmd = sub.add_parser("cat", help="Print a text file")
    cat_cmd.add_argument("path", help="File path or Drive file link")

    get_cmd = sub.add_parser("get", help="Save one file to disk")
    get_cmd.add_argument("path", help="File path or Drive file link")
    get_cmd.add_argument("-o", "--output", help="Where to save (file or folder; default: current folder)")

    args = parser.parse_args()
    drive = DriveFolder(args.root)

    if args.command == "ls":
        for name in drive.list(args.path):
            print(name)
    elif args.command == "cat":
        sys.stdout.write(drive.read_text(args.path))
    else:
        print(drive.download(args.path, args.output or "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
