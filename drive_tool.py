#!/usr/bin/env python3
"""
Google Drive integration for Jarvis.

Saves and retrieves files in a dedicated "Jarvis" folder on Google Drive.
Uses the same OAuth token as calendar_tool and tasks_tool (drive.file scope).

First run: delete token.json and run auth to include the new Drive scope.

CLI:
    python drive_tool.py auth                         # one-time re-auth after adding drive.file scope
    python drive_tool.py list                         # list files in the Jarvis Drive folder
    python drive_tool.py upload "name.txt" "content"  # upload text as a file
    python drive_tool.py download "name.txt"          # print file contents
    python drive_tool.py delete "name.txt"            # delete a file
"""
import os
import sys
import io

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaInMemoryUpload

from google_auth import get_credentials, GoogleAuthError

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

JARVIS_FOLDER = "Jarvis"


class DriveError(Exception):
    pass


def _get_service():
    try:
        return build("drive", "v3", credentials=get_credentials())
    except GoogleAuthError as e:
        raise DriveError(str(e))


def _get_or_create_folder(service, name: str = JARVIS_FOLDER) -> str:
    """Return the Drive folder ID for `name`, creating it if absent."""
    query = (
        f"name='{name}' and mimeType='application/vnd.google-apps.folder' "
        "and trashed=false"
    )
    results = service.files().list(q=query, fields="files(id)").execute()
    files = results.get("files", [])
    if files:
        return files[0]["id"]
    folder = service.files().create(
        body={"name": name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id",
    ).execute()
    return folder["id"]


def upload_text(content: str, filename: str) -> str:
    """Upload `content` as `filename` to the Jarvis Drive folder.
    Overwrites an existing file with the same name."""
    service = _get_service()
    folder_id = _get_or_create_folder(service)
    media = MediaInMemoryUpload(content.encode("utf-8"), mimetype="text/plain", resumable=False)

    # Check if a file with this name already exists so we can update rather than duplicate.
    query = (
        f"name='{filename}' and '{folder_id}' in parents and trashed=false"
    )
    existing = service.files().list(q=query, fields="files(id)").execute().get("files", [])
    if existing:
        service.files().update(fileId=existing[0]["id"], media_body=media).execute()
    else:
        service.files().create(
            body={"name": filename, "parents": [folder_id]},
            media_body=media,
            fields="id",
        ).execute()

    return f"Saved '{filename}' to Google Drive."


def list_files() -> list[dict]:
    """Return files in the Jarvis Drive folder, newest first."""
    service = _get_service()
    folder_id = _get_or_create_folder(service)
    query = f"'{folder_id}' in parents and trashed=false"
    results = service.files().list(
        q=query,
        fields="files(id,name,modifiedTime)",
        orderBy="modifiedTime desc",
    ).execute()
    return results.get("files", [])


def format_file_list(files: list[dict]) -> str:
    if not files:
        return "Your Jarvis Drive folder is empty."
    names = ", ".join(f["name"] for f in files[:10])
    suffix = f" and {len(files) - 10} more" if len(files) > 10 else ""
    count = len(files)
    return f"You have {count} file{'s' if count != 1 else ''} in your Jarvis Drive folder: {names}{suffix}."


def download_text(filename: str) -> str:
    """Return the text content of `filename` from the Jarvis Drive folder."""
    service = _get_service()
    folder_id = _get_or_create_folder(service)
    query = f"name='{filename}' and '{folder_id}' in parents and trashed=false"
    results = service.files().list(q=query, fields="files(id,name,mimeType)").execute()
    files = results.get("files", [])
    if not files:
        raise DriveError(f"No file named '{filename}' found in your Jarvis Drive folder.")
    file_id = files[0]["id"]
    mime = files[0].get("mimeType", "")

    if "google-apps" in mime:
        # Export Google Docs/Sheets/etc. as plain text
        data = service.files().export(fileId=file_id, mimeType="text/plain").execute()
        return data.decode("utf-8") if isinstance(data, bytes) else data

    buf = io.BytesIO()
    request = service.files().get_media(fileId=file_id)
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue().decode("utf-8")


def delete_file(filename: str) -> str:
    """Delete `filename` from the Jarvis Drive folder."""
    service = _get_service()
    folder_id = _get_or_create_folder(service)
    query = f"name='{filename}' and '{folder_id}' in parents and trashed=false"
    results = service.files().list(q=query, fields="files(id)").execute()
    files = results.get("files", [])
    if not files:
        raise DriveError(f"No file named '{filename}' found in your Jarvis Drive folder.")
    service.files().delete(fileId=files[0]["id"]).execute()
    return f"Deleted '{filename}' from Google Drive."


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0].lower()
    if cmd == "auth":
        _get_service()
        print("Authorised. token.json updated with Drive scope.")
    elif cmd == "list":
        files = list_files()
        print(format_file_list(files))
    elif cmd == "upload":
        if len(argv) < 3:
            print("Usage: drive_tool.py upload <filename> <content>")
            return 1
        print(upload_text(argv[2], argv[1]))
    elif cmd == "download":
        if len(argv) < 2:
            print("Usage: drive_tool.py download <filename>")
            return 1
        print(download_text(argv[1]))
    elif cmd == "delete":
        if len(argv) < 2:
            print("Usage: drive_tool.py delete <filename>")
            return 1
        print(delete_file(argv[1]))
    else:
        print(f"Unknown command: {cmd}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
