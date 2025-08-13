# /workspace/app/rag-app/ingestors/gdrive_ingestor.py
import os, io, time
from typing import Iterable, Dict, Any
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from ingestors.base import BaseIngestor
from ingestors.chunking import clean_text

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

ALLOW = [m.strip() for m in os.getenv("GDRIVE_MIME_ALLOW","").split(",") if m.strip()]
FOLDER_IDS = [f.strip() for f in os.getenv("GDRIVE_FOLDER_IDS","").split(",") if f.strip()]
CREDS_PATH = os.getenv("GDRIVE_SERVICE_ACCOUNT_JSON")

def _service():
    creds = service_account.Credentials.from_service_account_file(CREDS_PATH, scopes=SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)

def _export_google_doc(drive, file_id: str, mime_type: str) -> str:
    # Export Google Docs to plain text
    if mime_type == "application/vnd.google-apps.document":
        request = drive.files().export_media(fileId=file_id, mimeType="text/plain")
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue().decode("utf-8", errors="ignore")
    return ""

def _download_file(drive, file_id: str) -> str:
    request = drive.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue().decode("utf-8", errors="ignore")

class GoogleDriveIngestor(BaseIngestor):
    def stream_items(self, since_ts: float) -> Iterable[Dict[str, Any]]:
        svc = _service()
        # Ask for webViewLink so we can cite back to the source
        fields = "nextPageToken, files(id, name, mimeType, modifiedTime, parents, webViewLink)"
        query_parts = []
        if FOLDER_IDS:
            folder_query = " or ".join([f"'{fid}' in parents" for fid in FOLDER_IDS])
            query_parts.append(f"({folder_query})")
        if ALLOW:
            mtypes = " or ".join([f"mimeType='{m}'" for m in ALLOW])
            query_parts.append(f"({mtypes})")

        q = " and ".join(query_parts) if query_parts else None
        page_token = None
        while True:
            resp = svc.files().list(
                q=q,
                pageSize=100,
                fields=fields,
                pageToken=page_token,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            ).execute()

            for f in resp.get("files", []):
                fid = f["id"]
                mime = f.get("mimeType","")
                name = f.get("name","")
                view = f.get("webViewLink","")  # <— clickable URL
                # modifiedTime → epoch
                modified_ts = time.mktime(time.strptime(f["modifiedTime"].split(".")[0], "%Y-%m-%dT%H:%M:%S"))
                if since_ts and modified_ts <= since_ts:
                    continue

                text = ""
                if mime.startswith("application/vnd.google-apps."):
                    text = _export_google_doc(svc, fid, mime)
                else:
                    try:
                        text = _download_file(svc, fid)
                    except Exception:
                        text = ""

                text = clean_text(text)
                if not text:
                    continue

                yield {
                    "id": fid,
                    "title": name,
                    "path": "",                 # optional: resolve folder path later if you like
                    "mime": mime,
                    "text": text,
                    "modified_ts": modified_ts,
                    "permissions": {},
                    "source_url": view,        # <— we’ll store this in payload
                }

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

