"""Google Cloud Storage signed URL & artifact transfer helpers (keyless IAM signBlob on Cloud Run)."""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

log = logging.getLogger("dubsync.gcs")

_METADATA_SA_EMAIL_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/email"
)


def _detect_runtime_sa_email() -> str:
    env_sa = os.environ.get("DUBSYNC_SIGNING_SA_EMAIL", "").strip()
    if env_sa:
        return env_sa
    try:
        req = urllib.request.Request(
            _METADATA_SA_EMAIL_URL,
            headers={"Metadata-Flavor": "Google"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception:
        return ""


class GCSArtifactStore:
    """Manages job uploads, signed URLs, and artifact/model transfers in Google Cloud Storage."""

    def __init__(self, bucket_name: str, project_id: str | None = None) -> None:
        from google.cloud import storage
        from requests.adapters import HTTPAdapter

        self.bucket_name = bucket_name
        self.project_id = project_id
        self.client = storage.Client(project=project_id or None)
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        self.client._http.mount("https://", adapter)
        self.bucket = self.client.bucket(bucket_name)
        self._sa_email = _detect_runtime_sa_email()
        self._url_cache: dict[tuple[str, int, str | None], tuple[float, str]] = {}
        self._url_cache_lock = threading.Lock()

    def _signing_kwargs(self) -> dict:
        import google.auth
        from google.auth.transport.requests import Request as GoogleAuthRequest

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not creds.valid:
            creds.refresh(GoogleAuthRequest())
        # Keyless V4 signing via IAM Credentials signBlob API (no JSON key file needed on Cloud Run!)
        sa_email = self._sa_email or getattr(creds, "service_account_email", "")
        if sa_email and sa_email != "default" and not hasattr(creds, "sign_bytes"):
            return {
                "service_account_email": sa_email,
                "access_token": creds.token,
            }
        if sa_email and sa_email != "default":
            return {
                "service_account_email": sa_email,
                "access_token": creds.token,
            }
        return {}

    def sign_upload_url(
        self,
        object_name: str,
        *,
        content_type: str = "video/mp4",
        expires_minutes: int = 30,
    ) -> str:
        blob = self.bucket.blob(object_name)
        return blob.generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=expires_minutes),
            method="PUT",
            content_type=content_type,
            **self._signing_kwargs(),
        )

    def invalidate_signed_url(self, object_name: str) -> None:
        with self._url_cache_lock:
            keys = [k for k in self._url_cache if k[0] == object_name]
            for k in keys:
                self._url_cache.pop(k, None)

    def sign_download_url(
        self,
        object_name: str,
        *,
        expires_minutes: int = 120,
        download_filename: str | None = None,
    ) -> str:
        cache_key = (object_name, expires_minutes, download_filename)
        now = time.monotonic()
        with self._url_cache_lock:
            cached = self._url_cache.get(cache_key)
            if cached and cached[0] > now:
                return cached[1]
        blob = self.bucket.blob(object_name)
        extra: dict = {}
        if download_filename:
            extra["response_disposition"] = f'attachment; filename="{download_filename}"'
        signed_url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=expires_minutes),
            method="GET",
            **extra,
            **self._signing_kwargs(),
        )
        # Cache for 45 minutes (< 120m expiry) so media players never reset mid-playback on poll/refresh
        ttl_s = min(45 * 60, max(60, (expires_minutes * 60) // 2))
        with self._url_cache_lock:
            if len(self._url_cache) > 512:
                self._url_cache.clear()
            self._url_cache[cache_key] = (now + ttl_s, signed_url)
        return signed_url

    def exists(self, object_name: str) -> bool:
        return self.bucket.blob(object_name).exists()

    def upload_file(self, local_path: Path, object_name: str, content_type: str | None = None) -> str:
        blob = self.bucket.blob(object_name)
        blob.chunk_size = 16 * 1024 * 1024
        blob.upload_from_filename(str(local_path), content_type=content_type, timeout=300)
        self.invalidate_signed_url(object_name)
        return object_name

    def upload_bytes(self, data: bytes, object_name: str, content_type: str = "application/octet-stream") -> str:
        blob = self.bucket.blob(object_name)
        blob.upload_from_string(data, content_type=content_type, timeout=180)
        self.invalidate_signed_url(object_name)
        return object_name

    def copy_object(self, src_object: str, dst_object: str) -> str:
        src_blob = self.bucket.blob(src_object)
        self.bucket.copy_blob(src_blob, self.bucket, dst_object)
        return dst_object

    def download_file(self, object_name: str, local_path: Path) -> Path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self.bucket.blob(object_name)
        blob.download_to_filename(str(local_path), timeout=300)
        return local_path

    def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        for blob in self.client.list_blobs(self.bucket_name, prefix=prefix):
            blob.delete()
            deleted += 1
        return deleted

    def _download_sliced(self, blob, dst: Path, *, chunk_bytes: int = 128 * 1024 * 1024, max_workers: int = 12) -> None:
        """High-throughput parallel byte-range GCS download into tmpfs/NVMe (~600-900 MB/s in-region)."""
        total_size = int(blob.size or 0)
        tmp = dst.with_suffix(dst.suffix + ".part")
        if total_size <= chunk_bytes:
            blob.download_to_filename(str(tmp), timeout=300)
            tmp.replace(dst)
            return

        ranges = [
            (offset, min(offset + chunk_bytes, total_size) - 1)
            for offset in range(0, total_size, chunk_bytes)
        ]
        fd = os.open(str(tmp), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, total_size)

            def _fetch_range(r: tuple[int, int]) -> None:
                start, end = r
                # Create a lightweight Blob handle per thread for thread-safe HTTP range fetch
                b = self.bucket.blob(blob.name)
                data = b.download_as_bytes(start=start, end=end, raw_download=True, timeout=180)
                expected = end - start + 1
                if len(data) != expected:
                    raise RuntimeError(
                        f"Short GCS range read on {blob.name} [{start}-{end}]: got {len(data)} != {expected}"
                    )
                os.pwrite(fd, data, start)

            with ThreadPoolExecutor(max_workers=min(max_workers, len(ranges))) as pool:
                list(pool.map(_fetch_range, ranges))
        except Exception:
            os.close(fd)
            tmp.unlink(missing_ok=True)
            raise
        os.close(fd)
        tmp.replace(dst)

    def sync_models_to_local(self, gcs_prefix: str, local_dir: Path, max_workers: int = 6) -> Path:
        """Download all C++ engine models in parallel (with sliced byte-range streams for large files)."""
        local_dir.mkdir(parents=True, exist_ok=True)
        norm_prefix = gcs_prefix.strip("/") + "/"
        blobs = [b for b in self.client.list_blobs(self.bucket_name, prefix=norm_prefix) if not b.name.endswith("/")]
        # Download smaller models concurrently first, then saturate bandwidth on huge GGUF/VAE weights
        small = [b for b in blobs if int(b.size or 0) <= 256 * 1024 * 1024]
        large = sorted([b for b in blobs if int(b.size or 0) > 256 * 1024 * 1024], key=lambda x: int(x.size or 0), reverse=True)

        def _fetch_small(blob) -> None:
            rel = blob.name[len(norm_prefix):]
            dst = local_dir / rel
            if dst.exists() and dst.stat().st_size == blob.size:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            log.info("Fetching model %s (%.1f MB)...", rel, (blob.size or 0) / 1e6)
            self._download_sliced(blob, dst, max_workers=4)

        if small:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(small))) as pool:
                list(pool.map(_fetch_small, small))

        for blob in large:
            rel = blob.name[len(norm_prefix):]
            dst = local_dir / rel
            if dst.exists() and dst.stat().st_size == blob.size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            log.info("Fetching large model %s (%.1f MB, 12x parallel range streams)...", rel, (blob.size or 0) / 1e6)
            self._download_sliced(blob, dst, chunk_bytes=128 * 1024 * 1024, max_workers=12)

        return local_dir
