"""Parallel resumable downloader for official HAM10000 metadata and images."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_DIRS, LABEL_CODES, METADATA_CSV, RAW_DATA_DIR  # noqa: E402

DATAVERSE_DATASET_API = (
    "https://dataverse.harvard.edu/api/datasets/:persistentId/"
    "?persistentId=doi:10.7910/DVN/DBW86T"
)
DATAVERSE_FILE_API = "https://dataverse.harvard.edu/api/access/datafile/{file_id}"
ISIC_IMAGES_URL = (
    "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip"
)
EXPECTED_IMAGE_COUNT = 10015
EXPECTED_LESION_COUNT = 7470
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SkinCancerAI/1.0"


def _http_open(url: str, method: str = "GET", headers: dict[str, str] | None = None, timeout: int = 30):
    """Open a URL with a standard User-Agent header."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, method=method, headers=req_headers)
    return urllib.request.urlopen(req, timeout=timeout)


def download_metadata() -> Path:
    """Download official HAM10000 metadata from Harvard Dataverse and normalize to CSV."""
    if METADATA_CSV.is_file():
        existing = pd.read_csv(METADATA_CSV)
        if len(existing) == EXPECTED_IMAGE_COUNT:
            print(f"Metadata already verified: {METADATA_CSV} ({len(existing)} rows)")
            return METADATA_CSV

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching HAM10000 metadata record from Harvard Dataverse...")
    with _http_open(DATAVERSE_DATASET_API, timeout=30) as resp:
        dataset_meta = json.loads(resp.read().decode("utf-8"))

    files = dataset_meta["data"]["latestVersion"]["files"]
    metadata_entry = None
    for entry in files:
        label = entry.get("label", "")
        if label.startswith("HAM10000_metadata"):
            metadata_entry = entry
            break

    if metadata_entry is None:
        raise RuntimeError("Could not find HAM10000_metadata in Harvard Dataverse response.")

    file_id = metadata_entry["dataFile"]["id"]
    temp_path = RAW_DATA_DIR / "HAM10000_metadata.tmp"

    downloaded = False
    for suffix in ("?format=original", ""):
        url = DATAVERSE_FILE_API.format(file_id=file_id) + suffix
        try:
            with _http_open(url, timeout=60) as resp, open(temp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            downloaded = True
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404) and suffix:
                continue
            raise

    if not downloaded:
        raise RuntimeError("Failed to download HAM10000 metadata from Harvard Dataverse.")

    df = pd.read_csv(temp_path, sep=None, engine="python")
    assert len(df) == EXPECTED_IMAGE_COUNT, (
        f"Expected {EXPECTED_IMAGE_COUNT} metadata rows, got {len(df)}"
    )
    assert df["lesion_id"].nunique() == EXPECTED_LESION_COUNT, (
        f"Expected {EXPECTED_LESION_COUNT} lesions, got {df['lesion_id'].nunique()}"
    )
    assert set(df["dx"].unique()) == set(LABEL_CODES), (
        f"Unexpected dx classes: {set(df['dx'].unique())}"
    )

    df.to_csv(METADATA_CSV, index=False)
    temp_path.unlink(missing_ok=True)
    print(f"Downloaded and verified metadata -> {METADATA_CSV} ({len(df)} rows)")
    return METADATA_CSV


def _count_extracted_images() -> int:
    """Count total .jpg files across configured IMAGE_DIRS."""
    total = 0
    for directory in IMAGE_DIRS:
        if directory.is_dir():
            total += sum(1 for p in directory.iterdir() if p.suffix.lower() == ".jpg")
    return total


def download_images_parallel(
    workers: int = 8,
    chunk_mb: int = 16,
    benchmark_seconds: float | None = None,
) -> None:
    """Download ISIC2018_Task3_Training_Input.zip in parallel Range chunks and extract."""
    if _count_extracted_images() >= EXPECTED_IMAGE_COUNT:
        print("All 10,015 images already extracted.")
        return

    zip_path = RAW_DATA_DIR / "ISIC2018_Task3_Training_Input.zip"
    if zip_path.is_file() and zip_path.stat().st_size > 2_500_000_000:
        print(f"Found existing archive {zip_path}; extracting without deleting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(RAW_DATA_DIR)
        extracted_dir = RAW_DATA_DIR / "ISIC2018_Task3_Training_Input"
        jpg_count = (
            sum(1 for p in extracted_dir.iterdir() if p.suffix.lower() == ".jpg")
            if extracted_dir.is_dir()
            else 0
        )
        assert jpg_count == EXPECTED_IMAGE_COUNT, (
            f"Expected {EXPECTED_IMAGE_COUNT} extracted JPGs in {extracted_dir}, got {jpg_count}"
        )
        print(f"Verified {jpg_count} images in {extracted_dir} (kept archive zip).")
        return

    with _http_open(ISIC_IMAGES_URL, method="HEAD", timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])

    assert total_size > 2_500_000_000, f"Unexpectedly small Content-Length: {total_size}"
    total_mb = total_size / (1024 * 1024)
    print(f"Target archive: {total_mb:.1f} MB ({total_size:,} bytes) with {workers} workers")

    chunks_dir = RAW_DATA_DIR / ".chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = chunk_mb * 1024 * 1024

    tasks: list[tuple[int, int, int, Path]] = []
    idx = 0
    offset = 0
    already_cached_bytes = 0
    while offset < total_size:
        end = min(offset + chunk_size - 1, total_size - 1)
        expected_len = end - offset + 1
        chunk_path = chunks_dir / f"chunk_{idx:04d}.part"
        if chunk_path.is_file() and chunk_path.stat().st_size == expected_len:
            already_cached_bytes += expected_len
        else:
            tasks.append((idx, offset, end, chunk_path))
        offset = end + 1
        idx += 1

    print(
        f"Total chunks: {idx} | Already cached: {already_cached_bytes / (1024 * 1024):.1f} MB "
        f"| Remaining chunks: {len(tasks)}"
    )

    stop_event = threading.Event()
    bytes_lock = threading.Lock()
    session_bytes = 0
    completed_bytes = already_cached_bytes
    start_time = time.monotonic()

    def _download_chunk(chunk_idx: int, start: int, end: int, final_path: Path) -> None:
        nonlocal session_bytes, completed_bytes
        expected_len = end - start + 1
        tmp_path = final_path.with_suffix(".tmp")

        for attempt in range(1, 4):
            if stop_event.is_set():
                tmp_path.unlink(missing_ok=True)
                return
            try:
                headers = {"Range": f"bytes={start}-{end}"}
                written = 0
                with _http_open(ISIC_IMAGES_URL, headers=headers, timeout=45) as resp:
                    status = getattr(resp, "status", 206)
                    if status not in (200, 206):
                        raise RuntimeError(f"HTTP {status} for chunk {chunk_idx}")
                    with open(tmp_path, "wb") as out_f:
                        while not stop_event.is_set():
                            block = resp.read(65536)
                            if not block:
                                break
                            out_f.write(block)
                            n = len(block)
                            written += n
                            with bytes_lock:
                                session_bytes += n
                                completed_bytes += n

                if stop_event.is_set():
                    tmp_path.unlink(missing_ok=True)
                    return

                if written != expected_len:
                    raise IOError(
                        f"Chunk {chunk_idx} incomplete: got {written}, expected {expected_len}"
                    )
                tmp_path.replace(final_path)
                return
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                if attempt == 3 or stop_event.is_set():
                    if not stop_event.is_set():
                        raise RuntimeError(f"Chunk {chunk_idx} failed after 3 attempts: {exc}") from exc
                    return
                time.sleep(1.5 * attempt)

    def _progress_reporter() -> None:
        last_print = time.monotonic()
        while not stop_event.is_set():
            time.sleep(0.5)
            now = time.monotonic()
            elapsed = now - start_time
            if benchmark_seconds is not None and elapsed >= benchmark_seconds:
                stop_event.set()
                break
            if now - last_print >= 10.0:
                last_print = now
                with bytes_lock:
                    cur_done = completed_bytes
                    cur_sess = session_bytes
                speed_mbps = (cur_sess / (1024 * 1024)) / max(elapsed, 0.1)
                done_mb = cur_done / (1024 * 1024)
                pct = 100.0 * cur_done / total_size
                rem_mb = max(0.0, total_mb - done_mb)
                eta_min = (rem_mb / speed_mbps) / 60.0 if speed_mbps > 0 else 9999.0
                print(
                    f"Downloaded {done_mb:.1f} / {total_mb:.1f} MB ({pct:.1f}%) "
                    f"| Speed: {speed_mbps:.2f} MB/s | ETA: {eta_min:.1f} min",
                    flush=True,
                )

    reporter = threading.Thread(target=_progress_reporter, daemon=True)
    reporter.start()

    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_chunk, *t) for t in tasks]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                errors.append(exc)
                stop_event.set()

    elapsed_total = max(time.monotonic() - start_time, 0.1)
    if benchmark_seconds is not None:
        stop_event.set()
        reporter.join(timeout=2.0)
        # Clean up any leftover .tmp files
        for tmp_file in chunks_dir.glob("*.tmp"):
            tmp_file.unlink(missing_ok=True)
        speed_mbps = (session_bytes / (1024 * 1024)) / elapsed_total
        rem_mb = max(0.0, total_mb - (completed_bytes / (1024 * 1024)))
        eta_min = (rem_mb / speed_mbps) / 60.0 if speed_mbps > 0 else 9999.0
        print(
            f"Benchmark complete ({elapsed_total:.1f}s): downloaded {session_bytes / (1024 * 1024):.1f} MB "
            f"| BENCHMARK_SPEED_MBPS={speed_mbps:.3f} ETA_MIN={eta_min:.1f}"
        )
        return

    stop_event.set()
    reporter.join(timeout=2.0)
    if errors:
        raise errors[0]

    # Concatenate verified chunks into zip
    zip_path = RAW_DATA_DIR / "ISIC2018_Task3_Training_Input.zip"
    print(f"Combining {idx} chunks into {zip_path}...")
    with open(zip_path, "wb") as out_zip:
        for chunk_i in range(idx):
            part_path = chunks_dir / f"chunk_{chunk_i:04d}.part"
            with open(part_path, "rb") as part_f:
                shutil.copyfileobj(part_f, out_zip, length=4 * 1024 * 1024)

    actual_size = zip_path.stat().st_size
    assert actual_size == total_size, (
        f"Assembled zip size mismatch: {actual_size} != {total_size}"
    )
    shutil.rmtree(chunks_dir, ignore_errors=True)

    print(f"Extracting {zip_path} into {RAW_DATA_DIR}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    extracted_dir = RAW_DATA_DIR / "ISIC2018_Task3_Training_Input"
    jpg_count = (
        sum(1 for p in extracted_dir.iterdir() if p.suffix.lower() == ".jpg")
        if extracted_dir.is_dir()
        else 0
    )
    assert jpg_count == EXPECTED_IMAGE_COUNT, (
        f"Expected {EXPECTED_IMAGE_COUNT} extracted JPGs in {extracted_dir}, got {jpg_count}"
    )

    zip_path.unlink()
    print(f"Verified {jpg_count} images in {extracted_dir} and removed archive zip.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official HAM10000 dataset.")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel HTTP Range workers.")
    parser.add_argument(
        "--benchmark-seconds",
        type=float,
        default=None,
        help="Run a timed speed benchmark and stop cleanly.",
    )
    args = parser.parse_args()

    download_metadata()
    download_images_parallel(
        workers=args.workers,
        benchmark_seconds=args.benchmark_seconds,
    )


if __name__ == "__main__":
    main()
