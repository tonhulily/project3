"""Download the public datasets, sample frames, crop the ROIs and write manifest.csv."""
import hashlib
import io
import os
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import httpx
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import build_hf_headers

from . import roi as R
from .sources import ATTACK_TO_ID, CELEBA_REPO, HF_ARCHIVES, HF_SOURCES, IMAGE_EXT, label_path, subject_of

JPEG_QUALITY = 95
DOWNLOAD_THREADS = 4
DOWNLOAD_TRIES = 4
_detector = None


def download(repo, path, local_dir, sha256=None):
    """Download one file and check its sha256; files served with the wrong content are dropped."""
    url = hf_hub_url(repo, path, repo_type="dataset")
    dest = os.path.join(local_dir, path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for t in range(DOWNLOAD_TRIES):
        try:
            h = hashlib.sha256()
            with httpx.stream("GET", url, headers=build_hf_headers(), follow_redirects=True,
                              timeout=httpx.Timeout(60, connect=30)) as r:
                r.raise_for_status()
                with open(dest + ".part", "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        h.update(chunk)
            if sha256 and h.hexdigest() != sha256:
                print(f"skip {repo}/{path}: server returns different content (sha256 mismatch)")
                os.remove(dest + ".part")
                return None
            os.replace(dest + ".part", dest)
            return dest
        except Exception as e:
            print(f"download error ({t + 1}/{DOWNLOAD_TRIES}) {repo}/{path}: {e!r}")
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                break
            time.sleep(5 * 2 ** t)
    print(f"skip {repo}/{path}: download failed")
    return None


def list_sources():
    api, rows, seen = HfApi(), [], set()
    for repo in HF_SOURCES:
        for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            if not hasattr(f, "lfs") or f.lfs is None:
                continue
            attack = label_path(repo, f.path)
            if attack is None or f.lfs.sha256 in seen:
                continue
            seen.add(f.lfs.sha256)
            rows.append(dict(repo=repo, path=f.path, sha256=f.lfs.sha256, size=f.size, attack=attack,
                             subject=subject_of(repo, f.path, attack),
                             kind="image" if f.path.lower().endswith(IMAGE_EXT) else "video"))
    return pd.DataFrame(rows)


def _init_worker(cache_dir):
    global _detector
    cv2.setNumThreads(1)
    _detector = R.load_detector(cache_dir)


def _save(out_dir, sample_id, rois):
    for name, img in rois.items():
        cv2.imwrite(os.path.join(out_dir, "rois", f"{sample_id}_{name}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def _process(job):
    try:
        return _extract(*job)
    except Exception as e:
        print(f"skip {job[1]['repo']}/{job[1]['path']}: {e!r}")
        return []


def _extract(local, meta, k, out_dir):
    if meta["kind"] == "video":
        frames = R.sample_video_frames(local, k)
    else:
        img = cv2.imread(local)
        frames = [] if img is None else [img]
    rows = []
    for j, frame in enumerate(frames):
        pts = R.detect_landmarks(_detector, frame)
        rois = None if pts is None else R.crop_rois(frame, pts)
        if rois is None:
            continue
        sid = f"{meta['video_id']}_{j:02d}"
        _save(out_dir, sid, rois)
        rows.append({**meta, "sample_id": sid, "frame": j})
    return rows


def _video_id(key):
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _meta(domain, repo, path, attack, subject, kind, key):
    return dict(video_id=_video_id(key), domain=domain, repo=repo, path=path, attack=attack,
                label=int(attack != "live"), attack_id=ATTACK_TO_ID.get(attack, -1),
                subject=subject, kind=kind)


def _run_jobs(jobs, out_dir, cache_dir, workers):
    with Pool(workers, initializer=_init_worker, initargs=(cache_dir,)) as pool:
        return [r for rows in pool.imap_unordered(_process, jobs) for r in rows]


def prepare_hf(files, out_dir, tmp_dir, frames_live, frames_attack, workers=4):
    rows = []
    for repo, group in files.groupby("repo", sort=False):
        dl_dir = os.path.join(tmp_dir, repo.replace("/", "__"))
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
            locals_ = list(ex.map(lambda f: download(repo, f.path, dl_dir, f.sha256), group.itertuples()))
        jobs = []
        for local, f in zip(locals_, group.itertuples()):
            if local is None:
                continue
            meta = _meta("axon", repo, f.path, f.attack, f.subject, f.kind, f.sha256)
            jobs.append((local, meta, frames_live if f.attack == "live" else frames_attack, out_dir))
        got = _run_jobs(jobs, out_dir, tmp_dir, workers)
        print(f"{repo}: {len(jobs)}/{len(group)} files -> {len(got)} samples")
        rows += got
        shutil.rmtree(dl_dir, ignore_errors=True)
    return rows


def prepare_archives(out_dir, tmp_dir, frames_live, frames_attack, workers=4):
    rows = []
    for repo, (member, attack) in HF_ARCHIVES.items():
        dl_dir = os.path.join(tmp_dir, repo.replace("/", "__"))
        tar_path = download(repo, member, dl_dir)
        if tar_path is None:
            continue
        with tarfile.open(tar_path) as tar:
            safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(os.path.join(dl_dir, "x"), **safe)
        jobs = []
        for root, _, names in os.walk(os.path.join(dl_dir, "x")):
            for n in names:
                rel = os.path.relpath(os.path.join(root, n), dl_dir).replace(os.sep, "/")
                if label_path(repo, rel) is None:
                    continue
                kind = "image" if n.lower().endswith(IMAGE_EXT) else "video"
                subject = f"{repo.split('/')[-1]}:{os.path.basename(root)}"
                meta = _meta("axon", repo, rel, attack, subject, kind, repo + rel)
                jobs.append((os.path.join(root, n), meta, frames_live if attack == "live" else frames_attack,
                             out_dir))
        got = _run_jobs(jobs, out_dir, tmp_dir, workers)
        print(f"{repo}: {len(jobs)} files -> {len(got)} samples")
        rows += got
        shutil.rmtree(dl_dir, ignore_errors=True)
    return rows


def prepare_celeba(out_dir, tmp_dir, per_class, shards=3, seed=0):
    import pyarrow.parquet as pq
    api = HfApi()
    parquet = sorted(f.path for f in api.list_repo_tree(CELEBA_REPO, repo_type="dataset", recursive=True)
                     if f.path.endswith(".parquet"))[:shards]
    detector = R.load_detector(tmp_dir)
    rng = np.random.default_rng(seed)
    rows, counts = [], {0: 0, 1: 0}
    for shard in parquet:
        local = download(CELEBA_REPO, shard, os.path.join(tmp_dir, "celeba"))
        if local is None:
            continue
        table = pq.read_table(local, columns=["cropped_image", "labels"]).to_pandas()
        for i in rng.permutation(len(table)):
            label = int(table.labels.iat[i])
            if counts[label] >= per_class:
                continue
            cell = table.cropped_image.iat[i]
            if not cell or not cell.get("bytes"):
                continue
            img = cv2.imdecode(np.frombuffer(cell["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            pts = R.detect_landmarks(detector, cv2.copyMakeBorder(img, 32, 32, 32, 32, cv2.BORDER_CONSTANT))
            pts = R.template_landmarks(img) if pts is None else pts - 32
            rois = R.crop_rois(img, pts)
            if rois is None:
                continue
            key = f"{shard}:{i}"
            meta = _meta("celeba", CELEBA_REPO, key, "live" if label == 0 else "celeba_spoof",
                         f"celeba:{os.path.basename(shard)}:{i // 50}", "image", key)
            meta["label"] = label
            sid = f"{meta['video_id']}_00"
            _save(out_dir, sid, rois)
            rows.append({**meta, "sample_id": sid, "frame": 0})
            counts[label] += 1
        if min(counts.values()) >= per_class:
            break
    shutil.rmtree(os.path.join(tmp_dir, "celeba"), ignore_errors=True)
    print(f"{CELEBA_REPO}: live={counts[0]} spoof={counts[1]}")
    return rows
