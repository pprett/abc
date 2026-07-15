# /// script
# requires-python = ">=3.10"
# dependencies = ["tyro"]
# ///
"""Batch-export every ABC-130k HF task to the training format and sync it to S3.

For each task folder under data/train (and data/val where it exists) this runs
export_hf_task.py into a per-task cache, uploads the converted episodes to
S3 under <dest>/<task>/{train,val}_real/, drops a _COMPLETE.json marker, then
deletes the local cache. Completed tasks are skipped on re-run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import tyro


HF, REPO = "https://huggingface.co", "XDOF/ABC-130k"
UA = "abc-minimal-batch-hf/1.0"
DEST = "s3://rerun-datasets-scratch-446437544659-us-east-1-an/abc-130k/abcdl/"
ROOT = Path(__file__).resolve().parent
MARKER = "_COMPLETE.json"


@dataclass
class Config:
    """Convert every HF task and sync the results to S3."""

    dest: Annotated[str, tyro.conf.arg(help="S3 destination prefix.")] = DEST
    split: Annotated[Literal["train", "val", "all"], tyro.conf.arg(help="Splits to convert.")] = "all"
    repo_id: Annotated[str, tyro.conf.arg(help="HF dataset repo id.")] = REPO
    revision: Annotated[str, tyro.conf.arg(help="HF revision.")] = "main"
    hf_token: Annotated[
        str | None,
        tyro.conf.arg(help="HF token; otherwise use HF_TOKEN or HUGGING_FACE_HUB_TOKEN."),
    ] = None
    work: Annotated[Path, tyro.conf.arg(help="Local scratch root for per-task caches.")] = Path("/tmp/abc_batch")
    tasks: Annotated[
        tuple[str, ...],
        tyro.conf.arg(help="Only these tasks; default is every task on the train split."),
    ] = ()
    limit: Annotated[int | None, tyro.conf.arg(help="Process at most this many tasks.")] = None
    workers: Annotated[int, tyro.conf.arg(help="Conversion workers per task.")] = 4
    max_episodes: Annotated[int | None, tyro.conf.arg(help="Per-split episode cap for smoke tests.")] = None
    retries: Annotated[int, tyro.conf.arg(help="Attempts per task before giving up.")] = 2
    force: Annotated[bool, tyro.conf.arg(help="Re-do tasks that already have a marker in S3.")] = False
    dry_run: Annotated[bool, tyro.conf.arg(help="List the plan; do not download, convert, or upload.")] = False
    keep_local: Annotated[bool, tyro.conf.arg(help="Keep the per-task cache after a successful upload.")] = False


def token(cfg: Config) -> str | None:
    vals = [cfg.hf_token, os.getenv("HF_TOKEN"), os.getenv("HUGGING_FACE_HUB_TOKEN")]
    return next((v.strip() for v in vals if v and v.strip()), None)


def open_hf(url: str, tok: str | None):
    head = {"User-Agent": UA} | ({"Authorization": f"Bearer {tok}"} if tok else {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=300)


def next_page(link: str | None) -> str | None:
    for part in (link or "").split(","):
        if 'rel="next"' in part:
            return part[part.find("<") + 1 : part.find(">")]
    return None


def list_dir(cfg: Config, path: str, tok: str | None) -> list[dict] | None:
    """Top-level entries of an HF tree path, or None when the path does not exist."""
    quoted = urllib.parse.quote(path.strip("/"), safe="/")
    url = f"{HF}/api/datasets/{cfg.repo_id}/tree/{cfg.revision}/{quoted}"
    out: list[dict] = []
    while url:
        try:
            with open_hf(url, tok) as r:
                payload, link = json.loads(r.read()), r.headers.get("Link")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (401, 403):
                raise RuntimeError(
                    "HF access denied. Accept XDOF/ABC-130k access and set HF_TOKEN or pass --hf-token."
                ) from e
            raise
        if isinstance(payload, dict) and "error" in payload:
            raise RuntimeError(payload["error"])
        out += payload
        url = next_page(link)
    return out


def list_tasks(cfg: Config, tok: str | None) -> list[str]:
    if cfg.tasks:
        return list(cfg.tasks)
    entries = list_dir(cfg, "data/train", tok)
    if entries is None:
        raise RuntimeError(f"no data/train in {cfg.repo_id}@{cfg.revision}")
    names = sorted(Path(e["path"]).name for e in entries if e.get("type") == "directory")
    return names[: cfg.limit] if cfg.limit is not None else names


def splits_for(cfg: Config, task: str, tok: str | None) -> list[str]:
    """Splits that actually carry episodes for this task (val is absent for some)."""
    want = ("train", "val") if cfg.split == "all" else (cfg.split,)
    return [s for s in want if list_dir(cfg, f"data/{s}/{task}", tok)]


def s3(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["aws", "s3", *args], check=True, text=True, capture_output=capture)


def preflight(cfg: Config) -> None:
    if not shutil.which("aws"):
        raise RuntimeError("aws CLI not found on PATH; install it to upload to S3.")
    try:
        subprocess.run(
            ["aws", "sts", "get-caller-identity"], check=True, text=True, capture_output=True
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"no usable AWS credentials: {e.stderr.strip()}") from e
    bucket = cfg.dest.removeprefix("s3://").split("/", 1)[0]
    try:
        s3("ls", f"s3://{bucket}", capture=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"cannot list s3://{bucket}: {e.stderr.strip()}") from e


def done_tasks(cfg: Config) -> set[str]:
    """Tasks whose marker is already in S3, from one recursive listing."""
    try:
        out = s3("ls", "--recursive", cfg.dest, capture=True).stdout
    except subprocess.CalledProcessError:
        return set()
    prefix = cfg.dest.removeprefix("s3://").split("/", 1)[1] if "/" in cfg.dest.removeprefix("s3://") else ""
    keys = (line.split(maxsplit=3)[3] for line in out.splitlines() if len(line.split(maxsplit=3)) == 4)
    return {
        Path(k.removeprefix(prefix)).parts[0]
        for k in keys
        if k.endswith("/" + MARKER) and k.startswith(prefix)
    }


def export(cfg: Config, task: str, split: str, cache: Path, tok: str | None) -> None:
    cmd = [
        sys.executable, "export_hf_task.py",
        "--task", task,
        "--split", split,
        "--repo-id", cfg.repo_id,
        "--revision", cfg.revision,
        "--cache", str(cache),
        "--workers", str(cfg.workers),
    ]
    if cfg.max_episodes is not None:
        cmd += ["--max-episodes", str(cfg.max_episodes)]
    env = os.environ | ({"HF_TOKEN": tok} if tok else {})
    print("[export]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def upload(cfg: Config, task: str, splits: list[str], cache: Path) -> dict:
    base = cfg.dest.rstrip("/") + "/" + task
    counts = {}
    for split in splits:
        src = cache / f"{split}_real"
        if not src.is_dir():
            raise RuntimeError(f"{task}/{split}: export produced no {src.name}")
        counts[split] = sum(1 for p in src.iterdir() if p.is_dir())
        print(f"[sync] {src} -> {base}/{split}_real/", flush=True)
        s3("sync", str(src), f"{base}/{split}_real/", "--only-show-errors")
    return counts


def mark(cfg: Config, task: str, splits: list[str], counts: dict, cache: Path) -> None:
    body = {
        "task": task,
        "repo_id": cfg.repo_id,
        "revision": cfg.revision,
        "splits": splits,
        "episodes": counts,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = cache / MARKER
    tmp.write_text(json.dumps(body, indent=2))
    s3("cp", str(tmp), f"{cfg.dest.rstrip('/')}/{task}/{MARKER}", "--only-show-errors")


def run_task(cfg: Config, task: str, tok: str | None) -> str:
    splits = splits_for(cfg, task, tok)
    if not splits:
        print(f"[warn] {task}: no episodes for split={cfg.split}; skipping", flush=True)
        return "empty"
    cache = (cfg.work / task).expanduser()
    try:
        for split in splits:
            export(cfg, task, split, cache, tok)
        counts = upload(cfg, task, splits, cache)
        mark(cfg, task, splits, counts, cache)
        print(f"[done] {task}: {counts}", flush=True)
        return "ok"
    finally:
        if not cfg.keep_local:
            shutil.rmtree(cache, ignore_errors=True)


def main(cfg: Config) -> None:
    tok = token(cfg)
    if not cfg.dry_run:
        preflight(cfg)
    tasks = list_tasks(cfg, tok)
    skip = set() if (cfg.force or cfg.dry_run) else done_tasks(cfg)
    todo = [t for t in tasks if t not in skip]
    print(f"[plan] {len(tasks)} tasks, {len(skip)} already in S3, {len(todo)} to do -> {cfg.dest}")
    if cfg.dry_run:
        for t in todo:
            print(f"  {t}: splits={splits_for(cfg, t, tok)}")
        return

    results: dict[str, str] = {}
    for i, task in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {task} ===", flush=True)
        for attempt in range(1, cfg.retries + 1):
            try:
                results[task] = run_task(cfg, task, tok)
                break
            except Exception as e:  # keep the batch alive; report at the end
                print(f"[error] {task} attempt {attempt}/{cfg.retries}: {e}", flush=True)
                if attempt == cfg.retries:
                    results[task] = f"failed: {e}"
                else:
                    time.sleep(5 * attempt)

    bad = {t: r for t, r in results.items() if r.startswith("failed")}
    print(f"\n[summary] ok={sum(r == 'ok' for r in results.values())} "
          f"empty={sum(r == 'empty' for r in results.values())} failed={len(bad)}")
    for t, r in bad.items():
        print(f"  {t}: {r}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main(tyro.cli(Config))
