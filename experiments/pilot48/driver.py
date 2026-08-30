#!/usr/bin/env python3
"""
Pilot driver: 48 stratified APEX-Agents tasks x N models, lane-parallel.

Each lane owns one environment container (fresh container per run for state
isolation). Agent + grading run on the host via `uv run` inside run_one.py.

Resumable: a run whose output dir contains run_meta.json with terminal=true
is skipped.

Usage (from agents/ so the venv has httpx/huggingface_hub):
  cd agents && uv run python ../experiments/pilot48/driver.py [--lanes 4]
      [--models opus-4-5,haiku-4-5,gpt-oss-120b] [--tasks-per-domain 16]
      [--only-task <task_id>] [--dry-run]
"""

import argparse
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import httpx
from huggingface_hub import hf_hub_download

PILOT_DIR = Path(__file__).parent
ARCHIPELAGO_DIR = PILOT_DIR.parent.parent
AGENTS_DIR = ARCHIPELAGO_DIR / "agents"
ENVIRONMENT_DIR = ARCHIPELAGO_DIR / "environment"
OUTPUT_DIR = PILOT_DIR / "output"

HF_DATASET = "mercor/apex-agents"
IMAGE = "environment-environment:latest"
BASE_PORT = 8081
SEED = 42

DEFAULT_MODELS = ["opus-4-5", "haiku-4-5", "gpt-oss-120b"]

_print_lock = threading.Lock()


def log(msg: str):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_tasks(tasks_per_domain: int) -> list[dict]:
    sample_file = PILOT_DIR / "tasks_sample.json"
    if sample_file.exists():
        with open(sample_file) as f:
            return json.load(f)
    tasks_path = hf_hub_download(HF_DATASET, "tasks_and_rubrics.json", repo_type="dataset")
    with open(tasks_path) as f:
        tasks = json.load(f)
    by_domain: dict[str, list[dict]] = {}
    for t in tasks:
        by_domain.setdefault(t["domain"], []).append(t)
    rng = random.Random(SEED)
    sample = []
    for domain in sorted(by_domain):
        pool = sorted(by_domain[domain], key=lambda t: t["task_id"])
        picked = rng.sample(pool, min(tasks_per_domain, len(pool)))
        sample.extend(
            {"task_id": t["task_id"], "domain": domain, "world_id": t["world_id"]} for t in picked
        )
    with open(sample_file, "w") as f:
        json.dump(sample, f, indent=2)
    log(f"Sampled {len(sample)} tasks across {len(by_domain)} domains -> {sample_file}")
    return sample


def prefetch_worlds(sample: list[dict]):
    for world_id in sorted({t["world_id"] for t in sample}):
        log(f"Prefetching world {world_id}...")
        hf_hub_download(HF_DATASET, f"world_files_zipped/{world_id}.zip", repo_type="dataset")


def fresh_container(lane: int) -> str:
    name = f"apex-lane-{lane}"
    port = BASE_PORT + lane
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    r = subprocess.run(
        [
            "docker", "run", "-d", "--name", name,
            "-p", f"{port}:8080",
            "--env-file", str(ENVIRONMENT_DIR / ".env"),
            IMAGE,
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"docker run failed for {name}: {r.stderr[:500]}")
    url = f"http://localhost:{port}"
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                return url
        except httpx.RequestError:
            pass
        time.sleep(2)
    raise RuntimeError(f"environment {name} not healthy after 300s")


def run_task(lane: int, model_name: str, task_id: str) -> bool:
    out_dir = OUTPUT_DIR / model_name / task_id
    meta = out_dir / "run_meta.json"
    if meta.exists():
        try:
            if json.load(open(meta)).get("terminal"):
                log(f"[lane {lane}] SKIP {model_name}/{task_id} (already done)")
                return True
        except (json.JSONDecodeError, OSError):
            pass

    env_url = fresh_container(lane)
    cmd = [
        "uv", "run", "python", str(PILOT_DIR / "run_one.py"),
        "--task-id", task_id,
        "--model-dir", str(PILOT_DIR / "models" / model_name),
        "--env-url", env_url,
        "--output-dir", str(out_dir),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[lane {lane}] START {model_name}/{task_id} on {env_url}")
    with open(out_dir / "run_one.log", "w") as lf:
        r = subprocess.run(cmd, cwd=AGENTS_DIR, stdout=lf, stderr=subprocess.STDOUT, timeout=16200)
    ok = r.returncode == 0 and meta.exists()
    log(f"[lane {lane}] {'END' if ok else 'FAIL'} {model_name}/{task_id} (rc={r.returncode})")
    return ok


def lane_worker(lane: int, queue: "Queue[tuple[str, str] | None]"):
    while True:
        item = queue.get()
        if item is None:
            queue.task_done()
            break
        model_name, task_id = item
        try:
            ok = run_task(lane, model_name, task_id)
            if not ok:
                # one retry for transient env failures
                log(f"[lane {lane}] RETRY {model_name}/{task_id}")
                try:
                    run_task(lane, model_name, task_id)
                except Exception as e:  # noqa: BLE001
                    log(f"[lane {lane}] RETRY FAILED {model_name}/{task_id}: {e}")
        except Exception as e:  # noqa: BLE001
            log(f"[lane {lane}] ERROR {model_name}/{task_id}: {e}")
        finally:
            queue.task_done()
    subprocess.run(["docker", "rm", "-f", f"apex-lane-{lane}"], capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--tasks-per-domain", type=int, default=16)
    ap.add_argument("--only-task", default=None, help="run a single task id (smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        cfg = PILOT_DIR / "models" / m / "orchestrator_config.json"
        if not cfg.exists():
            log(f"ERROR: missing {cfg}")
            return 2

    sample = sample_tasks(args.tasks_per_domain)
    if args.only_task:
        sample = [t for t in sample if t["task_id"] == args.only_task]
        if not sample:
            tasks_path = hf_hub_download(HF_DATASET, "tasks_and_rubrics.json", repo_type="dataset")
            all_tasks = json.load(open(tasks_path))
            t = next((t for t in all_tasks if t["task_id"] == args.only_task), None)
            if not t:
                log(f"ERROR: task {args.only_task} not found")
                return 2
            sample = [{"task_id": t["task_id"], "domain": t["domain"], "world_id": t["world_id"]}]

    work = [(m, t["task_id"]) for m in models for t in sample]
    rng = random.Random(SEED)
    rng.shuffle(work)  # spread worlds/models across time
    log(f"{len(work)} runs ({len(models)} models x {len(sample)} tasks), {args.lanes} lanes")
    if args.dry_run:
        for w in work:
            print(w)
        return 0

    prefetch_worlds(sample)

    queue: "Queue[tuple[str, str] | None]" = Queue()
    for w in work:
        queue.put(w)
    threads = []
    for lane in range(args.lanes):
        queue.put(None)  # one sentinel per lane
        th = threading.Thread(target=lane_worker, args=(lane, queue), daemon=True)
        th.start()
        threads.append(th)
    queue.join()
    for th in threads:
        th.join(timeout=60)
    log("ALL RUNS COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
