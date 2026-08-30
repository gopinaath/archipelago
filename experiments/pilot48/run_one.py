#!/usr/bin/env python3
"""
Run one APEX-Agents task end-to-end against an already-running environment
container: populate -> agent -> snapshot -> grade -> run_meta.json.

Adapted from examples/hugging_face_task/main.py with three changes:
  1. No docker management here (the driver owns lane containers).
  2. Non-completed runs are recorded as Pass@1 = 0 instead of skipping scoring.
  3. The grading --initial-snapshot includes task_input_files overlaid on the
     world zip, so task inputs don't appear agent-created in the snapshot diff.

Usage:
  uv run python run_one.py --task-id <task_id> --model-dir models/opus-4-5 \
      --env-url http://localhost:8081 --output-dir output/opus-4-5/<task_id>
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, snapshot_download

PILOT_DIR = Path(__file__).parent
ARCHIPELAGO_DIR = PILOT_DIR.parent.parent
AGENTS_DIR = ARCHIPELAGO_DIR / "agents"
GRADING_DIR = ARCHIPELAGO_DIR / "grading"

HF_DATASET = "mercor/apex-agents"
SUBSYSTEMS = ["filesystem", ".apps_data"]

# System prompt from examples/hugging_face_task/main.py (kept identical).
SYSTEM_PROMPT = """You are an AI assistant that completes tasks by reasoning and using tools.

## Think Before Acting

Before making tool calls, briefly explain your reasoning in 1-3 sentences:
- What you learned from the previous step
- What you're doing next and why

Don't over-explain. Be concise but show your thinking.

## Tools

**Always Available (Meta-Tools):**
- `todo_write` - Task planning: create/update todos. Takes `todos` array [{id, content, status}] and `merge` boolean.
- `toolbelt_list_tools` / `toolbelt_inspect_tool` / `toolbelt_add_tool` / `toolbelt_remove_tool` - Tool management
- `final_answer` - Submit your answer (status: completed/blocked/failed)

**Domain Tools:** Use `toolbelt_list_tools` to discover, then `toolbelt_add_tool` to add them.

## Workflow

1. Plan: Use `todo_write` to create todos for complex tasks
2. Discover: Use `toolbelt_list_tools` to find relevant tools
3. Execute: Work through todos, use `todo_write` with `merge=true` to update status
4. Complete: Call `final_answer` (all todos must be completed/cancelled first)

## Rules

- Update todo status with `todo_write`: set `in_progress` when starting, `completed` when done
- Show your work for calculations
- `final_answer` is rejected if todos are incomplete
"""


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def populate_subsystems(env_url: str, root: Path, output_dir: Path, label: str):
    for subsystem in SUBSYSTEMS:
        subsystem_dir = root / subsystem
        if not subsystem_dir.exists():
            continue
        entries = list(subsystem_dir.rglob("*"))
        if not entries:
            continue
        tar_path = output_dir / f"{label}_{subsystem}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.dereference = True  # HF stores files as symlinks to blobs
            for entry in entries:
                tar.add(entry, arcname=str(entry.relative_to(subsystem_dir)), recursive=False)
        with open(tar_path, "rb") as f:
            resp = httpx.post(
                f"{env_url}/data/populate",
                files={"archive": (tar_path.name, f.read(), "application/gzip")},
                params={"subsystem": subsystem},
                timeout=600.0,
            )
        tar_path.unlink(missing_ok=True)
        if resp.status_code != 200:
            raise RuntimeError(f"populate {label}/{subsystem} failed: {resp.text[:500]}")
        log(f"  populated {label}/{subsystem}: {resp.json()}")


def tar_gz_to_zip(tar_gz_path: Path) -> Path:
    stem = tar_gz_path.stem
    if stem.endswith(".tar"):
        stem = stem[:-4]
    zip_path = tar_gz_path.parent / f"{stem}.zip"
    with tarfile.open(tar_gz_path, "r:gz") as tar:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for member in tar.getmembers():
                if member.isfile():
                    f = tar.extractfile(member)
                    if f is not None:
                        zf.writestr(member.name, f.read())
    return zip_path


def build_initial_zip(world_zip: Path, task_dir: Path | None, out_path: Path) -> Path:
    """World zip with task_input_files overlaid (task files win on collision)."""
    if task_dir is None or not task_dir.exists():
        shutil.copy(world_zip, out_path)
        return out_path
    overlay: dict[str, Path] = {}
    for subsystem in SUBSYSTEMS:
        sub = task_dir / subsystem
        if not sub.exists():
            continue
        for p in sub.rglob("*"):
            if p.is_file() or p.is_symlink():
                overlay[f"{subsystem}/{p.relative_to(sub)}"] = p
    with zipfile.ZipFile(world_zip, "r") as src, zipfile.ZipFile(
        out_path, "w", zipfile.ZIP_DEFLATED
    ) as dst:
        for info in src.infolist():
            if info.is_dir() or info.filename in overlay:
                continue
            dst.writestr(info, src.read(info))
        for arcname, p in overlay.items():
            dst.write(p.resolve(), arcname)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--model-dir", required=True, help="dir containing orchestrator_config.json")
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env_url = args.env_url.rstrip("/")
    started = time.time()

    tasks_path = hf_hub_download(HF_DATASET, "tasks_and_rubrics.json", repo_type="dataset")
    with open(tasks_path) as f:
        tasks = json.load(f)
    task = next((t for t in tasks if t["task_id"] == args.task_id), None)
    if task is None:
        log(f"ERROR: task not found: {args.task_id}")
        return 2

    world_id = task["world_id"]
    with open(model_dir / "orchestrator_config.json") as f:
        orchestrator_config = json.load(f)

    log(f"Task: {task['task_name']} | domain={task['domain']} | world={world_id}")
    log(f"Model: {orchestrator_config['model']}")

    # --- populate environment ---
    world_zip_cached = hf_hub_download(
        HF_DATASET, f"world_files_zipped/{world_id}.zip", repo_type="dataset"
    )
    world_zip = Path(world_zip_cached)

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(world_zip, "r") as zf:
            zf.extractall(tmp)
        populate_subsystems(env_url, Path(tmp), output_dir, "world")

    task_dir = None
    if task.get("task_input_files"):
        task_prefix = f"task_files/{task['task_id']}"
        snapshot_dir = snapshot_download(
            HF_DATASET, repo_type="dataset", allow_patterns=[f"{task_prefix}/**"]
        )
        task_dir = Path(snapshot_dir) / task_prefix
        if task_dir.exists():
            populate_subsystems(env_url, task_dir, output_dir, "task")
        else:
            task_dir = None

    # --- configure MCP servers ---
    with open(PILOT_DIR / "mcp_config_all_oss_servers.json") as f:
        mcp_config = json.load(f)
    resp = httpx.post(f"{env_url}/apps", json=mcp_config, timeout=600.0)
    resp.raise_for_status()
    log("MCP servers configured")

    # --- run agent ---
    trajectory_id = f"pilot48_{task['task_id']}_{uuid.uuid4().hex[:8]}"
    initial_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    with open(output_dir / "initial_messages.json", "w") as f:
        json.dump(initial_messages, f, indent=2)
    extra_args_file = output_dir / "orchestrator_extra_args.json"
    with open(extra_args_file, "w") as f:
        json.dump(orchestrator_config.get("extra_args") or {}, f)

    trajectory_file = output_dir / "trajectory.json"
    agent_cmd = [
        "uv", "run", "python", "-m", "runner.main",
        "--trajectory-id", trajectory_id,
        "--initial-messages", str(output_dir / "initial_messages.json"),
        "--mcp-gateway-url", f"{env_url}/mcp/",
        "--agent-config", str(PILOT_DIR / "agent_config.json"),
        "--orchestrator-model", orchestrator_config["model"],
        "--orchestrator-extra-args", str(extra_args_file),
        "--output", str(trajectory_file),
    ]
    log("Running agent...")
    agent_log = output_dir / "agent_stdout.log"
    with open(agent_log, "w") as lf:
        result = subprocess.run(
            agent_cmd, cwd=AGENTS_DIR, stdout=lf, stderr=subprocess.STDOUT, timeout=11400
        )
    if result.returncode != 0:
        log(f"WARNING: agent exited with code {result.returncode}")

    agent_status = None
    usage = None
    n_messages = 0
    if trajectory_file.exists():
        with open(trajectory_file) as f:
            trajectory = json.load(f)
        agent_status = trajectory.get("status")
        usage = trajectory.get("usage") or {}
        usage.pop("call_log", None)
        n_messages = len(trajectory.get("messages") or [])
    log(f"Agent status: {agent_status} ({n_messages} messages)")

    # --- final snapshot ---
    log("Saving final snapshot...")
    final_tar_gz = output_dir / "final_snapshot.tar.gz"
    with httpx.stream("POST", f"{env_url}/data/snapshot", timeout=1800.0) as resp:
        resp.raise_for_status()
        with open(final_tar_gz, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)
    final_zip = tar_gz_to_zip(final_tar_gz)
    final_tar_gz.unlink(missing_ok=True)

    # --- grade ---
    grades_file = output_dir / "grades.json"
    final_score = 0.0
    grading_status = "not_graded_agent_" + str(agent_status)
    if agent_status == "completed":
        initial_zip = build_initial_zip(world_zip, task_dir, output_dir / "initial_snapshot.zip")
        verifiers = [
            {
                "verifier_id": c["verifier_id"],
                "verifier_version": 1,
                "world_id": world_id,
                "task_id": task["task_id"],
                "eval_config_id": "ec_output_llm",
                "verifier_values": {"criteria": c["criteria"], "is_primary_objective": i == 0},
                "verifier_index": i,
                "verifier_dependencies": None,
            }
            for i, c in enumerate(task.get("rubric", []))
        ]
        with open(output_dir / "verifiers.json", "w") as f:
            json.dump(verifiers, f, indent=2)

        grading_cmd = [
            "uv", "run", "python", "-m", "runner.main",
            "--grading-run-id", f"gr_{uuid.uuid4().hex[:8]}",
            "--trajectory-id", trajectory_id,
            "--initial-snapshot", str(initial_zip),
            "--final-snapshot", str(final_zip),
            "--trajectory", str(trajectory_file),
            "--grading-settings", str(PILOT_DIR / "grading_settings.json"),
            "--verifiers", str(output_dir / "verifiers.json"),
            "--eval-configs", str(PILOT_DIR / "eval_configs.json"),
            "--scoring-config", str(PILOT_DIR / "scoring_config.json"),
            "--output", str(grades_file),
        ]
        log("Running grading...")
        grading_log = output_dir / "grading_stdout.log"
        with open(grading_log, "w") as lf:
            result = subprocess.run(
                grading_cmd, cwd=GRADING_DIR, stdout=lf, stderr=subprocess.STDOUT, timeout=3600
            )
        if result.returncode != 0:
            log(f"WARNING: grading exited with code {result.returncode}")
        if grades_file.exists():
            with open(grades_file) as f:
                grades = json.load(f)
            grading_status = grades.get("grading_run_status")
            final_score = (grades.get("scoring_results") or {}).get("final_score") or 0.0
            initial_zip.unlink(missing_ok=True)
    else:
        # Paper protocol: exceeding step limit / failure counts as a failed task.
        with open(grades_file, "w") as f:
            json.dump(
                {
                    "grading_run_status": grading_status,
                    "verifier_results": [],
                    "scoring_results": {"final_score": 0.0},
                },
                f,
                indent=2,
            )

    run_meta = {
        "task_id": task["task_id"],
        "task_name": task["task_name"],
        "domain": task["domain"],
        "world_id": world_id,
        "model": orchestrator_config["model"],
        "model_name": model_dir.name,
        "agent_status": agent_status,
        "grading_status": grading_status,
        "final_score": final_score,
        "pass_at_1": bool(agent_status == "completed" and final_score >= 0.999),
        "n_messages": n_messages,
        "usage": usage,
        "duration_seconds": round(time.time() - started, 1),
        "terminal": True,
    }
    with open(output_dir / "run_meta.json", "w") as f:
        json.dump(run_meta, f, indent=2)
    log(f"DONE task={task['task_id']} score={final_score} pass={run_meta['pass_at_1']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
