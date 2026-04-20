#!/usr/bin/env python3
"""
Orchestrator for running SWE-bench tasks through Claude Code via the proxy gateway.

Flow:
1. Download SWE-bench tasks to tasks/
2. Clone required repos to repos/<lite|pro>/
3. Start gateway
4. Run Claude Code for each task
5. Cleanup
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


PYTHON = r"C:\Users\xieca\AppData\Local\Programs\Python\Python311\python.exe"

class TaskDownloader:
    LITE_DATASET = "princeton-nlp/SWE-bench_Lite"
    PRO_DATASET = "princeton-nlp/SWE-bench"

    def __init__(self, tasks_dir: Path = Path("tasks")):
        self.tasks_dir = tasks_dir
        self.tasks_dir.mkdir(parents=True, exist_ok=True)

    def ensure_tasks(self, task_type: str) -> Path:
        if task_type == "lite":
            filename = "swe_bench_lite_tasks.jsonl"
            dataset_name = self.LITE_DATASET
        elif task_type == "pro":
            filename = "swe_bench_pro_tasks.jsonl"
            dataset_name = self.PRO_DATASET
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        filepath = self.tasks_dir / filename
        if filepath.exists() and filepath.stat().st_size > 0:
            print(f"Tasks already exist at {filepath}")
            return filepath

        print(f"Downloading {dataset_name} to {filepath}...")
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split="test")

        with open(filepath, "w", encoding="utf-8") as f:
            for item in ds:
                f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

        print(f"Downloaded {len(ds)} tasks to {filepath}")
        return filepath


class RepoCloner:
    def __init__(self, repos_base: Path = Path("repos")):
        self.repos_base = repos_base

    def clone_for_tasks(self, tasks: list, task_type: str) -> list:
        type_dir = self.repos_base / task_type
        type_dir.mkdir(parents=True, exist_ok=True)

        repos_needed = set()
        for task in tasks:
            repos_needed.add(task["repo"])

        cloned = []
        for repo in sorted(repos_needed):
            repo_dir = type_dir / repo.replace("/", "__")
            if repo_dir.exists():
                print(f"  Repo {repo} already exists at {repo_dir}")
                cloned.append(repo_dir)
                continue

            url = f"https://github.com/{repo}.git"
            print(f"  Cloning {repo} to {repo_dir}...")
            result = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(repo_dir)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"  WARNING: Failed to clone {repo}: {result.stderr.strip()}")
                continue
            cloned.append(repo_dir)

        return cloned

    def checkout_commit(self, repo_dir: Path, commit_hash: str):
        if not repo_dir.exists():
            return
        subprocess.run(
            ["git", "fetch", "--depth", "1", "origin", commit_hash],
            cwd=repo_dir,
            capture_output=True,
        )
        subprocess.run(
            ["git", "checkout", commit_hash],
            cwd=repo_dir,
            capture_output=True,
        )


class GatewayManager:
    def __init__(self, port: int = 8082):
        self.port = port
        self.process = None

    def start(self, log_dir: Path) -> subprocess.Popen:
        self._kill_process_on_port()
        time.sleep(1)

        self.process = subprocess.Popen(
            [PYTHON, "scripts/gateway.py", "--port", str(self.port),
             "--log-dir", str(log_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        self._wait_for_ready()
        return self.process

    def _wait_for_ready(self, timeout: int = 30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = urllib.request.urlopen(
                    f"http://localhost:{self.port}/health", timeout=2
                )
                if resp.status == 200:
                    print(f"  Gateway is ready on port {self.port}")
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"Gateway did not start within {timeout}s on port {self.port}")

    def stop(self):
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        self._kill_process_on_port()

    def _kill_process_on_port(self):
        if os.name == "nt":
            result = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True
            )
            for line in result.stdout.splitlines():
                if f":{self.port}" in line and "LISTENING" in line:
                    parts = line.split()
                    pid = parts[-1]
                    subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, check=False)
        else:
            subprocess.run(["fuser", "-k", f"{self.port}/tcp"], capture_output=True, check=False)


class ClaudeCodeRunner:
    def __init__(self, settings_path: Path = None, timeout: int = 3600):
        project_root = Path(__file__).resolve().parent.parent
        self.settings_path = settings_path or (project_root / "config" / "settings.json")
        self.timeout = timeout  # seconds

    def run_task(self, task: dict, task_type: str, port: int, output_dir: Path) -> int:
        task_id = task["instance_id"]
        task_output_dir = output_dir / task_type / task_id
        task_output_dir.mkdir(parents=True, exist_ok=True)

        stdout_log = task_output_dir / "cc_stdout.jsonl"

        project_root = Path(__file__).resolve().parent.parent
        repo_name = task["repo"].replace("/", "__")
        repo_dir = project_root / "repos" / task_type / repo_name

        if repo_dir.exists() and task.get("base_commit"):
            print(f"  Checking out commit {task['base_commit']}...")
            subprocess.run(
                ["git", "fetch", "--depth", "1", "origin", task["base_commit"]],
                cwd=repo_dir,
                capture_output=True,
            )
            subprocess.run(
                ["git", "checkout", task["base_commit"]],
                cwd=repo_dir,
                capture_output=True,
            )

        # Build claude command
        claude_bin = "claude"
        if os.name == "nt":
            cmd_path = Path(os.environ.get("APPDATA", "")) / "npm" / "claude.cmd"
            if cmd_path.exists():
                claude_bin = str(cmd_path)
            else:
                claude_bin = "claude.cmd"

        cmd = [
            claude_bin,
            "--print",
            "--dangerously-skip-permissions",
            "--settings", str(self.settings_path),
            "-p", task["problem_statement"],
        ]

        if repo_dir.exists():
            cwd = str(repo_dir)
        else:
            cwd = str(Path(__file__).resolve().parent.parent)

        print(f"  Running: {' '.join(cmd[:4])} ... (timeout={self.timeout}s)")
        start_time = time.time()
        returncode = 0

        with open(stdout_log, "w", encoding="utf-8") as log_f:
            try:
                use_shell = os.name == "nt"
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=cwd,
                    shell=use_shell,
                )

                for line in process.stdout:
                    elapsed = time.time() - start_time
                    if elapsed >= self.timeout:
                        process.kill()
                        log_entry = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "elapsed_seconds": round(elapsed, 2),
                            "line": f"TIMEOUT: Task killed after {self.timeout}s ({self.timeout//3600}h)",
                        }
                        log_f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                        log_f.flush()
                        returncode = 124  # timeout exit code
                        break

                    timestamp = datetime.now(timezone.utc).isoformat()
                    log_entry = {
                        "timestamp": timestamp,
                        "elapsed_seconds": round(elapsed, 2),
                        "line": line.rstrip("\n"),
                    }
                    log_f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                    log_f.flush()

                if returncode == 0:
                    returncode = process.wait()
            except FileNotFoundError:
                log_entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": 0,
                    "line": "ERROR: claude command not found. Make sure Claude Code is installed.",
                }
                log_f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                returncode = 127

        return returncode


class Orchestrator:
    def __init__(self, task_type: str, task_ids: list = None, port: int = 8082, max_tasks: int = None, task_timeout: int = 3600):
        self.task_type = task_type
        self.task_ids = task_ids
        self.port = port
        self.max_tasks = max_tasks
        self.task_timeout = task_timeout
        self.output_dir = Path("output")

        self.task_downloader = TaskDownloader()
        self.repo_cloner = RepoCloner()
        self.gateway_manager = GatewayManager(port=port)
        self.claude_runner = ClaudeCodeRunner(timeout=task_timeout)

    def run(self):
        tasks_file = self.task_downloader.ensure_tasks(self.task_type)
        tasks = self._load_tasks(tasks_file)

        if self.task_ids:
            tasks = [t for t in tasks if t["instance_id"] in self.task_ids]

        if self.max_tasks:
            tasks = tasks[: self.max_tasks]

        print(f"\nRunning {len(tasks)} {self.task_type} tasks\n")

        self.repo_cloner.clone_for_tasks(tasks, self.task_type)

        for i, task in enumerate(tasks):
            task_id = task["instance_id"]
            print(f"\n{'='*60}")
            print(f"Task {i+1}/{len(tasks)}: {task_id}")
            print(f"{'='*60}")

            task_output_dir = self.output_dir / self.task_type / task_id
            task_output_dir.mkdir(parents=True, exist_ok=True)

            try:
                print("  Starting gateway...")
                self.gateway_manager.start(log_dir=task_output_dir)

                print("  Running Claude Code...")
                returncode = self.claude_runner.run_task(
                    task=task,
                    task_type=self.task_type,
                    port=self.port,
                    output_dir=self.output_dir,
                )
                print(f"  Task {task_id} completed with return code {returncode}")

            except Exception as e:
                print(f"  Task {task_id} failed: {e}")
                import traceback
                traceback.print_exc()

            finally:
                print("  Stopping gateway...")
                self.gateway_manager.stop()

            if i < len(tasks) - 1:
                time.sleep(2)

        print(f"\nAll {len(tasks)} tasks completed.")

    def _load_tasks(self, filepath: Path) -> list:
        tasks = []
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
        return tasks


def main():
    parser = argparse.ArgumentParser(description="SWE-bench task orchestrator")
    parser.add_argument("--type", choices=["lite", "pro"], required=True, help="Task type")
    parser.add_argument("--task-ids", nargs="*", default=None, help="Specific task IDs")
    parser.add_argument("--port", type=int, default=8082, help="Gateway port")
    parser.add_argument("--max-tasks", type=int, default=None, help="Max tasks to run")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-task timeout in seconds (default: 3600 = 1h)")
    args = parser.parse_args()

    orchestrator = Orchestrator(
        task_type=args.type,
        task_ids=args.task_ids,
        port=args.port,
        max_tasks=args.max_tasks,
        task_timeout=args.timeout,
    )
    orchestrator.run()


if __name__ == "__main__":
    main()
