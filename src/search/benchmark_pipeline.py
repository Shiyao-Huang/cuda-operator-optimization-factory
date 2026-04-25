#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any, Iterable


class PipelineError(RuntimeError):
    """Base pipeline error."""


class CommandExecutionError(PipelineError):
    def __init__(self, message: str, *, step: str, returncode: int | None = None,
                 stdout: str = "", stderr: str = "", command: list[str] | None = None) -> None:
        super().__init__(message)
        self.step = step
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.command = command or []


@dataclasses.dataclass
class CommandResult:
    command: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False


@dataclasses.dataclass
class RemoteConfig:
    host: str
    remote_workdir: str
    user: str | None = None
    port: int | None = None
    identity_file: str | None = None
    ssh_options: list[str] = dataclasses.field(default_factory=list)

    @property
    def destination(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return self.host


@dataclasses.dataclass
class GenerationTask:
    template: str
    output: str
    replacements: dict[str, Any] = dataclasses.field(default_factory=dict)
    enabled: bool = True


@dataclasses.dataclass
class BuildTask:
    generator: str | None = None
    build_dir: str = "build"
    build_type: str = "Release"
    cmake_configure_args: list[str] = dataclasses.field(default_factory=list)
    cmake_build_args: list[str] = dataclasses.field(default_factory=list)
    targets: list[str] = dataclasses.field(default_factory=list)
    timeout_sec: int = 1800


@dataclasses.dataclass
class BenchmarkTask:
    name: str
    executable: str
    args: list[str] = dataclasses.field(default_factory=list)
    cwd: str | None = None
    timeout_sec: int = 600
    expect_json: bool = True
    result_key: str | None = None
    tags: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class SyncTask:
    local_path: str
    remote_path: str
    enabled: bool = True


@dataclasses.dataclass
class StorageConfig:
    json_dir: str = "artifacts/benchmark_runs"
    sqlite_path: str = "artifacts/benchmark_runs/results.sqlite"


@dataclasses.dataclass
class PipelineConfig:
    project_root: str
    name: str = "cuda-benchmark-pipeline"
    target_device: str = "local-gpu"
    remote: RemoteConfig | None = None
    generation: list[GenerationTask] = dataclasses.field(default_factory=list)
    sync: list[SyncTask] = dataclasses.field(default_factory=list)
    build: BuildTask = dataclasses.field(default_factory=BuildTask)
    benchmarks: list[BenchmarkTask] = dataclasses.field(default_factory=list)
    storage: StorageConfig = dataclasses.field(default_factory=StorageConfig)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def project_root_path(self) -> Path:
        return Path(self.project_root).expanduser().resolve()

    @property
    def json_dir_path(self) -> Path:
        return self.project_root_path / self.storage.json_dir

    @property
    def sqlite_path_obj(self) -> Path:
        return self.project_root_path / self.storage.sqlite_path


class CommandRunner:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self, command: list[str], *, cwd: Path | None = None, timeout_sec: int = 600,
            env: dict[str, str] | None = None, step: str = "command") -> CommandResult:
        start = time.perf_counter()
        final_env = os.environ.copy()
        final_env.update(self.config.env)
        if env:
            final_env.update(env)
        actual_cwd = str((cwd or self.config.project_root_path).resolve())
        try:
            completed = subprocess.run(
                command,
                cwd=actual_cwd,
                env=final_env,
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.perf_counter() - start
            raise CommandExecutionError(
                f"步骤 {step} 超时（{timeout_sec}s）",
                step=step,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                command=command,
            ) from exc

        duration = time.perf_counter() - start
        result = CommandResult(
            command=command,
            cwd=actual_cwd,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_sec=duration,
            timed_out=False,
        )
        if completed.returncode != 0:
            raise CommandExecutionError(
                f"步骤 {step} 失败，退出码 {completed.returncode}",
                step=step,
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                command=command,
            )
        return result


class RemoteRunner(CommandRunner):
    def __init__(self, config: PipelineConfig, remote: RemoteConfig) -> None:
        super().__init__(config)
        self.remote = remote

    def _ssh_base(self) -> list[str]:
        cmd = ["ssh"]
        if self.remote.port:
            cmd += ["-p", str(self.remote.port)]
        if self.remote.identity_file:
            cmd += ["-i", self.remote.identity_file]
        for opt in self.remote.ssh_options:
            cmd += ["-o", opt]
        cmd.append(self.remote.destination)
        return cmd

    def _scp_base(self) -> list[str]:
        cmd = ["scp"]
        if self.remote.port:
            cmd += ["-P", str(self.remote.port)]
        if self.remote.identity_file:
            cmd += ["-i", self.remote.identity_file]
        for opt in self.remote.ssh_options:
            cmd += ["-o", opt]
        return cmd

    def run(self, command: list[str], *, cwd: Path | None = None, timeout_sec: int = 600,
            env: dict[str, str] | None = None, step: str = "remote-command") -> CommandResult:
        actual_cwd = cwd.as_posix() if cwd else self.remote.remote_workdir
        export_prefix = ""
        merged_env = dict(self.config.env)
        if env:
            merged_env.update(env)
        if merged_env:
            export_prefix = " ".join(
                f"{key}={shlex.quote(value)}" for key, value in merged_env.items()
            ) + " "
        shell_command = (
            f"cd {shlex.quote(actual_cwd)} && {export_prefix}" +
            " ".join(shlex.quote(part) for part in command)
        )
        return super().run(self._ssh_base() + [shell_command], cwd=self.config.project_root_path,
                           timeout_sec=timeout_sec, step=step)

    def sync_to_remote(self, local_path: Path, remote_path: str, *, step: str) -> CommandResult:
        local_abs = local_path.resolve()
        remote_dest = f"{self.remote.destination}:{remote_path}"
        return super().run(self._scp_base() + [str(local_abs), remote_dest],
                           cwd=self.config.project_root_path, timeout_sec=1200, step=step)

    def fetch_from_remote(self, remote_path: str, local_path: Path, *, step: str) -> CommandResult:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self.remote.destination}:{remote_path}"
        return super().run(self._scp_base() + [remote_src, str(local_path.resolve())],
                           cwd=self.config.project_root_path, timeout_sec=1200, step=step)


class ResultStore:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.config.json_dir_path.mkdir(parents=True, exist_ok=True)
        self.config.sqlite_path_obj.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.config.sqlite_path_obj)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
              run_id TEXT PRIMARY KEY,
              pipeline_name TEXT NOT NULL,
              target_device TEXT NOT NULL,
              started_at TEXT NOT NULL,
              finished_at TEXT,
              status TEXT NOT NULL,
              project_root TEXT NOT NULL,
              metadata_json TEXT,
              json_path TEXT,
              error_step TEXT,
              error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS benchmark_results (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              run_id TEXT NOT NULL,
              benchmark_name TEXT NOT NULL,
              kernel_name TEXT,
              problem_shape TEXT,
              time_ms_median REAL,
              time_ms_mean REAL,
              time_ms_min REAL,
              time_ms_max REAL,
              tflops REAL,
              bandwidth_gbs REAL,
              bandwidth_util REAL,
              compute_util REAL,
              correctness TEXT,
              raw_json TEXT,
              tags_json TEXT,
              FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );
            """
        )
        self.conn.commit()

    def write_run(self, payload: dict[str, Any]) -> Path:
        run_id = payload["run_id"]
        json_path = self.config.json_dir_path / f"{run_id}.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        error = payload.get("error") or {}
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs (
              run_id, pipeline_name, target_device, started_at, finished_at, status,
              project_root, metadata_json, json_path, error_step, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                payload.get("pipeline_name"),
                payload.get("target_device"),
                payload.get("started_at"),
                payload.get("finished_at"),
                payload.get("status"),
                payload.get("project_root"),
                json.dumps(payload.get("metadata") or {}, ensure_ascii=False),
                str(json_path),
                error.get("step"),
                error.get("message"),
            ),
        )
        self.conn.execute("DELETE FROM benchmark_results WHERE run_id = ?", (run_id,))
        for item in payload.get("benchmarks", []):
            self.conn.execute(
                """
                INSERT INTO benchmark_results (
                  run_id, benchmark_name, kernel_name, problem_shape,
                  time_ms_median, time_ms_mean, time_ms_min, time_ms_max,
                  tflops, bandwidth_gbs, bandwidth_util, compute_util,
                  correctness, raw_json, tags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    item.get("benchmark_name"),
                    item.get("kernel") or item.get("kernel_name"),
                    item.get("shape") or item.get("problem_shape"),
                    _to_float(item.get("time_ms_median")),
                    _to_float(item.get("time_ms_mean")),
                    _to_float(item.get("time_ms_min")),
                    _to_float(item.get("time_ms_max")),
                    _to_float(item.get("tflops")),
                    _to_float(item.get("bandwidth_gbs")),
                    _to_float(item.get("bandwidth_util")),
                    _to_float(item.get("compute_util")),
                    item.get("correctness"),
                    json.dumps(item, ensure_ascii=False),
                    json.dumps(item.get("tags") or {}, ensure_ascii=False),
                ),
            )
        self.conn.commit()
        return json_path


class BenchmarkPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.runner: CommandRunner
        if config.remote:
            self.runner = RemoteRunner(config, config.remote)
        else:
            self.runner = CommandRunner(config)
        self.store = ResultStore(config)

    def run(self) -> dict[str, Any]:
        started_at = utc_now()
        run_id = f"{started_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        payload: dict[str, Any] = {
            "run_id": run_id,
            "pipeline_name": self.config.name,
            "project_root": str(self.config.project_root_path),
            "target_device": self.config.target_device,
            "started_at": started_at.isoformat(),
            "finished_at": None,
            "status": "running",
            "metadata": self.config.metadata,
            "steps": [],
            "benchmarks": [],
        }

        try:
            payload["steps"].extend(self.generate_sources())
            payload["steps"].extend(self.sync_sources())
            payload["steps"].extend(self.build_project())
            benchmark_records, step_records = self.run_benchmarks()
            payload["benchmarks"] = benchmark_records
            payload["steps"].extend(step_records)
            payload["status"] = "success"
        except CommandExecutionError as exc:
            payload["status"] = "failed"
            payload["error"] = {
                "type": exc.__class__.__name__,
                "step": exc.step,
                "message": str(exc),
                "returncode": exc.returncode,
                "command": exc.command,
                "stdout": exc.stdout,
                "stderr": exc.stderr,
            }
        except Exception as exc:  # noqa: BLE001
            payload["status"] = "failed"
            payload["error"] = {
                "type": exc.__class__.__name__,
                "step": "pipeline",
                "message": str(exc),
            }
        finally:
            payload["finished_at"] = utc_now().isoformat()
            json_path = self.store.write_run(payload)
            payload["json_path"] = str(json_path)
        return payload

    def generate_sources(self) -> list[dict[str, Any]]:
        step_records: list[dict[str, Any]] = []
        for task in self.config.generation:
            if not task.enabled:
                continue
            template_path = (self.config.project_root_path / task.template).resolve()
            output_path = (self.config.project_root_path / task.output).resolve()
            content = template_path.read_text(encoding="utf-8")
            for key, value in task.replacements.items():
                content = content.replace(f"{{{{{key}}}}}", str(value))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            step_records.append({
                "step": "generate",
                "template": str(template_path),
                "output": str(output_path),
                "replacements": task.replacements,
                "status": "success",
            })
        return step_records

    def sync_sources(self) -> list[dict[str, Any]]:
        if not self.config.remote:
            return []
        assert isinstance(self.runner, RemoteRunner)
        step_records: list[dict[str, Any]] = []
        for task in self.config.sync:
            if not task.enabled:
                continue
            local_path = (self.config.project_root_path / task.local_path).resolve()
            remote_path = task.remote_path
            result = self.runner.sync_to_remote(local_path, remote_path, step=f"sync:{task.local_path}")
            step_records.append(_serialize_command_result("sync", result, extra={
                "local_path": str(local_path),
                "remote_path": remote_path,
            }))
        return step_records

    def build_project(self) -> list[dict[str, Any]]:
        build = self.config.build
        configure_cmd = [
            "cmake", "-S", ".", "-B", build.build_dir,
            "-DCMAKE_BUILD_TYPE=" + build.build_type,
        ]
        if build.generator:
            configure_cmd += ["-G", build.generator]
        configure_cmd += build.cmake_configure_args

        build_cmd = ["cmake", "--build", build.build_dir]
        if build.targets:
            build_cmd += ["--target", *build.targets]
        build_cmd += build.cmake_build_args

        step_records: list[dict[str, Any]] = []
        cwd = None if self.config.remote else self.config.project_root_path
        configure_result = self.runner.run(configure_cmd, cwd=cwd, timeout_sec=build.timeout_sec, step="cmake-configure")
        step_records.append(_serialize_command_result("cmake-configure", configure_result))
        build_result = self.runner.run(build_cmd, cwd=cwd, timeout_sec=build.timeout_sec, step="cmake-build")
        step_records.append(_serialize_command_result("cmake-build", build_result))
        return step_records

    def run_benchmarks(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        benchmark_rows: list[dict[str, Any]] = []
        step_records: list[dict[str, Any]] = []
        for task in self.config.benchmarks:
            if self.config.remote:
                cwd = Path(task.cwd) if task.cwd else Path(self.config.remote.remote_workdir)
            else:
                cwd = (self.config.project_root_path / task.cwd).resolve() if task.cwd else self.config.project_root_path
            result = self.runner.run(
                [task.executable, *task.args],
                cwd=cwd,
                timeout_sec=task.timeout_sec,
                step=f"benchmark:{task.name}",
            )
            step_records.append(_serialize_command_result(f"benchmark:{task.name}", result))
            parsed_rows = self._parse_benchmark_stdout(task, result.stdout)
            if not parsed_rows:
                parsed_rows = [{
                    "benchmark_name": task.name,
                    "correctness": infer_correctness(result.stdout + "\n" + result.stderr),
                    "raw_stdout": result.stdout,
                    "raw_stderr": result.stderr,
                    "tags": task.tags,
                }]
            for row in parsed_rows:
                row.setdefault("benchmark_name", task.name)
                row.setdefault("correctness", infer_correctness(result.stdout + "\n" + result.stderr))
                row.setdefault("tags", task.tags)
                benchmark_rows.append(row)
        return benchmark_rows, step_records

    def _parse_benchmark_stdout(self, task: BenchmarkTask, stdout: str) -> list[dict[str, Any]]:
        if not task.expect_json:
            return []
        payload = extract_json_payload(stdout)
        if payload is None:
            return []
        if isinstance(payload, dict):
            if task.result_key:
                payload = payload.get(task.result_key, [])
            else:
                payload = [payload]
        if not isinstance(payload, list):
            return []

        rows: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row.setdefault("benchmark_name", task.name)
            rows.append(row)
        return rows


def load_config(path: Path) -> PipelineConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    remote = RemoteConfig(**data["remote"]) if data.get("remote") else None
    generation = [GenerationTask(**item) for item in data.get("generation", [])]
    sync = [SyncTask(**item) for item in data.get("sync", [])]
    build = BuildTask(**data.get("build", {}))
    benchmarks = [BenchmarkTask(**item) for item in data.get("benchmarks", [])]
    storage = StorageConfig(**data.get("storage", {}))
    return PipelineConfig(
        project_root=data.get("project_root") or str(path.parent),
        name=data.get("name", "cuda-benchmark-pipeline"),
        target_device=data.get("target_device", "local-gpu"),
        remote=remote,
        generation=generation,
        sync=sync,
        build=build,
        benchmarks=benchmarks,
        storage=storage,
        env=data.get("env", {}),
        metadata=data.get("metadata", {}),
    )


def default_config(project_root: Path) -> PipelineConfig:
    return PipelineConfig(
        project_root=str(project_root),
        name="cuda-benchmark-pipeline",
        target_device="local-or-remote-gpu",
        build=BuildTask(
            build_dir="build",
            build_type="Release",
            cmake_configure_args=["-DCUDA_CASE_BUILD_BENCHMARKS=ON", "-DCUDA_CASE_BUILD_TESTS=ON"],
        ),
        benchmarks=[
            BenchmarkTask(
                name="benchmark_gemm",
                executable="./build/benchmarks/benchmark_gemm",
                args=["--json"],
                timeout_sec=900,
                tags={"family": "gemm", "precision": "fp32"},
            ),
            BenchmarkTask(
                name="benchmark_cublas_baseline",
                executable="./build/benchmarks/benchmark_cublas_baseline",
                timeout_sec=900,
                expect_json=False,
                tags={"family": "gemm", "baseline": "cublas"},
            ),
            BenchmarkTask(
                name="benchmark_gemm_wmma",
                executable="./build/benchmarks/benchmark_gemm_wmma",
                args=["--json"],
                timeout_sec=900,
                tags={"family": "gemm", "precision": "bf16", "kernel": "wmma"},
            ),
            BenchmarkTask(
                name="benchmark_gemm_level3",
                executable="./build/benchmarks/benchmark_gemm_level3",
                args=["--json"],
                timeout_sec=900,
                tags={"family": "gemm", "precision": "bf16", "kernel": "wmma-pipeline"},
            ),
        ],
        storage=StorageConfig(
            json_dir="artifacts/benchmark_runs",
            sqlite_path="artifacts/benchmark_runs/results.sqlite",
        ),
        metadata={
            "notes": "默认流水线：编译 + 运行现有 GEMM benchmark，可扩展到 attention/fp8/autotune。",
        },
    )


def extract_json_payload(text: str) -> Any | None:
    text = text.strip()
    if not text:
        return None
    matches = list(re.finditer(r"(?s)(\{.*\}|\[.*\])", text))
    for match in reversed(matches):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def infer_correctness(text: str) -> str:
    upper = text.upper()
    if "FAIL" in upper or "ERROR" in upper or "FAILED" in upper:
        return "fail"
    if "PASS" in upper or "SUCCESS" in upper:
        return "pass"
    return "unknown"


def _serialize_command_result(step: str, result: CommandResult, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "step": step,
        "status": "success",
        "command": result.command,
        "cwd": result.cwd,
        "returncode": result.returncode,
        "duration_sec": round(result.duration_sec, 3),
        "stdout_tail": tail_text(result.stdout),
        "stderr_tail": tail_text(result.stderr),
    }
    if extra:
        payload.update(extra)
    return payload


def tail_text(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text
    return text[-limit:]


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


EXAMPLE_CONFIG = {
    "name": "h800-benchmark-pipeline",
    "project_root": ".",
    "target_device": "H800",
    "remote": {
        "host": "connect.westb.seetacloud.com",
        "user": "root",
        "port": 47264,
        "remote_workdir": "/home/ubuntu/work/cudaCase"
    },
    "sync": [
        {
            "local_path": "src/search/benchmark_pipeline.py",
            "remote_path": "/home/ubuntu/work/cudaCase/src/search/benchmark_pipeline.py"
        }
    ],
    "build": {
        "build_dir": "build",
        "build_type": "Release",
        "cmake_configure_args": [
            "-DCUDA_CASE_CUDA_ARCHITECTURES=90",
            "-DCUDA_CASE_BUILD_BENCHMARKS=ON"
        ],
        "targets": ["benchmark_gemm", "benchmark_gemm_wmma", "benchmark_gemm_level3"]
    },
    "benchmarks": [
        {
            "name": "benchmark_gemm_wmma",
            "executable": "./build/benchmarks/benchmark_gemm_wmma",
            "args": ["--json"],
            "timeout_sec": 900,
            "tags": {"kernel_family": "gemm", "precision": "bf16"}
        }
    ],
    "storage": {
        "json_dir": "artifacts/benchmark_runs",
        "sqlite_path": "artifacts/benchmark_runs/results.sqlite"
    },
    "metadata": {
        "authoring_style": "karpathy-autoresearch-loop"
    }
}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CUDA benchmark 自动化流水线：代码生成、编译、运行、结果入库。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            示例：
              python3 src/search/benchmark_pipeline.py --write-example-config configs/benchmark_pipeline.h800.json
              python3 src/search/benchmark_pipeline.py --config configs/benchmark_pipeline.h800.json
            """
        ),
    )
    parser.add_argument("--config", type=Path, help="JSON 配置文件路径")
    parser.add_argument("--write-example-config", type=Path, help="写出示例配置并退出")
    parser.add_argument("--print-default-config", action="store_true", help="打印默认配置 JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    project_root = Path.cwd()

    if args.write_example_config:
        args.write_example_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_example_config.write_text(
            json.dumps(EXAMPLE_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"示例配置已写入: {args.write_example_config}")
        return 0

    if args.print_default_config:
        cfg = default_config(project_root)
        print(json.dumps(dataclasses.asdict(cfg), ensure_ascii=False, indent=2))
        return 0

    if args.config:
        config = load_config(args.config.resolve())
    else:
        config = default_config(project_root)

    pipeline = BenchmarkPipeline(config)
    result = pipeline.run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
