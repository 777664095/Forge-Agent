from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_SENSITIVE_ENV_PREFIXES = (
    "FORGE_",
    "OPENAI_",
    "DEEPSEEK_",
    "ANTHROPIC_",
    "DASHSCOPE_",
    "GEMINI_",
    "GOOGLE_API",
    "AWS_",
    "AZURE_",
    "GCP_",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)
_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "CREDENTIAL",
    "PRIVATE_KEY",
)


def build_sanitized_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(upper.startswith(prefix) for prefix in _SENSITIVE_ENV_PREFIXES):
            continue
        if any(sub in upper for sub in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        clean[key] = value
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        clean.update(extra_env)
    return clean


class SandboxConfig(BaseModel):
    mode: Literal["auto", "native", "docker", "basic"] = "auto"
    memory_limit_mb: int = Field(default=512, ge=64, le=8192)
    max_processes: int = Field(default=32, ge=4, le=512)
    docker_image: str = Field(default="python:3.12-slim", min_length=1)
    docker_network_none: bool = True
    docker_cpus: float = Field(default=1.0, gt=0, le=16.0)


class SandboxResult(BaseModel):
    backend: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: int = 0


# Win32 Job Object structs and constants (64-bit / 32-bit aligned via ctypes).
if sys.platform == "win32":
    from ctypes import wintypes

    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _WindowsJobSandbox:
        def __init__(self, *, memory_limit_mb: int, max_processes: int) -> None:
            self._k32 = ctypes.windll.kernel32
            self._k32.CreateJobObjectW.restype = wintypes.HANDLE
            self._k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            self._k32.OpenProcess.restype = wintypes.HANDLE
            self._k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self._k32.SetInformationJobObject.restype = wintypes.BOOL
            self._k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            self._k32.AssignProcessToJobObject.restype = wintypes.BOOL
            self._k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            self._k32.TerminateJobObject.restype = wintypes.BOOL
            self._k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            self._k32.CloseHandle.restype = wintypes.BOOL
            self._k32.CloseHandle.argtypes = [wintypes.HANDLE]

            self._job: int | None = self._k32.CreateJobObjectW(None, None)
            if not self._job:
                self._job = None
                return

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = (
                _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                | _JOB_OBJECT_LIMIT_JOB_MEMORY
            )
            info.BasicLimitInformation.ActiveProcessLimit = max_processes
            info.JobMemoryLimit = memory_limit_mb * 1024 * 1024

            ok = self._k32.SetInformationJobObject(
                self._job,
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                # Fall back to kill-on-close only if host nested job restricts memory/process quotas.
                info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                info.JobMemoryLimit = 0
                info.BasicLimitInformation.ActiveProcessLimit = 0
                self._k32.SetInformationJobObject(
                    self._job,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )

        def assign_pid(self, pid: int) -> bool:
            if not self._job:
                return False
            proc_handle = self._k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not proc_handle:
                return False
            try:
                return bool(self._k32.AssignProcessToJobObject(self._job, proc_handle))
            finally:
                self._k32.CloseHandle(proc_handle)

        def terminate(self) -> None:
            if self._job:
                self._k32.TerminateJobObject(self._job, 1)

        def close(self) -> None:
            if self._job:
                self._k32.CloseHandle(self._job)
                self._job = None


class CommandSandbox:
    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def resolved_backend(self) -> str:
        if self.config.mode == "docker":
            return "docker"
        if self.config.mode == "basic":
            return "basic"
        if sys.platform == "win32":
            return "windows_job"
        return "posix_rlimit"

    def build_docker_args(
        self, command: str, workspace_root: Path, container_name: str
    ) -> list[str]:
        ws = str(workspace_root.resolve())
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            f"--memory={self.config.memory_limit_mb}m",
            f"--memory-swap={self.config.memory_limit_mb}m",
            f"--cpus={self.config.docker_cpus}",
            f"--pids-limit={self.config.max_processes}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--tmpfs",
            "/tmp:size=64m,noexec,nosuid,nodev",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{ws}:/workspace",
            "-w",
            "/workspace",
        ]
        if self.config.docker_network_none:
            args.append("--network=none")
        args.extend([self.config.docker_image, "sh", "-c", command])
        return args

    async def execute(
        self,
        command: str,
        workspace_root: Path,
        *,
        timeout_sec: float = 15.0,
    ) -> SandboxResult:
        backend = self.resolved_backend()
        if backend == "docker":
            return await self._execute_docker(command, workspace_root, timeout_sec=timeout_sec)
        return await self._execute_native(command, workspace_root, backend=backend, timeout_sec=timeout_sec)

    async def _execute_native(
        self,
        command: str,
        workspace_root: Path,
        *,
        backend: str,
        timeout_sec: float,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        env = build_sanitized_env()
        win_job = (
            _WindowsJobSandbox(
                memory_limit_mb=self.config.memory_limit_mb,
                max_processes=self.config.max_processes,
            )
            if (sys.platform == "win32" and backend == "windows_job")
            else None
        )

        kwargs: dict[str, object] = {
            "cwd": str(workspace_root.resolve()),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
        }
        if sys.platform != "win32":
            kwargs["start_new_session"] = True

        proc = await asyncio.create_subprocess_shell(command, **kwargs)  # type: ignore[arg-type]
        if win_job is not None and proc.pid:
            win_job.assign_pid(proc.pid)

        timed_out = False
        stdout_b = b""
        stderr_b = b""
        try:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                timed_out = True
                if win_job is not None:
                    # Atomically terminates cmd.exe and the entire child process tree.
                    win_job.terminate()
                elif sys.platform != "win32" and proc.pid:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=2.0)
                except asyncio.TimeoutError:
                    await proc.wait()
        finally:
            if win_job is not None:
                win_job.close()
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()
            await asyncio.sleep(0)

        duration_ms = int((time.perf_counter() - t0) * 1000)
        return SandboxResult(
            backend=backend,
            exit_code=proc.returncode,
            stdout=stdout_b.decode("utf-8", errors="replace").strip(),
            stderr=stderr_b.decode("utf-8", errors="replace").strip(),
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    async def _execute_docker(
        self,
        command: str,
        workspace_root: Path,
        *,
        timeout_sec: float,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        container_name = f"forge-sbx-{uuid.uuid4().hex[:10]}"
        docker_args = self.build_docker_args(command, workspace_root, container_name)

        proc = await asyncio.create_subprocess_exec(
            *docker_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        stdout_b = b""
        stderr_b = b""
        try:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                timed_out = True
                kill_proc = await asyncio.create_subprocess_exec(
                    "docker",
                    "rm",
                    "-f",
                    container_name,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await kill_proc.wait()
                try:
                    stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
        finally:
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()
            await asyncio.sleep(0)

        duration_ms = int((time.perf_counter() - t0) * 1000)
        return SandboxResult(
            backend="docker",
            exit_code=proc.returncode,
            stdout=stdout_b.decode("utf-8", errors="replace").strip(),
            stderr=stderr_b.decode("utf-8", errors="replace").strip(),
            timed_out=timed_out,
            duration_ms=duration_ms,
        )
