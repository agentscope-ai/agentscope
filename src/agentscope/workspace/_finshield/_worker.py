# -*- coding: utf-8 -*-
"""Standalone, stdlib-first worker executed by the installed FinShield CLI.

This file is passed to the protected interpreter, not imported from a writable
workspace. AgentScope is imported only after checking the native boundary.
"""
import asyncio
import base64
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def encode(value: Any) -> Any:
    """Encode binary results without changing their contents."""
    if isinstance(value, bytes):
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def decode(value: Any) -> Any:
    """Decode the transport's explicit binary representation."""
    if isinstance(value, dict):
        if set(value) == {"bytes"}:
            return base64.b64decode(value["bytes"], validate=True)
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def check_confinement() -> None:
    """Refuse ordinary host execution before importing AgentScope."""
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        security = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        security.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        security.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        token = wintypes.HANDLE()
        if not security.OpenProcessToken(
            kernel.GetCurrentProcess(),
            8,
            ctypes.byref(token),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            active, size = wintypes.DWORD(), wintypes.DWORD()
            if not security.GetTokenInformation(
                token,
                29,
                ctypes.byref(active),
                ctypes.sizeof(active),
                ctypes.byref(size),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if active.value:
                return
        finally:
            kernel.CloseHandle(token)
    elif sys.platform == "darwin":
        library = ctypes.CDLL("/usr/lib/libsandbox.dylib", use_errno=True)
        library.sandbox_check.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.sandbox_check.restype = ctypes.c_int
        if library.sandbox_check(os.getpid(), None, 0) == 1:
            return
    elif sys.platform == "linux":
        status = dict(
            line.split(":", 1)
            for line in Path("/proc/self/status")
            .read_text(
                encoding="utf-8",
            )
            .splitlines()
            if ":" in line
        )
        if (
            status.get("NoNewPrivs", "").strip() == "1"
            and status.get("Seccomp", "").strip() == "2"
            and int(status.get("CapEff", "1").strip(), 16) == 0
        ):
            return
    raise RuntimeError("FinShield worker requires native confinement")


async def exec_posix(
    command: list[str],
    *,
    cwd: str,
    timeout: float | None = None,
) -> Any:
    """Own a command group so pipes and descendants end with the operation."""
    from agentscope.tool import ExecResult

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as error:
        return ExecResult(127, b"", str(error).encode("utf-8"))

    async def stop() -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.communicate()

    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout,
        )
    except asyncio.TimeoutError:
        await stop()
        return ExecResult(-1, b"", b"timed out")
    except asyncio.CancelledError:
        await asyncio.shield(stop())
        raise
    return ExecResult(process.returncode or 0, stdout, stderr)


async def exec_windows(
    command: list[str],
    *,
    cwd: str,
    timeout: float | None = None,
) -> Any:
    """End inherited output pipes by terminating the exact command job."""
    from agentscope.tool import ExecResult
    from agentscope.workspace._finshield._windows import WindowsCommandJob

    job = WindowsCommandJob()
    try:
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                # CREATE_NO_WINDOW | CREATE_SUSPENDED
                creationflags=0x08000004,
            )
        except OSError as error:
            return ExecResult(127, b"", str(error).encode("utf-8"))
        try:
            job.assign_and_resume(process.pid)
        except BaseException:
            process.kill()
            await process.communicate()
            raise
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout,
            )
        except asyncio.TimeoutError:
            job.terminate()
            await process.communicate()
            return ExecResult(-1, b"", b"timed out")
        except asyncio.CancelledError:
            job.terminate()
            await asyncio.shield(process.communicate())
            raise
        return ExecResult(process.returncode or 0, stdout, stderr)
    finally:
        job.close()


async def dispatch(request: dict[str, Any]) -> Any:
    """Run a fixed set of Backend operations in the protected process."""
    from agentscope.tool import LocalBackend

    workdir = request["workdir"]
    action = request["action"]
    if action == "initialize":
        for path in [workdir, *request["args"]]:
            os.makedirs(path, exist_ok=True)
        from agentscope.tool._builtin import _backend

        return {
            "glob_helper": str(
                Path(_backend.__file__).parent
                / "_scripts"
                / "_glob_helper.py",
            ),
        }
    os.chdir(workdir)
    if action in {
        "list_skills",
        "add_skill",
        "add_skill_archive",
        "remove_skill",
    }:
        from agentscope.workspace import LocalWorkspace

        workspace = LocalWorkspace(workdir=workdir)
        await workspace.initialize()
        try:
            arguments = decode(request["args"])
            if action == "add_skill_archive":
                data = arguments.pop(0)

                async def chunks() -> Any:
                    yield data

                arguments.insert(0, chunks())
            return await getattr(workspace, action)(
                *arguments,
                **request.get("kwargs", {}),
            )
        finally:
            await workspace.close()
    if action == "seed_skills":
        import shutil

        destination = request["args"][0]
        if os.path.isdir(destination) and os.listdir(destination):
            return None
        for source in request["args"][1]:
            if not os.path.isfile(os.path.join(source, "SKILL.md")):
                raise FileNotFoundError(f"SKILL.md missing in {source}")
            name = os.path.basename(os.path.normpath(source))
            target, counter = os.path.join(destination, name), 1
            while os.path.exists(target):
                target = os.path.join(destination, f"{name}-{counter}")
                counter += 1
            shutil.copytree(source, target)
        return None
    allowed = {
        "exec_shell",
        "read_file",
        "write_file",
        "write_file_atomic",
        "realpath",
        "realpaths",
        "expanduser",
        "file_exists",
        "is_dir",
        "list_dir",
        "scandir",
        "stat",
        "stat_mtime",
        "delete_path",
    }
    if action not in allowed:
        raise ValueError(f"Unsupported FinShield worker operation: {action}")
    arguments = decode(request["args"])
    if action == "exec_shell":
        execute = exec_windows if os.name == "nt" else exec_posix
        return await execute(
            *arguments,
            **decode(request.get("kwargs", {})),
        )
    if action == "delete_path":
        # Windows cannot remove a directory held as the worker current cwd.
        arguments[0] = os.path.abspath(arguments[0])
        os.chdir(os.path.dirname(workdir))
    backend = LocalBackend(workdir=workdir)
    return await getattr(backend, action)(
        *arguments,
        **decode(request.get("kwargs", {})),
    )


async def run_request(request: dict[str, Any]) -> Any:
    """Let a POSIX launcher cancellation drain the owned command group."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if os.name == "posix" and task is not None:
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        return await dispatch(request)
    finally:
        if os.name == "posix":
            loop.remove_signal_handler(signal.SIGTERM)


def main() -> None:
    """Consume an authenticated request, then return an operation result."""
    check_confinement()
    mcp = sys.argv[1] in {"--mcp-env", "--mcp-file"}
    if sys.argv[1] == "--mcp-env":
        payload = os.environ.pop("AGENTSCOPE_FINSHIELD_MCP_REQUEST").encode()
    elif sys.argv[1] == "--stdin":
        payload = sys.stdin.buffer.read()
    else:
        arguments = sys.argv[2:] if mcp else sys.argv[1:]
        path = Path(arguments[0])
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != arguments[1]:
            raise RuntimeError("FinShield request digest mismatch")
        path.unlink()
    request = json.loads(payload)
    if sys.platform == "linux":
        if os.readlink("/proc/self/ns/mnt") == request["parent_namespace"]:
            raise RuntimeError("FinShield requires a separate mount namespace")
    if mcp:
        # Raw MCP owns stdout/stdin. No JSON wrapper or banner goes there.
        result = subprocess.run(
            request["command"],
            cwd=request["workdir"],
            check=False,
            env={**os.environ, **request.get("env", {})},
        )
        raise SystemExit(result.returncode)
    try:
        reply = {
            "confined": True,
            "value": encode(asyncio.run(run_request(request))),
        }
    except Exception as error:
        reply = {
            "confined": True,
            "error": {
                "type": type(error).__name__,
                "errno": getattr(error, "errno", 0),
                "message": str(error),
            },
        }
    print(json.dumps(reply, ensure_ascii=True))


if __name__ == "__main__":
    main()
