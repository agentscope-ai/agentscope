# -*- coding: utf-8 -*-
"""Own a Windows command tree inside the existing FinShield job boundary."""
import ctypes
import sys
from typing import Any


def _error() -> OSError:
    """Read the Windows error immediately after the native call fails."""
    if sys.platform == "win32":
        return ctypes.WinError(ctypes.get_last_error())
    raise RuntimeError("Windows command jobs require Windows")


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", ctypes.c_uint32),
        ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t),
        ("active_process_limit", ctypes.c_uint32),
        ("affinity", ctypes.c_size_t),
        ("priority", ctypes.c_uint32),
        ("scheduling", ctypes.c_uint32),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class _ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("usage", ctypes.c_uint32),
        ("thread_id", ctypes.c_uint32),
        ("process_id", ctypes.c_uint32),
        ("base_priority", ctypes.c_int32),
        ("delta_priority", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class WindowsCommandJob:
    """Assign a suspended child before it can create any descendants.

    The nested job adds command lifetime control. The installed FinShield
    job and AppContainer continue to own authorization and confinement.
    """

    _kernel: Any
    _handle: Any

    def __init__(self) -> None:
        if sys.platform == "win32":
            self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        else:
            raise RuntimeError("Windows command jobs require Windows")
        handle, word, boolean = (
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int32,
        )
        signatures = {
            "CreateJobObjectW": (handle, [handle, ctypes.c_wchar_p]),
            "SetInformationJobObject": (boolean, [handle, word, handle, word]),
            "OpenProcess": (handle, [word, boolean, word]),
            "AssignProcessToJobObject": (boolean, [handle, handle]),
            "TerminateJobObject": (boolean, [handle, word]),
            "CloseHandle": (boolean, [handle]),
            "CreateToolhelp32Snapshot": (handle, [word, word]),
            "Thread32First": (
                boolean,
                [handle, ctypes.POINTER(_ThreadEntry)],
            ),
            "Thread32Next": (boolean, [handle, ctypes.POINTER(_ThreadEntry)]),
            "OpenThread": (handle, [word, boolean, word]),
            "ResumeThread": (word, [handle]),
        }
        for name, (result, arguments) in signatures.items():
            function = getattr(self._kernel, name)
            function.restype, function.argtypes = result, arguments
        self._handle = self._kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise _error()
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self._kernel.SetInformationJobObject(
            self._handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            error = _error()
            self.close()
            raise error

    def assign_and_resume(self, pid: int) -> None:
        """Keep the command suspended until job assignment succeeds."""
        process = self._kernel.OpenProcess(0x101, False, pid)
        if not process:
            raise _error()
        try:
            if not self._kernel.AssignProcessToJobObject(
                self._handle,
                process,
            ):
                raise _error()
            self._resume(pid)
        finally:
            self._kernel.CloseHandle(process)

    def _resume(self, pid: int) -> None:
        snapshot = self._kernel.CreateToolhelp32Snapshot(4, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise _error()
        try:
            entry = _ThreadEntry(size=ctypes.sizeof(_ThreadEntry))
            more = self._kernel.Thread32First(snapshot, ctypes.byref(entry))
            while more:
                if entry.process_id == pid:
                    thread = self._kernel.OpenThread(2, False, entry.thread_id)
                    if not thread:
                        raise _error()
                    try:
                        if self._kernel.ResumeThread(thread) == 0xFFFFFFFF:
                            raise _error()
                        return
                    finally:
                        self._kernel.CloseHandle(thread)
                more = self._kernel.Thread32Next(snapshot, ctypes.byref(entry))
            raise OSError("The suspended command thread was not found")
        finally:
            self._kernel.CloseHandle(snapshot)

    def terminate(self) -> None:
        """End only the command and descendants assigned to this job."""
        if not self._kernel.TerminateJobObject(self._handle, 1):
            raise _error()

    def close(self) -> None:
        """Release the job; its remaining commands cannot outlive it."""
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None
