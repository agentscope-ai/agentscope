# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""PowerShell tool test cases."""

import base64
import shutil
import subprocess
import sys
import unittest
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from pytest import MonkeyPatch

from agentscope.permission import PermissionBehavior, PermissionContext
from agentscope.tool import ExecResult, LocalBackend, PowerShell


class PowerShellInterfaceTest(IsolatedAsyncioTestCase):
    """Test the public PowerShell interface and conservative permissions."""

    async def test_public_interface_is_conservative(self) -> None:
        """Expose the command schema without auto-allowing any command."""
        backend = LocalBackend()
        tool = PowerShell(cwd="workspace", backend=backend)

        self.assertEqual(tool.name, "PowerShell")
        self.assertFalse(tool.is_read_only)
        self.assertFalse(tool.is_concurrency_safe)
        self.assertIn("command", tool.input_schema["properties"])
        self.assertEqual(tool.input_schema["required"], ["command"])
        self.assertEqual(
            tool.input_schema["properties"]["timeout"]["minimum"],
            1,
        )
        self.assertEqual(tool._cwd, "workspace")
        self.assertIs(tool._backend, backend)
        self.assertIn("Glob", tool.description)
        self.assertIn("Read", tool.description)
        self.assertIn("Write", tool.description)
        self.assertIn("600000", tool.description)

        decision = await tool.check_permissions(
            {"command": "Get-Location"},
            PermissionContext(),
        )
        self.assertEqual(
            decision.behavior,
            PermissionBehavior.ASK,
        )
        self.assertFalse(decision.bypass_immune)
        self.assertEqual(
            await tool.generate_suggestions(
                {"command": "Get-Location"},
            ),
            [],
        )


class PowerShellExecutionTest(IsolatedAsyncioTestCase):
    """Test PowerShell command execution through the backend."""

    async def test_call_uses_encoded_command_and_cwd(self) -> None:
        """Encode commands for PowerShell and pass cwd to the backend."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(0, b"", b""),
            ExecResult(0, b"ok\r\n", b""),
        ]
        tool = PowerShell(cwd="workspace", backend=backend)
        tail = "\nGet-Location"
        command = "#".ljust(4400 - len(tail), "'") + tail
        chunks = [chunk async for chunk in await tool(command=command)]

        argv = backend.exec_shell.await_args_list[1].args[0]
        self.assertEqual(
            argv[:-1],
            [
                "pwsh",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
            ],
        )
        wrapper = base64.b64decode(argv[-1]).decode("utf-16-le")
        self.assertIn("[Console]::OutputEncoding", wrapper)
        self.assertIn(tail, wrapper)
        command_line = subprocess.list2cmdline(argv) + "\0"
        self.assertLessEqual(len(command_line.encode("utf-16-le")) // 2, 32767)
        self.assertEqual(
            backend.exec_shell.await_args_list[1].kwargs,
            {"cwd": "workspace", "timeout": 120.0},
        )
        self.assertEqual(chunks[0].content[0].text, "ok\n")
        self.assertEqual(chunks[0].state, "running")

    async def test_mixed_clixml_preserves_streams_and_unicode(self) -> None:
        """Render stream records separately and preserve direct stderr."""
        header = "#< CLIXML\r\n"
        prefix = "native #< CLIXML\r\n#< CLIXML suffix_x0041_\r\n"
        direct = "\x1b[32mnative_x0041_\x1b[0m\r\n"
        records = (
            '<Objs xmlns="http://schemas.microsoft.com/powershell/2004/04">'
            '<S S="warning">first</S><S S="verbose">second</S>'
            '<S S="debug">third</S><Obj S="information">'
            "<ToString>fourth</ToString></Obj>"
            '<S S="Error">_x001B_[31m_xD83D__xDE80__x001B_[0m'
            "_x000D__x000A_</S></Objs>"
        )
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(
            0,
            b"",
            (prefix + header + direct + records).encode("utf-8"),
        )
        tool = PowerShell(backend=backend)

        chunks = [chunk async for chunk in await tool(command="example")]

        self.assertEqual(
            [chunk.content[0].text for chunk in chunks],
            [
                "native #< CLIXML\n#< CLIXML suffix_x0041_\n"
                "\x1b[32mnative_x0041_\x1b[0m\n"
                "first\nsecond\nthird\nfourth\n🚀\n",
            ],
        )

    async def test_native_stderr_inside_xml_is_preserved(self) -> None:
        """Keep the full diagnostic when native output splits XML records."""
        stderr = (
            '#< CLIXML\n<Objs><S S="Error">failure</S>'
            'native &amp; detail\n<S S="warning">warning</S></Objs>'
        )
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(0, b"", stderr.encode())
        tool = PowerShell(backend=backend)

        chunks = [chunk async for chunk in await tool(command="example")]

        self.assertEqual([chunk.content[0].text for chunk in chunks], [stderr])

    async def test_clixml_stderr_is_decoded(self) -> None:
        """Turn PowerShell's CLIXML error stream back into readable text."""
        clixml = (
            "#< CLIXML\r\n"
            '<Objs Version="1.1.0.1" '
            'xmlns="http://schemas.microsoft.com/powershell/2004/04">'
            '<S S="Error">_x001B_[31;1mWrite-Error: _x001B_[0m'
            "_x000D__x000A_</S>"
            '<S S="Error">boom_x000D__x000A_</S>'
            "</Objs>"
        ).encode("utf-8")
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(0, b"", b""),
            ExecResult(1, b"", clixml),
        ]
        tool = PowerShell(backend=backend)

        chunks = [
            chunk async for chunk in await tool(command="Write-Error 'boom'")
        ]

        text = chunks[0].content[0].text
        self.assertNotIn("#< CLIXML", text)
        self.assertNotIn("\x1b", text)
        self.assertNotIn("_x00", text)
        self.assertIn("Write-Error:", text)
        self.assertIn("boom", text)

    async def test_plain_stderr_is_kept(self) -> None:
        """Leave a native command's stderr untouched."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(0, b"", b""),
            ExecResult(1, b"", b"plain error\r\n"),
        ]
        tool = PowerShell(backend=backend)

        chunks = [chunk async for chunk in await tool(command="failing")]

        self.assertIn("plain error", chunks[0].content[0].text)

    async def test_malformed_clixml_falls_back_to_raw_text(self) -> None:
        """Keep the raw text when the CLIXML payload cannot be parsed."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(0, b"", b""),
            ExecResult(
                1,
                b"",
                b'#< CLIXML\r\n<Objs><S S="Error">unterminated',
            ),
        ]
        tool = PowerShell(backend=backend)

        chunks = [chunk async for chunk in await tool(command="broken")]

        self.assertIn("unterminated", chunks[0].content[0].text)

    @unittest.skipUnless(
        sys.platform == "win32" or shutil.which("pwsh"),
        "PowerShell is required",
    )
    async def test_diagnostics_are_plain_text(self) -> None:
        """Keep PowerShell messages and direct stderr readable together."""
        tool = PowerShell()
        if sys.platform == "win32":
            tool._executable = "powershell.exe"
        command = (
            "$detail = [char]::ConvertFromUtf32(0x1F680)\n"
            '[Console]::Error.WriteLine("before-$detail")\n'
            'Write-Warning "warning-$detail"\n'
            'Write-Information "info-$detail" -InformationAction Continue\n'
            'Write-Error "error-$detail"\n'
            '[Console]::Error.WriteLine("stderr-$detail")'
        )

        with MonkeyPatch.context() as env:
            env.setenv("TERM", "xterm-256color")
            chunks = [chunk async for chunk in await tool(command=command)]

        self.assertEqual([chunk.state for chunk in chunks], ["running"])
        text = chunks[0].content[0].text
        for label in ("before", "warning", "info", "error", "stderr"):
            self.assertIn(f"{label}-\U0001f680", text)
        self.assertNotIn("#< CLIXML", text)
        self.assertNotIn("\x1b", text)

    async def test_prefers_pwsh_and_caches_resolution(self) -> None:
        """Probe modern PowerShell once and reuse it for later calls."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(0, b"", b""),
            ExecResult(0, b"first", b""),
            ExecResult(0, b"second", b""),
        ]
        tool = PowerShell(backend=backend)

        first = [chunk async for chunk in await tool(command="'first'")]
        second = [chunk async for chunk in await tool(command="'second'")]

        self.assertEqual(first[0].content[0].text, "first")
        self.assertEqual(second[0].content[0].text, "second")
        self.assertEqual(backend.exec_shell.await_count, 3)
        self.assertEqual(
            [call.args[0][0] for call in backend.exec_shell.await_args_list],
            ["pwsh", "pwsh", "pwsh"],
        )

    async def test_falls_back_to_windows_powershell(self) -> None:
        """Use powershell.exe when pwsh is unavailable."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(127, b"", b"not found"),
            ExecResult(0, b"", b""),
            ExecResult(0, b"legacy", b""),
        ]
        tool = PowerShell(backend=backend)

        chunks = [chunk async for chunk in await tool(command="'legacy'")]

        self.assertEqual(chunks[0].content[0].text, "legacy")
        self.assertEqual(
            [call.args[0][0] for call in backend.exec_shell.await_args_list],
            ["pwsh", "powershell.exe", "powershell.exe"],
        )

    async def test_nonzero_exit_returns_error_with_both_streams(self) -> None:
        """Report stdout and stderr when PowerShell exits unsuccessfully."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(
            3,
            b"partial\r\n",
            b"failed\r\n",
        )
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Write-Error 'failed'; exit 3",
            )
        ]

        self.assertEqual(chunks[0].state, "error")
        self.assertEqual(
            chunks[0].content[0].text,
            "Command failed: Write-Error 'failed'; exit 3\n"
            "\nStdout:\npartial\n"
            "\nStderr:\nfailed\n",
        )

    async def test_timeout_returns_specific_error(self) -> None:
        """Report the timeout with the output captured before it."""
        clixml = (
            "#< CLIXML\r\n"
            '<Objs Version="1.1.0.1" '
            'xmlns="http://schemas.microsoft.com/powershell/2004/04">'
            '<S S="Error">boom_x000D__x000A_</S>'
            "</Objs>"
        ).encode("utf-8")
        for stdout, stderr, output in (
            (b"", b"", ""),
            (
                b"partial\r\n",
                clixml,
                "\n\nStdout:\npartial\n\nStderr:\nboom",
            ),
        ):
            with self.subTest(stdout=stdout):
                backend = AsyncMock()
                backend.exec_shell.return_value = ExecResult(
                    -1,
                    stdout,
                    b"timed out",
                    stderr,
                )
                tool = PowerShell(backend=backend)

                chunks = [
                    chunk
                    async for chunk in await tool(
                        command="Start-Sleep -Seconds 5",
                        timeout=100,
                    )
                ]

                self.assertEqual(chunks[0].state, "error")
                self.assertEqual(
                    chunks[0].content[0].text,
                    "Command timed out after 100ms: Start-Sleep -Seconds 5"
                    + output,
                )

    async def test_success_preserves_unicode_and_normalizes_newlines(
        self,
    ) -> None:
        """Decode UTF-8 and normalize CRLF and lone CR line endings."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(
            0,
            "你好\r\nPowerShell\rAgentScope".encode("utf-8"),
            b"",
        )
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Write-Output '你好'",
            )
        ]

        self.assertEqual(
            chunks[0].content[0].text,
            "你好\nPowerShell\nAgentScope",
        )

    async def test_success_output_is_truncated(self) -> None:
        """Cap large PowerShell output to the builtin tool limit."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(
            0,
            b"x" * 30001,
            b"",
        )
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Write-Output ('x' * 30001)",
            )
        ]

        notice, output = chunks[0].content[0].text.split("\n", 1)
        self.assertIn("the first 30000 of 30001 characters", notice)
        self.assertEqual(output, "x" * 30000)

    async def test_success_includes_stderr(self) -> None:
        """Keep native stderr and omit PowerShell progress records."""
        backend = AsyncMock()
        tool = PowerShell(backend=backend)
        progress = (
            b'#< CLIXML\r\n<Objs Version="1.1.0.1" '
            b'xmlns="http://schemas.microsoft.com/powershell/2004/04">'
            b'<Obj S="progress" RefId="0"><MS><PR N="Record">'
            b"<AV>Preparing modules for first use.</AV></PR></MS></Obj></Objs>"
        )
        for stderr, expected in (
            (b"warning", "output\nwarning"),
            (progress, "output"),
            (b"warning\r\n" + progress, "output\nwarning\n"),
        ):
            with self.subTest(stderr=stderr):
                backend.exec_shell.return_value = ExecResult(
                    0,
                    b"output",
                    stderr,
                )
                result = await tool(command="native-command")
                self.assertEqual(
                    [(c.state, c.content[0].text) async for c in result],
                    [("running", expected)],
                )

    async def test_error_output_is_truncated(self) -> None:
        """Apply the output limit to failed commands as well."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(
            1,
            b"",
            b"x" * 30001,
        )
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Write-Error 'x'",
            )
        ]

        text = chunks[0].content[0].text
        self.assertEqual(chunks[0].state, "error")
        notice, output = text.split("\n", 1)
        message = "Command failed: Write-Error 'x'\n\nStderr:\n" + "x" * 30001
        self.assertEqual(
            notice,
            "[Failure message truncated: showing the first 30000 of "
            f"{len(message)} characters. To see the rest of the command "
            "output, write it to a file and read the part you need.]",
        )
        self.assertEqual(output, message[:30000])

    async def test_silent_failure_truncates_only_the_message(self) -> None:
        """A silent failure has no command output to redirect."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(1, b"", b"")
        tool = PowerShell(backend=backend, max_output_chars=10)

        chunks = [chunk async for chunk in await tool(command="exit 1")]

        self.assertEqual(
            (chunks[0].content[0].text, chunks[0].state),
            (
                "[Failure message truncated: showing the first 10 of 23 "
                "characters.]\nCommand fa",
                "error",
            ),
        )

    async def test_backend_exception_returns_error_chunk(self) -> None:
        """Convert unexpected backend failures into tool errors."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = RuntimeError("backend unavailable")
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Get-Location",
            )
        ]

        self.assertEqual(chunks[0].state, "error")
        self.assertEqual(
            chunks[0].content[0].text,
            "Command failed: Get-Location\nError: backend unavailable",
        )

    async def test_timeout_is_capped_at_ten_minutes(self) -> None:
        """Clamp direct calls that exceed the input-schema maximum."""
        backend = AsyncMock()
        backend.exec_shell.return_value = ExecResult(0, b"", b"")
        tool = PowerShell(backend=backend)

        chunks = [
            chunk
            async for chunk in await tool(
                command="Get-Location",
                timeout=900000,
            )
        ]

        self.assertEqual(len(chunks), 1)
        self.assertEqual(
            backend.exec_shell.await_args.kwargs["timeout"],
            600.0,
        )

    async def test_invalid_timeout_rejected(self) -> None:
        """Reject nonpositive timeouts without calling the backend."""
        for timeout in (0, -5):
            with self.subTest(timeout=timeout):
                backend = AsyncMock()
                tool = PowerShell(backend=backend)
                chunks = [
                    chunk.model_dump(
                        exclude={
                            "id": True,
                            "content": {"__all__": {"id", "created_at"}},
                        },
                    )
                    async for chunk in tool.call(
                        command="Get-Location",
                        timeout=timeout,
                    )
                ]

                self.assertEqual(
                    chunks,
                    [
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Error: timeout must be at least "
                                        f"1ms, got: {timeout}."
                                    ),
                                    "finished_at": None,
                                },
                            ],
                            "state": "error",
                            "is_last": True,
                            "metadata": {},
                        },
                    ],
                )
                backend.exec_shell.assert_not_awaited()

    async def test_timeout_schema_minimum_is_one(self) -> None:
        """JSON schema minimum for timeout is 1ms (#3307)."""
        tool = PowerShell(backend=AsyncMock())
        timeout_schema = tool.input_schema["properties"]["timeout"]
        self.assertEqual(timeout_schema["minimum"], 1)


@unittest.skipUnless(
    sys.platform == "win32",
    "Windows PowerShell is only guaranteed on Windows",
)
class PowerShellWindowsIntegrationTest(IsolatedAsyncioTestCase):
    """Smoke-test the real Windows PowerShell executable."""

    async def test_real_powershell_returns_unicode_output(self) -> None:
        """Execute a Unicode command through LocalBackend end to end."""
        tool = PowerShell()

        chunks = [
            chunk
            async for chunk in await tool(
                command="Write-Output '你好 AgentScope'",
            )
        ]

        self.assertEqual(chunks[0].state, "running")
        self.assertEqual(
            chunks[0].content[0].text.strip(),
            "你好 AgentScope",
        )

    async def test_real_powershell_handles_script_preamble(self) -> None:
        """Preserve param blocks, comments, and quoted arguments."""
        tool = PowerShell()

        chunks = [
            chunk
            async for chunk in await tool(
                command=(
                    "param()\n"
                    "# A leading script comment must not swallow the command\n"
                    'Write-Output "a b"'
                ),
            )
        ]

        self.assertEqual(chunks[0].state, "running")
        self.assertEqual(chunks[0].content[0].text.strip(), "a b")

    async def test_real_powershell_preserves_user_line_numbers(self) -> None:
        """Report line numbers relative to the user's command text."""
        tool = PowerShell()

        chunks = [
            chunk
            async for chunk in await tool(
                command=(
                    "try {\n"
                    "    throw 'boom'\n"
                    "} catch {\n"
                    "    Write-Output $_.InvocationInfo.ScriptLineNumber\n"
                    "}"
                ),
            )
        ]

        self.assertEqual(chunks[0].state, "running")
        self.assertEqual(chunks[0].content[0].text.strip(), "2")


@unittest.skipUnless(
    sys.platform == "win32" or shutil.which("pwsh"),
    "PowerShell is required",
)
class PowerShellExitStatusTest(IsolatedAsyncioTestCase):
    """Exercise installed shells."""

    shells = [
        shell for shell in ("pwsh", "powershell.exe") if shutil.which(shell)
    ]

    async def test_failed_last_statement_is_an_error(self) -> None:
        """Match native ``-Command`` semantics."""
        native_failure = f'& "{sys.executable}" -c "import sys; sys.exit(3)"'
        cases = [
            (native_failure, "error"),
            ("Get-Item ./agentscope-missing-path", "error"),
            (f"param()\n{native_failure}", "error"),
            (f"return {native_failure}", "error"),
            ("return Get-Item ./agentscope-missing-path", "error"),
            (f"end {{ {native_failure} }}", "error"),
            (f"{native_failure}\nexit 0", "running"),
            ("exit 3", "error"),
            ("return 'done'", "running"),
            (f"{native_failure}\nWrite-Output done", "running"),
            ("end { Write-Output done }", "running"),
        ]
        for shell in self.shells:
            tool = PowerShell()
            tool._executable = shell
            for command, state in cases:
                with self.subTest(shell=shell, command=command):
                    result = await tool(command=command)
                    self.assertEqual(
                        [chunk.state async for chunk in result],
                        [state],
                    )

            command = "Write-Output before\n$a ="
            result = await tool(command=command)
            (chunk,) = [item async for item in result]
            self.assertEqual(chunk.state, "error")
            stderr = chunk.content[0].text.split("\nStderr:\n", 1)[1]
            self.assertIn("$a =", stderr)
            self.assertRegex(stderr, r"\b2[^\d\r\n]+5\b")
            self.assertNotIn("& $AgentScopeBlock", stderr)
            self.assertNotIn("$pipeline", stderr)

    async def test_long_quoted_script(self) -> None:
        """Preserve literal text in a 4,400-character script."""
        value = "O'Brien ‘left’ ‚low‛ `$ __COMMAND__"
        tail = "\r\nWrite-Output @'\r\n" + value + "\r\n'@"
        command = "#".ljust(4400 - len(tail), "'") + tail
        for shell in self.shells:
            tool = PowerShell()
            tool._executable = shell
            result = await tool(command=command)
            self.assertEqual(
                [(c.state, c.content[0].text) async for c in result],
                [("running", value + "\n")],
            )

    async def test_terminating_error_points_to_user_script(self) -> None:
        """Keep the failing statement's location in stderr."""
        command = "$ErrorActionPreference = 'Stop'\n[int]::Parse('bad')"
        for shell in self.shells:
            with self.subTest(shell=shell):
                tool = PowerShell()
                tool._executable = shell
                result = await tool(command=command)
                (chunk,) = [item async for item in result]
                self.assertEqual(chunk.state, "error")
                stderr = chunk.content[0].text.split("\nStderr:\n", 1)[1]
                self.assertRegex(
                    stderr,
                    r"\b2\b[^\n]*(?:\n\+ *)?\[int\]::Parse\('bad'\)",
                )

    async def test_profile_matches_native_shell(self) -> None:
        """Expose the same profile paths as a native -NoProfile session."""
        command = (
            "@([string]$PROFILE, $PROFILE.AllUsersAllHosts, "
            "$PROFILE.AllUsersCurrentHost, $PROFILE.CurrentUserAllHosts, "
            "$PROFILE.CurrentUserCurrentHost, (Test-Path $PROFILE)) "
            "| ConvertTo-Json -Compress"
        )
        for shell in self.shells:
            with self.subTest(shell=shell):
                backend = LocalBackend()
                native = await backend.exec_shell(
                    [
                        shell,
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "[Console]::OutputEncoding = "
                        "[Text.UTF8Encoding]::new($false)\n" + command,
                    ],
                )
                self.assertEqual(native.exit_code, 0)
                tool = PowerShell(backend=backend)
                tool._executable = shell
                result = await tool(command=command)
                (chunk,) = [item async for item in result]
                self.assertEqual(
                    (chunk.state, chunk.content[0].text.strip()),
                    ("running", native.stdout.decode("utf-8").strip()),
                )


class PowerShellExecutableResolutionTest(IsolatedAsyncioTestCase):
    """Pick a shell that the probe proved it can actually start."""

    async def test_probe_that_cannot_run_falls_back_to_the_next_shell(
        self,
    ) -> None:
        """A probe killed before answering is not a usable shell."""
        backend = AsyncMock()
        backend.exec_shell.side_effect = [
            ExecResult(-1, b"", b"timed out"),
            ExecResult(0, b"", b""),
        ]
        tool = PowerShell(backend=backend)

        self.assertEqual(
            await tool._resolve_executable(),
            "powershell.exe",
        )
        self.assertEqual(
            await tool._resolve_executable(),
            "powershell.exe",
        )
        self.assertEqual(backend.exec_shell.await_count, 2)


if __name__ == "__main__":
    unittest.main()
