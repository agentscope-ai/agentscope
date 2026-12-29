# -*- coding: utf-8 -*-
"""The PowerShell tool in agentscope."""

import base64
import os
import re
import xml.etree.ElementTree as ET
from typing import AsyncGenerator, Any, List

from ._backend import (
    BackendBase,
    DEFAULT_MAX_OUTPUT_CHARS,
    LocalBackend,
    _format_command_failure,
    _normalize_newlines,
    _truncate_output,
)
from .._base import ToolBase, ToolMiddlewareBase
from .._response import ToolChunk
from ...message import TextBlock, ToolResultState
from ...permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionRule,
)


_SHELL_CANDIDATES = ("pwsh", "powershell.exe")

# PowerShell also accepts curly single quotes as string delimiters.
_SINGLE_QUOTES = str.maketrans(
    {quote: quote * 2 for quote in "'\u2018\u2019\u201a\u201b"},
)
_POWERSHELL_WRAPPER = """\
$ProgressPreference = 'SilentlyContinue'
$command = '__COMMAND__'
$runspace = [RunspaceFactory]::CreateRunspace($Host)
$runspace.ApartmentState = $Host.Runspace.ApartmentState
$runspace.Open()
$session = $runspace.SessionStateProxy
$session.PSVariable.Set((Get-Variable PROFILE))
$utf8 = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$session.SetVariable('OutputEncoding', $utf8)
$session.SetVariable('ProgressPreference', $ProgressPreference)
# History preserves $? after Invoke().
$pipeline = $runspace.CreatePipeline($command, $true)
$pipeline.Commands[0].MergeMyResults('Error', 'Output')
$pipeline.Commands.Add('Out-Default')
try {
    $null = $pipeline.Invoke()
} catch [System.Management.Automation.ParseException] {
    $diagnostic = $_.Exception.Message
    # The pipeline can drop source extents for incomplete input.
    try { [void][ScriptBlock]::Create($command) }
    catch { $diagnostic = $_.Exception.InnerException.Message }
    [Console]::Error.WriteLine($diagnostic)
    exit 1
} catch {
    $record = $pipeline.PipelineStateInfo.Reason.ErrorRecord
    if ($record) {
        $Host.UI.WriteErrorLine(($record | Out-String).TrimEnd())
        exit 1
    }
    throw $_.Exception.InnerException
}
if (-not $session.GetVariable('?')) {
    Write-Error 'Command failed' -ErrorAction Ignore
}
"""

# PowerShell serializes its own error stream as CLIXML when the host runs a
# command through ``-EncodedCommand``; native commands keep plain stderr.
_CLIXML_HEADER = re.compile(r"^#< CLIXML\r?\n", re.MULTILINE)
_CLIXML_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CLIXML_STREAMS = ("error", "warning", "verbose", "debug", "information")


def _decode_clixml(data: bytes) -> str:
    """Turn PowerShell's CLIXML error stream back into readable text.

    ``-EncodedCommand`` makes Windows PowerShell 5.1 serialize its error,
    warning, and progress records as ``#< CLIXML`` XML instead of plain
    lines. Passing that XML to the model hides the actual message, so the
    stream records are extracted, their ``_xHHHH_`` escapes decoded, and
    ANSI color codes removed. Anything that is not a CLIXML stream — a
    native command's stderr, truncated output, or unexpected XML — is
    returned as decoded text unchanged.

    Args:
        data (`bytes`):
            The captured stderr bytes.

    Returns:
        `str`: Readable stderr text.
    """
    text = data.decode("utf-8", errors="replace")
    header = _CLIXML_HEADER.search(text)
    if header is None:
        return text

    start = text.find("<Objs", header.end())
    if start < 0:
        return text
    try:
        root = ET.fromstring(text[start:])
    except ET.ParseError:
        return text

    if root.tag.rsplit("}", 1)[-1] != "Objs" or (root.text or "").strip():
        return text
    parts = []
    for node in root:
        # Raw stderr between records may contain literal XML entity text.
        if (node.tail or "").strip():
            return text
        stream = node.get("S", "").lower()
        if stream == "progress":
            continue
        if stream not in _CLIXML_STREAMS:
            return text
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "Obj" and stream == "information":
            value = node.findtext("{*}ToString")
        elif tag == "S":
            value = node.text or ""
        else:
            return text
        if value is None:
            return text
        value = _CLIXML_ESCAPE.sub(
            lambda match: chr(int(match.group(1), 16)),
            value,
        )
        # Escapes encode UTF-16 code units, including surrogate pairs.
        value = value.encode("utf-16-le", errors="surrogatepass").decode(
            "utf-16-le",
            errors="replace",
        )
        parts.append(_ANSI_ESCAPE.sub("", value))
        if stream != "error" and not value.endswith(("\n", "\r")):
            parts.append("\n")
    if len(root) == 0:
        return text
    return text[: header.start()] + text[header.end() : start] + "".join(parts)


class PowerShell(ToolBase):
    """Execute PowerShell commands through a workspace backend."""

    name: str = "PowerShell"
    """The tool name presented to the agent."""

    description: str = """Executes a PowerShell command and returns its output.

Each command starts in the configured working directory, but PowerShell
session state does not persist between commands. Commands run without
loading the user's PowerShell profile.

IMPORTANT: Avoid using this tool for filesystem operations when a dedicated
tool can accomplish the task. Prefer the dedicated tools because their calls
are easier for the user to review and authorize:

 - File search: Use Glob (NOT Get-ChildItem)
 - Content search: Use Grep (NOT Select-String)
 - Read files: Use Read (NOT Get-Content)
 - Edit files: Use Edit
 - Write files: Use Write (NOT Set-Content or Out-File)
 - Communication: Output text directly (NOT Write-Output)

# Instructions
 - Verify the parent directory before creating new directories or files.
 - Quote paths containing spaces, for example: Get-Item "path with spaces".
 - Prefer absolute paths and avoid Set-Location so the working directory is
   clear in every command.
 - You may specify an optional timeout in milliseconds (up to 600000ms /
   10 minutes). The default timeout is 120000ms (2 minutes).
 - Write a concise description of what the command does. Include more context
   for pipelines, uncommon parameters, or commands with side effects.
 - Run independent commands in parallel tool calls. Keep dependent commands
   together and use PowerShell-native error handling when later work depends
   on earlier work succeeding.
 - Prefer new git commits over amending existing commits. Avoid destructive
   git operations and never bypass hooks unless the user explicitly asks."""
    """The description presented to the agent."""

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The PowerShell command to execute.",
            },
            "description": {
                "type": "string",
                "description": (
                    "Clear, concise description of what this command does."
                ),
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Optional timeout in milliseconds "
                    "(default: 120000, max: 600000)"
                ),
                "default": 120000,
                "maximum": 600000,
                "minimum": 1,
            },
        },
        "required": ["command"],
    }

    is_mcp: bool = False
    is_read_only: bool = False
    is_concurrency_safe: bool = False
    is_external_tool: bool = False
    is_state_injected: bool = False

    def __init__(
        self,
        cwd: str | os.PathLike[str] | None = None,
        middlewares: List[ToolMiddlewareBase] | None = None,
        backend: BackendBase | None = None,
        max_output_chars: int | None = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        """Initialize the PowerShell tool.

        Args:
            cwd (`str | os.PathLike[str] | None`, optional):
                Working directory used when executing commands.
            middlewares (`List[ToolMiddlewareBase] | None`, optional):
                Tool middlewares wrapping command execution.
            backend (`BackendBase | None`, optional):
                Backend used for subprocess execution. Defaults to the
                host-local backend.
            max_output_chars (`int | None`, defaults to \
            `DEFAULT_MAX_OUTPUT_CHARS`):
                Characters of output returned to the agent. Longer output
                is cut, with a notice that gives the original length.
                ``None`` returns the whole output and leaves the limit to
                the agent's ``ContextConfig.tool_result_limit``, which
                offloads the rest to the workspace when an offloader is
                set.
        """
        super().__init__(middlewares=middlewares)
        self._cwd = os.fspath(cwd) if cwd is not None else None
        self._backend = backend or LocalBackend()
        self._executable: str | None = None
        if max_output_chars is not None and max_output_chars <= 0:
            raise ValueError(
                "max_output_chars must be a positive integer or None, "
                f"got {max_output_chars}.",
            )
        self.max_output_chars = max_output_chars

    async def _resolve_executable(self) -> str:
        """Prefer PowerShell 6+ and cache the first available executable."""
        if self._executable is None:
            for candidate in _SHELL_CANDIDATES:
                probe = await self._backend.exec_shell(
                    [
                        candidate,
                        "-NoLogo",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "exit 0",
                    ],
                    timeout=10.0,
                )
                # A timed-out probe should fall through to the next shell.
                if probe.exit_code == 0:
                    self._executable = candidate
                    break
            else:
                self._executable = "powershell.exe"
        return self._executable

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Ask the user to confirm every PowerShell command.

        PowerShell-specific command validation is intentionally outside this
        implementation. Since no command is classified as safe, every
        invocation prompts the user. This is a regular ASK that allow rules
        and BYPASS mode may still override.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Execute PowerShell command",
            decision_reason="PowerShell command validation is not enabled",
        )

    async def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Return no automatic allow-rule suggestions.

        A broad rule would weaken the conservative permission boundary before
        PowerShell-specific command validation is available.
        """
        return []

    async def call(  # type: ignore[override] # pylint: disable=unused-argument
        self,
        command: str,
        description: str = "",
        timeout: int = 120000,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Execute a PowerShell command through the configured backend.

        Args:
            command (`str`):
                PowerShell source text to execute.
            description (`str`, optional):
                Human-readable description of the command.
            timeout (`int`, optional):
                Timeout in milliseconds, capped at 600000.

        Yields:
            `ToolChunk`:
                A final chunk containing the command output.
        """
        if timeout < 1:
            yield ToolChunk(
                content=[
                    TextBlock(
                        text=(
                            f"Error: timeout must be at least 1ms, "
                            f"got: {timeout}."
                        ),
                    ),
                ],
                state=ToolResultState.ERROR,
                is_last=True,
            )
            return

        timeout_ms = min(timeout, 600000)
        powershell_script = _POWERSHELL_WRAPPER.replace(
            "__COMMAND__",
            command.translate(_SINGLE_QUOTES),
        )
        encoded_command = base64.b64encode(
            powershell_script.encode("utf-16-le"),
        ).decode("ascii")
        try:
            executable = await self._resolve_executable()
            result = await self._backend.exec_shell(
                [
                    executable,
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    encoded_command,
                ],
                cwd=self._cwd,
                timeout=timeout_ms / 1000.0,
            )
        except Exception as exc:
            yield ToolChunk(
                content=[
                    TextBlock(
                        text=f"Command failed: {command}\nError: {exc}",
                    ),
                ],
                state=ToolResultState.ERROR,
                is_last=True,
            )
            return

        stdout = _normalize_newlines(
            result.stdout.decode("utf-8", errors="replace"),
        )
        stderr = _normalize_newlines(
            _decode_clixml(result.stderr),
        )
        if result.exit_code == -1 and result.stderr == b"timed out":
            yield ToolChunk(
                content=[
                    TextBlock(
                        text=_format_command_failure(
                            command,
                            stdout,
                            _normalize_newlines(
                                _decode_clixml(result.timeout_stderr),
                            ),
                            self.max_output_chars,
                            reason=f"Command timed out after {timeout_ms}ms",
                        ).removesuffix("\n"),
                    ),
                ],
                state=ToolResultState.ERROR,
                is_last=True,
            )
            return

        if not result.ok():
            error_result = _format_command_failure(
                command,
                stdout,
                stderr,
                self.max_output_chars,
            )
            yield ToolChunk(
                content=[TextBlock(text=error_result)],
                state=ToolResultState.ERROR,
                is_last=True,
            )
            return

        output = stdout
        if stderr:
            if output:
                output += "\n"
            output += stderr
        output = _truncate_output(output, self.max_output_chars)
        yield ToolChunk(
            content=[TextBlock(text=output)],
            state=ToolResultState.RUNNING,
            is_last=True,
        )
