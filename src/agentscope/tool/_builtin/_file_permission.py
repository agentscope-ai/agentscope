# -*- coding: utf-8 -*-
"""Path patterns shared by Read, Write and Edit."""
import fnmatch
import glob
import ntpath

from ._backend import BackendBase


def matches_file_rule(
    backend: BackendBase,
    file_path: str,
    pattern: str,
) -> bool:
    """Compare a normalized path without applying the host's path rules."""
    # Only the path is literal. Keep glob components in the rule intact.
    if backend.os_name == "nt":
        pattern = ntpath.normcase(pattern)
    return fnmatch.fnmatchcase(backend.path_key(file_path), pattern)


def suggest_file_pattern(backend: BackendBase, file_path: str) -> str:
    """Suggest the normalized parent, or the file itself at a root."""
    path = backend.normpath(file_path)
    if backend.os_name == "nt":
        path = path.replace("\\", "/")
    parent = backend.dirname(path)
    if not parent or backend.dirname(parent) == parent:
        return glob.escape(path)
    return f"{glob.escape(parent)}/**"
