#!/usr/bin/env python3
"""Shared repository and Kotlin file selection helpers for Kotlin static checkers."""

from __future__ import annotations

import subprocess
from pathlib import Path


def repository_root(start: Path) -> Path:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return start
    return Path(output.strip())


def tracked_files(root: Path) -> list[Path]:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z", "*.kt"],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [root / item for item in output.decode().split("\0") if item]


def changed_files(root: Path) -> list[Path]:
    paths: set[Path] = set()
    commands = [
        ["git", "-C", str(root), "diff", "--name-only", "-z", "HEAD", "--", "*.kt"],
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z", "--", "*.kt"],
    ]
    for command in commands:
        try:
            output = subprocess.check_output(command, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            continue
        for item in output.decode().split("\0"):
            if item:
                paths.add(root / item)
    return sorted(paths)


def select_files(root: Path, arguments: list[str], changed: bool) -> list[Path]:
    if arguments:
        return [
            Path(argument) if Path(argument).is_absolute() else root / argument
            for argument in arguments
        ]
    files = changed_files(root) if changed else tracked_files(root)
    return [
        path
        for path in files
        if path.suffix == ".kt"
        and "/build/" not in path.as_posix()
        and "/.gradle/" not in path.as_posix()
    ]
