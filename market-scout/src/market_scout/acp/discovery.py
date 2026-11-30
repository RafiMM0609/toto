"""Locate locally installed Scout executables without modifying the host."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path


def executable_directories(*, windows: bool = os.name == "nt") -> list[Path]:
    home = Path.home()
    directories = [Path(item) for item in os.environ.get("PATH", "").split(os.pathsep) if item]
    directories.extend([
        home / ".local" / "bin",
        home / ".antigravity" / "bin",
        home / ".opencode" / "bin",
        home / ".codex" / "packages" / "standalone" / "current" / "bin",
        home / ".volta" / "bin",
        home / ".npm-global" / "bin",
        home / "bin",
    ])

    if npm_prefix := os.environ.get("NPM_CONFIG_PREFIX"):
        root = Path(npm_prefix)
        directories.append(root if windows else root / "bin")

    if windows:
        for variable in ("APPDATA", "NVM_SYMLINK", "VOLTA_HOME"):
            if value := os.environ.get(variable):
                root = Path(value)
                suffix = {"APPDATA": "npm", "VOLTA_HOME": "bin"}.get(variable)
                directories.append(root / suffix if suffix else root)
        if value := os.environ.get("LOCALAPPDATA"):
            root = Path(value)
            directories.extend([root / "Microsoft" / "WinGet" / "Links", root / "Microsoft" / "WindowsApps"])
            directories.extend(_windows_program_dirs(root / "Programs"))
            directories.extend(_windows_program_dirs(root))
        if value := os.environ.get("ProgramData"):
            root = Path(value)
            directories.extend([root / "chocolatey" / "bin", root / "scoop" / "shims"])
        for variable in ("ProgramFiles", "ProgramFiles(x86)"):
            if value := os.environ.get(variable):
                directories.extend(_windows_program_dirs(Path(value)))
        directories.append(home / "scoop" / "shims")
    else:
        nvm = Path(os.environ.get("NVM_DIR") or home / ".nvm")
        fnm = Path(os.environ.get("FNM_DIR") or home / ".local" / "share" / "fnm")
        for directory, bin_path in (
            (nvm / "versions" / "node", "bin"),
            (fnm / "node-versions", "installation/bin"),
        ):
            versions = sorted(directory.glob("v*"), key=_version_key, reverse=True)
            directories.extend(version / bin_path for version in versions)
        directories.extend(map(Path, ("/usr/local/bin", "/usr/bin", "/bin", "/snap/bin")))

    return list(dict.fromkeys(directory.absolute() for directory in directories))


def _windows_program_dirs(root: Path) -> list[Path]:
    folders = ("Antigravity", "Antigravity CLI", "Google/Antigravity", "Codex", "OpenCode", "nodejs")
    return [directory for folder in folders for directory in (root / folder, root / folder / "bin")]


def _version_key(path: Path) -> tuple[int, ...]:
    return tuple(int(segment) for segment in re.findall(r"\d+", path.name))


def resolve_executable(command: str, directories: list[Path], *, windows: bool = os.name == "nt") -> str | None:
    """Resolve explicit paths, PATH entries and installed Windows shims."""
    path = Path(command).expanduser()
    if "/" in command or "\\" in command or path.is_absolute():
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.absolute())
        if not windows:
            return None
        directories = [path.parent.absolute()]
        command = path.name
    if not windows:
        return shutil.which(command, path=os.pathsep.join(map(str, directories)))

    extensions = (os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD").split(";")
    names = [command] if Path(command).suffix.lower() in {ext.lower() for ext in extensions} else [
        command + ext for ext in extensions if ext
    ]
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return str(candidate)
    return None
