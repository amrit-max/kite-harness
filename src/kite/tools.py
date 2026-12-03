import os
import re
import signal
import stat
import subprocess
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile

from .agent import Arguments, Tool, ToolResult
from .credentials import is_credential


DEFAULT_IGNORES = {".git", "node_modules", "dist", "build", ".next", "coverage"}
MAX_GREP_BYTES = 5 * 1024 * 1024


def walk(
    root: Path, *, max_depth: float = float("inf"), include_hidden: bool = False
) -> Iterator[tuple[Path, str, bool]]:
    def recurse(directory: Path, depth: int) -> Iterator[tuple[Path, str, bool]]:
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda entry: (entry.name.casefold(), entry.name.swapcase()))
        except OSError:
            return
        for entry in entries:
            if entry.name in DEFAULT_IGNORES or (entry.name.startswith(".") and not include_hidden):
                continue
            path = Path(entry.path)
            is_directory = entry.is_dir(follow_symlinks=False)
            yield path, path.relative_to(root).as_posix(), is_directory
            if is_directory and depth < max_depth:
                yield from recurse(path, depth + 1)

    yield from recurse(root, 1)


def glob_regex(pattern: str) -> re.Pattern:
    parts = re.findall(r"\*\*/?|\*|\?|.", pattern.replace(os.sep, "/"), re.DOTALL)
    wildcards = {"**": "(?:.*/)?", "**/": "(?:.*/)?", "*": "[^/]*", "?": "[^/]"}
    return re.compile("^" + "".join(wildcards.get(part, re.escape(part)) for part in parts) + "$")


def find_bash() -> str:
    if os.name == "nt":
        for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            folder = os.environ.get(variable)
            candidate = Path(folder, "Git", "bin", "bash.exe") if folder else None
            if candidate and candidate.is_file():
                return str(candidate)
        for folder in os.get_exec_path():
            if folder and Path(folder).name.lower() != "system32":
                candidate = Path(folder, "bash.exe")
                if candidate.is_file():
                    return str(candidate)
    return "bash"


def truncate_tail(text: str, max_lines: int = 2000, max_bytes: int = 50 * 1024) -> str:
    lines = text.split("\n")
    kept = []
    size = 0
    for line in reversed(lines[-max_lines:]):
        encoded = line.encode("utf-8")
        if not kept and len(encoded) > max_bytes:
            kept.append(encoded[-max_bytes:].decode("utf-8", errors="ignore"))
            break
        line_size = len(encoded) + bool(kept)
        if size + line_size > max_bytes:
            break
        kept.append(line)
        size += line_size
    output = "\n".join(reversed(kept))
    if output == text:
        return text
    return f"[truncated: showing the last {len(kept)} of {len(lines)} lines]\n{output}"


def stop_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_bash(root: Path, command: str, timeout: float) -> ToolResult:
    options = (
        {"creationflags": subprocess.CREATE_NO_WINDOW}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    # A Git Bash descendant can retain an output handle after taskkill returns.
    # Capture to a file so waiting for pipe EOF cannot extend the timeout.
    with TemporaryFile() as capture:
        try:
            process = subprocess.Popen(
                [find_bash(), "-c", command],
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=capture,
                stderr=subprocess.STDOUT,
                env={name: value for name, value in os.environ.items() if not is_credential(name)},
                **options,
            )
        except OSError as error:
            return ToolResult(f"failed to start bash: {error}", is_error=True)

        timed_out = False
        try:
            process.wait(timeout=max(0.001, timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_process_tree(process)
            process.wait()
        except BaseException:
            stop_process_tree(process)
            process.wait()
            raise
        capture.seek(0)
        output = capture.read()

    text = output.decode("utf-8", errors="replace")
    if timed_out:
        text += f"\n[timed out after {timeout:g}s]"
    code = process.returncode
    exit_status = "null" if code < 0 or (timed_out and os.name == "nt") else str(code)
    return ToolResult(
        truncate_tail(f"{text}\n[exit code: {exit_status}]"),
        is_error=timed_out or code != 0,
    )


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = size / 1024
    for unit in ("KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def iso_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def number(value: object, default: float) -> float:
    return value if type(value) in (int, float) else default


def parameters(
    properties: dict[str, tuple[str, str]], required: tuple[str, ...] = ()
) -> dict[str, object]:
    schema = {
        name: {"type": kind, "description": description}
        for name, (kind, description) in properties.items()
    }
    result: dict[str, object] = {"type": "object", "properties": schema}
    if required:
        result["required"] = list(required)
    return result


def build_tools(
    cwd: Path | None = None, *, legacy_bash_errors: bool = False
) -> tuple[Tool, ...]:
    root = Path(os.path.abspath(cwd)) if cwd is not None else Path.cwd()

    def target(path: object) -> Path:
        return Path(os.path.abspath(root / str(path if path is not None else ".")))

    def bash(args: Arguments) -> ToolResult:
        result = run_bash(root, str(args["command"]), number(args.get("timeout"), 30))
        return ToolResult(result.content) if legacy_bash_errors else result

    def read(args: Arguments) -> str:
        return target(args["path"]).read_bytes().decode("utf-8", errors="replace")

    def ls(args: Arguments) -> str:
        results = []
        for _, relative, is_directory in walk(
            target(args.get("path")),
            max_depth=number(args.get("maxDepth"), float("inf")),
            include_hidden=bool(args.get("includeHidden")),
        ):
            if args.get("dirsOnly") and not is_directory:
                continue
            results.append(f"{relative}/" if is_directory else relative)
            if len(results) >= 5000:
                results.append("[truncated at 5000 entries]")
                break
        return "\n".join(results) or "(empty)"

    def grep(args: Arguments) -> str:
        try:
            regex = re.compile(str(args["pattern"]), re.IGNORECASE if args.get("ignoreCase") else 0)
        except re.error as error:
            return f"invalid regex: {error}"

        glob = glob_regex(str(args["glob"])) if args.get("glob") else None
        limit = number(args.get("maxMatches"), 500)
        results = []
        for path, relative, is_directory in walk(target(args.get("path"))):
            if is_directory or (glob and not glob.search(relative)):
                continue
            try:
                with path.open("rb") as file:
                    data = file.read(MAX_GREP_BYTES + 1)
            except OSError:
                continue
            if len(data) > MAX_GREP_BYTES or b"\0" in data:
                continue
            for index, line in enumerate(data.decode("utf-8", errors="replace").split("\n"), 1):
                if regex.search(line):
                    results.append(f"{relative}:{index}:{line}")
                    if len(results) >= limit:
                        results.append(f"[truncated at {limit:g} matches]")
                        return "\n".join(results)
        return "\n".join(results) or "(no matches)"

    def file_stat(args: Arguments) -> str:
        path = target(args.get("path"))
        info = path.stat()
        if stat.S_ISDIR(info.st_mode):
            kind = "directory"
        elif stat.S_ISREG(info.st_mode):
            kind = "file"
        else:
            kind = "other"
        birth = getattr(info, "st_birthtime", None)
        created = iso_time(birth) if birth is not None else "unavailable"
        return "\n".join([
            f"path: {path}",
            f"type: {kind}",
            f"size: {info.st_size} bytes ({format_bytes(info.st_size)})",
            f"created: {created}",
            f"modified: {iso_time(info.st_mtime)}",
            f"accessed: {iso_time(info.st_atime)}",
            f"mode: {info.st_mode & 0o777:o}",
        ])

    def find(args: Arguments) -> str:
        name, glob, regex = (args.get(key) for key in ("name", "glob", "regex"))
        if not (name or glob or regex):
            return "error: provide at least one of 'name', 'glob', or 'regex'"
        name = str(name).lower() if name else ""
        glob = glob_regex(str(glob)) if glob else None
        try:
            regex = re.compile(str(regex)) if regex else None
        except re.error as error:
            return f"invalid regex: {error}"

        results = []
        type_filter = args.get("type")
        for path, relative, is_directory in walk(
            target(args.get("path")), include_hidden=bool(args.get("includeHidden"))
        ):
            if type_filter == ("file" if is_directory else "dir"):
                continue
            if name and name not in path.name.lower():
                continue
            if (glob and not glob.search(relative)) or (regex and not regex.search(relative)):
                continue
            results.append(f"{relative}/" if is_directory else relative)
            if len(results) >= 2000:
                results.append("[truncated at 2000 results]")
                break
        return "\n".join(results) or "(no matches)"

    return (
        Tool("bash", "Run a bash command in the current folder. Returns stdout, stderr and the exit code.",
             parameters({
                 "command": ("string", "The bash command to run"),
                 "timeout": ("number", "Timeout in seconds (default 30)"),
             }, ("command",)), bash),
        Tool("read", "Read a text file and returns its contents",
             parameters({
                 "path": ("string", "Path to the file, relative to the current folder"),
             }, ("path",)), read),
        Tool("ls", "List files and directories recursively under a path. Skips common noise dirs "
             "(.git, node_modules, dist, build) and hidden files by default.",
             parameters({
                 "path": ("string", "Directory to list, relative to the current folder (default '.')"),
                 "maxDepth": ("number", "How many levels deep to recurse (default: unlimited)"),
                 "includeHidden": ("boolean", "Include dotfiles/dot-directories (default false)"),
                 "dirsOnly": ("boolean", "Only list directories (default false)"),
             }), ls),
        Tool("grep", "Search for a regex pattern inside files under a directory (recursively). "
             "Returns matching file:line:text, like grep -rn.",
             parameters({
                 "pattern": ("string", "Regex pattern to search for"),
                 "path": ("string", "Directory or file to search in, relative to the current folder (default '.')"),
                 "glob": ("string", "Only search files whose relative path matches this glob, e.g. '**/*.ts'"),
                 "ignoreCase": ("boolean", "Case-insensitive search (default false)"),
                 "maxMatches": ("number", "Max number of matches to return (default 500)"),
             }, ("pattern",)), grep),
        Tool("stat", "Get metadata for a file or directory: size, type, created/modified times, permissions.",
             parameters({
                 "path": ("string", "Path to the file or directory (default: current folder)"),
             }), file_stat),
        Tool("find", "Find files/directories by name, matching a substring, glob pattern "
             "(e.g. '**/*.test.ts') or regex, recursively under a path.",
             parameters({
                 "name": ("string", "Substring to match against file/directory names"),
                 "glob": ("string", "Glob pattern to match against the relative path, e.g. '**/*.ts'"),
                 "regex": ("string", "Regex to match against the relative path"),
                 "path": ("string", "Directory to search under, relative to the current folder (default '.')"),
                 "type": ("string", "Filter by 'file' or 'dir' (default: both)"),
                 "includeHidden": ("boolean", "Include dotfiles/dot-directories (default false)"),
             }), find),
    )
