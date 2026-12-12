"""PreToolUse lifecycle hook for enforcing repository safety boundaries."""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FILE_WRITE_TOOLS = frozenset(
    {
        "write_file",
        "edit_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
DELETE_COMMANDS = frozenset({"rm", "rmdir", "unlink", "shred"})
WRITE_COMMANDS = frozenset(
    {"mv", "cp", "mkdir", "touch", "truncate", "dd", "chmod", "chown", "ln", "tee"}
)
READ_COMMANDS = frozenset(
    {
        "ls",
        "cat",
        "head",
        "tail",
        "less",
        "more",
        "stat",
        "file",
        "wc",
        "grep",
        "rg",
        "du",
        "df",
        "find",
        "which",
        "readlink",
        "realpath",
    }
)
SHELL_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", "\n"})
REDIRECT_TOKENS = frozenset({">", ">>", ">|", "&>", "&>>"})
REMOTE_PIPE_RE = re.compile(
    r"\b(?:curl|wget)\b[^|]*\|\s*(?:env\s+)?(?:sh|bash|zsh|dash|ksh|python\d*)\b"
)
TRAINING_SMOKE_FLAGS = ("--cfg", "--info", "--help", "-h", "--dry-run")
TRAINING_FAST_DEV_RE = re.compile(
    r"(?:^|\.)fast_dev_run=(?:true|1)\b", re.IGNORECASE
)
TARGET_CONDA_ENV = "ocqr"
GUARD_FILES = ("AGENTS.md", ".agents/hooks.json")


def _decision(decision: str, reason: str) -> dict[str, str]:
    """Build a PreToolUse hook response payload."""
    return {"decision": decision, "reason": reason}


def _resolve_repo_roots(payload: Mapping[str, Any], cwd: Path) -> list[Path]:
    """Return resolved workspace root paths from the hook payload."""
    raw_paths = payload.get("workspacePaths")
    if isinstance(raw_paths, list):
        roots = [
            Path(p).expanduser().resolve()
            for p in raw_paths
            if isinstance(p, str) and p
        ]
        if roots:
            return roots
    if cwd.exists():
        return [cwd]
    return [Path(__file__).resolve().parents[2]]


def _resolve_path(raw: str, cwd: Path) -> Path | None:
    """Resolve a path string relative to cwd, returning None for dynamic/glob strings."""
    cleaned = raw.strip()
    if not cleaned or any(ch in cleaned for ch in ("$", "`", "*", "?", "{", "}")):
        return None
    if cleaned == "~" or cleaned.startswith("~/"):
        return Path(cleaned).expanduser().resolve()
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = cwd / candidate
    return candidate.resolve()


def _is_within(path: Path, parent: Path) -> bool:
    """Return True if path equals or resides inside parent."""
    return path.is_relative_to(parent)


def _is_in_any(path: Path, parents: list[Path]) -> bool:
    """Return True if path resides inside any root in parents."""
    return any(_is_within(path, parent) for parent in parents)


def _is_guardrail_path(path: Path, repo_roots: list[Path]) -> bool:
    """Return True if path targets AGENTS.md, .agents/hooks.json, or .agents/hooks/."""
    for root in repo_roots:
        if path == (root / "AGENTS.md").resolve():
            return True
        if path == (root / ".agents" / "hooks.json").resolve():
            return True
        if _is_within(path, (root / ".agents" / "hooks").resolve()):
            return True
    return False


def _contains_protected_path(directory: Path, repo_roots: list[Path]) -> bool:
    """Return True if directory is an ancestor of protected guardrails or assets/."""
    for root in repo_roots:
        protected = (
            (root / "AGENTS.md").resolve(),
            (root / ".agents" / "hooks.json").resolve(),
            (root / ".agents" / "hooks").resolve(),
            (root / "assets").resolve(),
        )
        if any(item == directory or _is_within(item, directory) for item in protected):
            return True
    return False


def _is_assets_path(path: Path, repo_roots: list[Path]) -> bool:
    """Return True if path resides inside <repo>/assets."""
    return any(_is_within(path, (root / "assets").resolve()) for root in repo_roots)


def _extract_file_tool_path(args: Mapping[str, Any]) -> str | None:
    """Extract target file path from file modification tool arguments."""
    for key in ("Path", "TargetFile", "AbsolutePath", "path", "target_file"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _evaluate_file_tool(
    args: Mapping[str, Any],
    cwd: Path,
    repo_roots: list[Path],
    artifact_dir: Path | None,
) -> dict[str, str]:
    """Evaluate write/edit tool calls against repository safety rules."""
    raw_path = _extract_file_tool_path(args)
    if raw_path is None:
        return _decision("force_ask", "Could not determine target file path.")

    resolved = _resolve_path(raw_path, cwd)
    if resolved is None:
        return _decision("force_ask", f"Dynamic or ambiguous target path: {raw_path}")

    if _is_guardrail_path(resolved, repo_roots):
        return _decision(
            "force_ask",
            f"Modifying guardrail file requires explicit approval: {resolved}",
        )

    if _is_in_any(resolved, repo_roots):
        return _decision("allow", "File write/edit is within repository bounds.")

    if artifact_dir is not None and _is_within(resolved, artifact_dir):
        return _decision(
            "allow", "File write/edit is within conversation artifact directory."
        )

    return _decision(
        "force_ask", f"Writing outside repository requires user approval: {resolved}"
    )


def _split_shell_tokens(command_line: str) -> list[str]:
    """Tokenize a shell command line while preserving operators and redirections."""
    lexer = shlex.shlex(command_line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    return list(lexer)


def _split_segments(tokens: list[str]) -> list[list[str]]:
    """Split shell token list into command segments on control/pipe operators."""
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in SHELL_SEPARATORS:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _extract_redirections(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Separate command tokens from redirection target paths."""
    clean_tokens: list[str] = []
    redirect_targets: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in REDIRECT_TOKENS or (
            len(tok) >= 2 and tok[0].isdigit() and tok[1:] in REDIRECT_TOKENS
        ):
            if idx + 1 < len(tokens):
                redirect_targets.append(tokens[idx + 1])
                idx += 2
                continue
            redirect_targets.append("")
            idx += 1
            continue
        clean_tokens.append(tok)
        idx += 1
    return clean_tokens, redirect_targets


def _strip_env_prefix(tokens: list[str]) -> list[str]:
    """Strip leading environment variable assignments and 'env' wrapper."""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "env":
            idx += 1
            while idx < len(tokens) and (
                tokens[idx].startswith("-") or "=" in tokens[idx]
            ):
                idx += 1
            continue
        if "=" in tok and not tok.startswith("-") and not tok.startswith("/"):
            key, _, _ = tok.partition("=")
            if key.isidentifier():
                idx += 1
                continue
        break
    return tokens[idx:]


def _unwrap_wrappers(tokens: list[str]) -> list[str]:
    """Unwrap command runners like time, nohup, and conda run to inspect the inner command."""
    current = list(tokens)
    while current:
        exe = _cmd_basename(current[0])
        if exe in ("nohup", "time", "nice", "ionice"):
            idx = 1
            while idx < len(current) and current[idx].startswith("-"):
                idx += 1
            current = current[idx:]
            continue
        if exe in ("conda", "mamba") and len(current) >= 3 and current[1] == "run":
            idx = 2
            while idx < len(current) and current[idx].startswith("-"):
                flag = current[idx]
                idx += 2 if flag in ("-n", "--name", "-p", "--prefix", "--cwd") else 1
            current = current[idx:]
            continue
        break
    return current


def _cmd_basename(token: str) -> str:
    """Return executable basename for a command token."""
    return Path(token).name


def _references_guardrail_text(text: str) -> bool:
    """Return True if text mentions protected guardrail paths."""
    return any(name in text for name in (*GUARD_FILES, ".agents/hooks"))


def _check_redirect_targets(
    targets: list[str],
    cwd: Path,
    repo_roots: list[Path],
    artifact_dir: Path | None,
) -> dict[str, str] | None:
    """Validate shell redirection targets against protected and external paths."""
    for target in targets:
        if not target or target == "/dev/null":
            continue
        resolved = _resolve_path(target, cwd)
        if resolved is None:
            return _decision(
                "force_ask", f"Ambiguous shell redirection target: {target}"
            )
        if _is_guardrail_path(resolved, repo_roots):
            return _decision(
                "force_ask", f"Shell redirection targets guardrail file: {resolved}"
            )
        if _is_in_any(resolved, repo_roots) or _is_within(resolved, Path("/tmp")):
            continue
        if artifact_dir is not None and _is_within(resolved, artifact_dir):
            continue
        return _decision(
            "force_ask", f"Shell redirection writes outside repository: {resolved}"
        )
    return None


def _check_git_segment(tokens: list[str]) -> dict[str, str] | None:
    """Check git subcommands for push or destructive history/worktree operations."""
    if _cmd_basename(tokens[0]) != "git":
        return None
    subcmd = ""
    rest: list[str] = []
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("-C", "-c", "--git-dir", "--work-tree"):
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        subcmd = tok
        rest = tokens[idx + 1 :]
        break

    if subcmd == "push":
        return _decision("force_ask", "git push requires explicit user approval.")
    if subcmd == "clean" and any(
        flag.startswith("-") and ("f" in flag or "x" in flag) for flag in rest
    ):
        return _decision(
            "force_ask", "git clean removes untracked files and requires user approval."
        )
    if subcmd == "reset" and "--hard" in rest:
        return _decision(
            "force_ask", "git reset --hard discards changes and requires user approval."
        )
    if subcmd == "branch" and (
        "-D" in rest or ("--delete" in rest and "--force" in rest)
    ):
        return _decision(
            "force_ask", "Force-deleting a git branch requires user approval."
        )
    if subcmd in ("checkout", "restore") and "." in rest:
        return _decision(
            "force_ask",
            f"git {subcmd} . discards working tree changes and requires approval.",
        )
    return None


def _check_delete_segment(
    tokens: list[str], cwd: Path, repo_roots: list[Path]
) -> dict[str, str] | None:
    """Check rm/rmdir/unlink/shred and find -delete commands."""
    exe = _cmd_basename(tokens[0])
    if exe == "find":
        if "-delete" not in tokens[1:]:
            return None
        path_args = [
            tok
            for tok in tokens[1:]
            if not tok.startswith("-") and tok not in ("!", "(", ")")
        ]
        targets = path_args or ["."]
    elif exe in DELETE_COMMANDS:
        targets = [tok for tok in tokens[1:] if not tok.startswith("-") and tok != "--"]
    else:
        return None

    for target in targets:
        resolved = _resolve_path(target, cwd)
        if resolved is None:
            return _decision(
                "force_ask", f"Ambiguous deletion target requires user approval: {target}"
            )
        if _is_guardrail_path(resolved, repo_roots):
            return _decision(
                "force_ask", f"Deleting guardrail file requires user approval: {resolved}"
            )
        if _is_assets_path(resolved, repo_roots):
            return _decision(
                "force_ask", f"Deleting under assets/ requires user approval: {resolved}"
            )
        if _contains_protected_path(resolved, repo_roots):
            return _decision(
                "force_ask",
                f"Deleting directory containing protected assets or guardrails requires approval: {resolved}",
            )
        if not _is_in_any(resolved, repo_roots):
            return _decision(
                "force_ask", f"Deleting outside repository requires user approval: {resolved}"
            )
    return None


def _check_write_command_segment(
    tokens: list[str],
    cwd: Path,
    repo_roots: list[Path],
    artifact_dir: Path | None,
) -> dict[str, str] | None:
    """Protect guardrails and external paths for mv/cp/tee/sed -i."""
    exe = _cmd_basename(tokens[0])
    is_sed_inplace = exe == "sed" and any(
        tok == "-i" or tok.startswith("-i") for tok in tokens[1:]
    )
    if exe not in WRITE_COMMANDS and not is_sed_inplace:
        return None

    non_flag_args = [
        tok for tok in tokens[1:] if not tok.startswith("-") and tok != "--"
    ]
    # cp only reads its sources; mv modifies/removes sources as well as the destination.
    paths_to_check = (
        non_flag_args[-1:] if exe == "cp" and len(non_flag_args) >= 2 else non_flag_args
    )

    for arg in paths_to_check:
        resolved = _resolve_path(arg, cwd)
        if resolved is None:
            continue
        if _is_guardrail_path(resolved, repo_roots):
            return _decision(
                "force_ask", f"Modifying guardrail file requires user approval: {resolved}"
            )
        if exe == "mv" and (
            _is_assets_path(resolved, repo_roots)
            or _contains_protected_path(resolved, repo_roots)
        ):
            return _decision(
                "force_ask", f"Moving protected path requires user approval: {resolved}"
            )
        if exe in ("mv", "cp", "tee", "truncate", "dd") and not (
            _is_in_any(resolved, repo_roots)
            or _is_within(resolved, Path("/tmp"))
            or (artifact_dir is not None and _is_within(resolved, artifact_dir))
        ):
            return _decision(
                "force_ask", f"{exe} targets path outside repository: {resolved}"
            )
    return None


def _is_smoke_or_dry_run_training(tokens: list[str]) -> bool:
    """Return True if a training.py invocation is a smoke test, fast_dev_run, or dry run."""
    for idx, tok in enumerate(tokens):
        if tok in TRAINING_SMOKE_FLAGS or tok.startswith(("--cfg=", "--info=")):
            return True
        if TRAINING_FAST_DEV_RE.search(tok):
            return True
        if (
            tok in ("--config-name", "-cn")
            and idx + 1 < len(tokens)
            and "smoke" in tokens[idx + 1].lower()
        ):
            return True
        if tok.startswith(("--config-name=", "-cn=")) and "smoke" in tok.lower():
            return True
    return False


def _check_training_segment(tokens: list[str]) -> dict[str, str] | None:
    """Require confirmation for full training.py runs while allowing smoke/dry runs."""
    if not any(tok == "training.py" or tok.endswith("/training.py") for tok in tokens):
        return None
    if _is_smoke_or_dry_run_training(tokens):
        return None
    return _decision(
        "force_ask",
        "Full training run via training.py requires user approval (smoke/dry runs are exempt).",
    )


def _is_target_env_selected(tokens: list[str], env: Mapping[str, str]) -> bool:
    """Return True if package installation targets the ocqr conda environment."""
    if any(f"envs/{TARGET_CONDA_ENV}" in tok for tok in tokens):
        return True
    for idx, tok in enumerate(tokens):
        if (
            tok in ("-n", "--name")
            and idx + 1 < len(tokens)
            and tokens[idx + 1] == TARGET_CONDA_ENV
        ):
            return True
        if tok in (f"--name={TARGET_CONDA_ENV}", f"-n{TARGET_CONDA_ENV}"):
            return True
    return env.get("CONDA_DEFAULT_ENV") == TARGET_CONDA_ENV


def _check_package_install_segment(
    tokens: list[str], env: Mapping[str, str]
) -> dict[str, str] | None:
    """Allow conda/pip installs inside ocqr, and prompt for any other environment."""
    exe = _cmd_basename(tokens[0])
    is_conda_install = exe in ("conda", "mamba") and "install" in tokens[1:]
    is_pip_install = (exe in ("pip", "pip3") and "install" in tokens[1:]) or (
        exe.startswith("python")
        and "-m" in tokens[1:]
        and "pip" in tokens[1:]
        and "install" in tokens[1:]
    )
    if not (is_conda_install or is_pip_install):
        return None
    if _is_target_env_selected(tokens, env):
        return None
    return _decision(
        "force_ask",
        f"Package installation outside the {TARGET_CONDA_ENV} conda environment requires user approval.",
    )


def _check_inline_python_segment(tokens: list[str]) -> dict[str, str] | None:
    """Guard inline python -c snippets that delete/write external or protected paths."""
    exe = _cmd_basename(tokens[0])
    if not exe.startswith("python") or "-c" not in tokens[1:]:
        return None
    c_idx = tokens.index("-c")
    code = tokens[c_idx + 1] if c_idx + 1 < len(tokens) else ""
    has_destructive_call = any(
        kw in code
        for kw in (
            "remove(",
            "unlink(",
            "rmtree(",
            "rmdir(",
            "write_text(",
            "write_bytes(",
            "open(",
        )
    )
    if not has_destructive_call:
        return None
    if _references_guardrail_text(code) or "assets" in code:
        return _decision("force_ask", "Inline python write/delete targets protected paths.")
    return _decision("force_ask", "Inline python file mutation requires user approval.")


def _evaluate_segment_command(
    tokens: list[str],
    cwd: Path,
    repo_roots: list[Path],
    artifact_dir: Path | None,
) -> dict[str, str] | None:
    """Run all safety checks on an unwrapped command segment."""
    checks = (
        _check_git_segment(tokens),
        _check_delete_segment(tokens, cwd, repo_roots),
        _check_write_command_segment(tokens, cwd, repo_roots, artifact_dir),
        _check_training_segment(tokens),
        _check_inline_python_segment(tokens),
    )
    first_ask: dict[str, str] | None = None
    for result in checks:
        if result is None:
            continue
        if result["decision"] == "deny":
            return result
        first_ask = first_ask or result
    return first_ask


def _evaluate_run_command(
    args: Mapping[str, Any],
    cwd: Path,
    repo_roots: list[Path],
    artifact_dir: Path | None,
    env: Mapping[str, str],
) -> dict[str, str]:
    """Evaluate a run_command invocation against safety guardrails."""
    command_line = str(args.get("CommandLine") or "")
    if not command_line.strip():
        return _decision("allow", "Empty command.")

    if REMOTE_PIPE_RE.search(command_line):
        return _decision(
            "deny", "Piping remote scripts directly into an interpreter is blocked."
        )

    try:
        tokens = _split_shell_tokens(command_line)
    except ValueError:
        return _decision(
            "force_ask", "Unparseable shell command requires user approval."
        )

    segments = _split_segments(tokens)
    worst_ask: dict[str, str] | None = None

    for segment in segments:
        clean_tokens, redirect_targets = _extract_redirections(segment)
        redir_res = _check_redirect_targets(
            redirect_targets, cwd, repo_roots, artifact_dir
        )
        if redir_res is not None:
            if redir_res["decision"] == "deny":
                return redir_res
            worst_ask = worst_ask or redir_res

        cmd_tokens = _strip_env_prefix(clean_tokens)
        if not cmd_tokens:
            continue

        if _cmd_basename(cmd_tokens[0]) == "sudo":
            return _decision("force_ask", "Privileged sudo command requires user approval.")

        # Check package installation before unwrapping `conda run`.
        pkg_res = _check_package_install_segment(cmd_tokens, env)
        if pkg_res is not None:
            worst_ask = worst_ask or pkg_res

        cmd_tokens = _unwrap_wrappers(cmd_tokens)
        if not cmd_tokens:
            continue

        # Allow pure read commands without further write checks.
        if _cmd_basename(cmd_tokens[0]) in READ_COMMANDS and not (
            _cmd_basename(cmd_tokens[0]) == "find" and "-delete" in cmd_tokens[1:]
        ):
            continue

        result = _evaluate_segment_command(cmd_tokens, cwd, repo_roots, artifact_dir)
        if result is not None:
            if result["decision"] == "deny":
                return result
            worst_ask = worst_ask or result

    if worst_ask is not None:
        return worst_ask
    return _decision("allow", "Command satisfies repository safety guardrails.")


def evaluate_tool_call(
    payload: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Evaluate a PreToolUse payload and return a hook decision object."""
    active_env = os.environ if env is None else env
    raw_cwd = payload.get("cwd")
    cwd = (
        Path(raw_cwd).expanduser().resolve()
        if isinstance(raw_cwd, str) and raw_cwd
        else Path.cwd().resolve()
    )
    repo_roots = _resolve_repo_roots(payload, cwd)
    raw_artifact = payload.get("artifactDirectoryPath")
    artifact_dir = (
        Path(raw_artifact).expanduser().resolve()
        if isinstance(raw_artifact, str) and raw_artifact
        else None
    )

    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, Mapping):
        return _decision("force_ask", "Missing toolCall metadata in PreToolUse payload.")

    tool_name = str(tool_call.get("name") or "")
    raw_args = tool_call.get("args")
    args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}

    if tool_name in FILE_WRITE_TOOLS:
        return _evaluate_file_tool(args, cwd, repo_roots, artifact_dir)
    if tool_name == "run_command":
        return _evaluate_run_command(args, cwd, repo_roots, artifact_dir, active_env)
    return _decision("allow", f"No guard restriction for tool {tool_name}.")


def main() -> int:
    """Read PreToolUse JSON from stdin and write the decision JSON to stdout."""
    try:
        payload: Any = json.load(sys.stdin)
        if not isinstance(payload, dict):
            result = _decision("force_ask", "Invalid PreToolUse payload type.")
        else:
            result = evaluate_tool_call(payload)
    except Exception as exc:  # noqa: BLE001 - top-level hook fail-safe must never crash
        result = _decision("force_ask", f"Hook evaluation error: {exc}")

    sys.stdout.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
