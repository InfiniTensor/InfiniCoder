"""Packaged CPU namespace and caller-owned independent final-check adapter."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

from infinicoder.runtime.agent_execution import UnsupportedCore, NativeTaskBinding, FinalAcceptance
from infinicoder.execution.native_sandbox import NativeSandboxExecution
from infinicoder.verification.verification import Snapshot, parse_test_summary, outcome_acceptable
from infinicoder.execution.workspace_tools import Workspace, run_process


def cpu_mounts(runtime):
    values = [Path(p) for p in ("/usr", "/bin", "/sbin", "/lib", "/lib64") if Path(p).exists()]
    if not any(runtime.is_relative_to(p) for p in values):
        values.append(runtime)
    return values


def validate_cpu_script(script, workspace, state, mounts):
    """Check script placement without executing or freezing the caller's code."""
    if not script:
        raise UnsupportedCore("caller check script required")
    path = Path(script).absolute()
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise UnsupportedCore("expected a standalone regular check script")
    excluded = [workspace, *mounts]
    if state is not None:
        excluded.append(state)
    resolved = path.resolve()
    if any(resolved.is_relative_to(Path(root).resolve()) for root in excluded):
        raise UnsupportedCore("check script must be outside workspace, state and runtime mounts")
    if path.stat().st_size > 1024**2:
        raise UnsupportedCore("check script must be at most 1 MiB")


# Set the limit in a fresh launcher. A preexec_fn is unsafe in threaded callers.
# Only the already assembled namespace argv is executed, with no shell expansion.
_LIMIT_ADDRESS_SPACE = """
import os, resource, signal, sys
limit = int(sys.argv[1])
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
limit = min(n for n in (limit, soft, hard) if n != resource.RLIM_INFINITY)
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
# Match subprocess.Popen(restore_signals=True) after the Python launcher.
for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_DFL)
os.execv(sys.argv[2], sys.argv[2:])
"""


class CpuExecution(NativeSandboxExecution):
    """Only system/runtime files and /workspace are exposed;no host-root bind."""

    identity = "packaged_linux_CPU_bwrap_v1;private_network_pid;explicit_runtime_mounts"

    def __init__(
        self,
        scratch,
        *,
        trials=False,
        task_environment="command-private",
        python_environment=None,
        command_address_space_bytes=8 * 1024**3,
    ):
        if type(command_address_space_bytes) is not int or not (
            64 * 1024**2 <= command_address_space_bytes < 2**63
        ):
            raise ValueError("command address space must be at least 64 MiB and fit in int64")
        self.command_address_space_bytes = command_address_space_bytes
        self.identity += f";command_as={command_address_space_bytes}"
        self.program = shutil.which("bwrap")
        self.runtime = Path(python_environment or sys.prefix).resolve()
        self.explicit_runtime = python_environment is not None
        if python_environment is not None and (
            not (self.runtime / "pyvenv.cfg").is_file()
            or not (self.runtime / "bin/python").is_file()
        ):
            raise ValueError("python_environment must be an existing Linux virtual environment")
        self.checked = None
        super().__init__(
            self.builder, scratch, snapshot_trials=trials, task_environment=task_environment
        )

    def mounts(self):
        return cpu_mounts(self.runtime)

    def command_argv(self, argv):
        if not self.program or not argv or argv[0] != self.program:
            raise UnsupportedCore("expected the configured CPU namespace launcher")
        return [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _LIMIT_ADDRESS_SPACE,
            str(self.command_address_space_bytes),
            *argv,
        ]

    def builder(self, workspace, command):
        if self.program is None:
            raise UnsupportedCore("install bubblewrap;no host-shell fallback")
        argv = [
            self.program,
            "--unshare-user",
            "--unshare-pid",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/home",
            "--tmpfs",
            "/proc",
            "--dev",
            "/dev",
            "--dir",
            "/etc",
        ]
        for path in self.mounts():
            argv += ["--ro-bind", str(path), str(path)]
        for path in ("/etc/ld.so.cache", "/etc/alternatives"):
            if Path(path).exists():
                argv += ["--ro-bind", path, path]
        argv += [
            "--bind",
            str(workspace),
            "/workspace",
            "--chdir",
            "/workspace",
            "--dir",
            "/tmp/home",
            "--setenv",
            "HOME",
            "/tmp/home",
            "--setenv",
            "USER",
            "worker",
            "--setenv",
            "PATH",
            str(self.runtime / "bin") + ":/usr/bin:/bin",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "CUDA_VISIBLE_DEVICES",
            "",
        ]
        return argv + list(command)

    def validate(self, request):
        if sys.platform != "linux":
            raise UnsupportedCore("packaged CPU profile requires Linux and bubblewrap")
        super().validate(request)
        workspace = Path(request.workspace).resolve()
        if self.explicit_runtime and (
            self.runtime.is_relative_to(workspace) or workspace.is_relative_to(self.runtime)
        ):
            raise UnsupportedCore(
                "project Python environment must be separate from the editable workspace"
            )
        if self.program is None:
            raise UnsupportedCore("install bubblewrap;no host-shell fallback")
        if not Path(request.state_dir).parent.is_dir():
            raise UnsupportedCore(
                "state parent must exist;choose a fresh run directory outside workspace"
            )
        for private in (Path(request.state_dir).resolve(), self.scratch.resolve()):
            if any(private.is_relative_to(path.resolve()) for path in self.mounts()):
                raise UnsupportedCore(
                    "state/scratch must be outside the read-only system/runtime mounts"
                )
        if self.checked != Path(request.workspace).resolve():
            probe = run_process(
                self.command_argv(self.builder(request.workspace, ["/bin/true"])),
                request.workspace,
                timeout=5,
                max_output=2000,
                spool_cap=10000,
            )
            if probe.exit_code != 0 or probe.timed_out:
                raise UnsupportedCore(
                    "CPU namespace unavailable;no host-shell fallback: " + probe.output[-300:]
                )
            self.checked = Path(request.workspace).resolve()


def _refreshed_wal_index(original, checked, name):
    """SQLite may rebuild WAL-index metadata during read-only access.

    https://www.sqlite.org/walformat.html describes the 136-byte header.
    Database pages, WAL frames and the index payload must stay identical.
    """
    db = Path(original) / name[:-4]
    wal = Path(str(db) + "-wal")
    before, after = Path(original) / name, Path(checked) / name
    if any(p.is_symlink() or not p.is_file() for p in (db, wal, before, after)):
        return False
    if before.stat().st_size != after.stat().st_size or before.stat().st_size < 32768:
        return False
    with db.open("rb") as data, wal.open("rb") as log:
        if data.read(16) != b"SQLite format 3\0" or log.read(4) not in (b"7\x7f\x06\x82", b"7\x7f\x06\x83"):
            return False
    with before.open("rb") as a, after.open("rb") as b:
        old, new = a.read(136), b.read(136)
        if old[:4] != (3007000).to_bytes(4, sys.byteorder) or new[:4] != old[:4]:
            return False
        if new[:48] != new[48:96] or new[12:40] != old[12:40]:
            return False
        while block := a.read(1024 * 1024):
            if b.read(len(block)) != block:
                return False
    return True


def _unchanged_inputs(inputs, outputs, original, checked):
    for name, value in inputs.items():
        if outputs.get(name) == value:
            continue
        if not (
            name.endswith("-shm") and name in outputs
            and name[:-4] in inputs and name[:-4] + "-wal" in inputs
            and outputs[name].partition(":")[0] == value.partition(":")[0]
            and _refreshed_wal_index(original, checked, name)
        ):
            return False
    return True


class ScriptAcceptance:
    """Freeze a trusted caller script,then check a separate final snapshot."""

    identity = "caller_frozen_python_check_v1;external_snapshot;structured_test_result"

    def __init__(self, script, execution, *, timeout=180):
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 3600
        ):
            raise ValueError("final_timeout must be positive and at most3600 seconds")
        self.script = Path(script).absolute()
        self.execution = execution
        self.timeout = timeout
        self.raw = None

    def validate(self, request):
        if request.spec.checks:
            raise UnsupportedCore(
                "CPU profile uses explicit check_script;use a custom acceptance adapter for TaskSpec.checks"
            )
        validate_cpu_script(
            self.script, request.workspace, request.state_dir, self.execution.mounts()
        )
        if self.raw is None:
            self.raw = self.script.read_bytes()

    @contextmanager
    def public_command(self, request, deadline):
        self.validate(request)
        frozen = Path(request.state_dir) / "caller-final-check.py"
        with frozen.open("xb") as stream:
            stream.write(self.raw)
        frozen.chmod(0o400)
        yield NativeTaskBinding(
            request.spec.task, "verbatim_task;caller_final_script_is_not_public_test"
        )

    def verify(self, request, *, deadline=None, pending_path=None, pending_revision=None):
        started = time.monotonic()
        state = Path(request.state_dir)
        frozen = state / "caller-final-check.py"
        if frozen.read_bytes() != self.raw:
            raise ValueError("frozen caller check changed")
        folder = state / "independent-final"
        folder.mkdir(exist_ok=False)
        snapshot = Snapshot(request.workspace, folder / "workspace")
        tree = Workspace(snapshot.dir)
        inputs = {} if pending_path is not None else None
        revision = tree.input_revision if pending_path is not None else tree.revision
        before = revision(deadline=deadline, manifest=inputs)
        command = [
            "python",
            "-B",
            "-c",
            "import runpy,sys;sys.path.insert(0,'/workspace');runpy.run_path('/tmp/ic-final-check.py',run_name='__main__')",
        ]
        argv = self.execution.builder(snapshot.dir, command)
        if pending_path is not None:
            # This is the actual test tree, one copy beyond the staged overlay.
            # Keep the deliverable immutable while allowing unrelated build output.
            if before != pending_revision or pending_path not in inputs:
                raise ValueError("final checkout differs from the pending revision")
            target = tree.path(pending_path)
            argv[-len(command) : -len(command)] = [
                "--ro-bind", str(target), "/workspace/" + pending_path
            ]
        argv[-len(command) : -len(command)] = ["--ro-bind", str(frozen), "/tmp/ic-final-check.py"]
        remaining = self.timeout - (time.monotonic() - started)
        if deadline is not None:
            remaining = min(remaining, deadline - time.monotonic())
        result = run_process(
            argv, snapshot.dir, timeout=max(0, remaining), max_output=16000, spool_cap=4 * 1024**2
        )
        summary = parse_test_summary(result.output)
        acceptable, reason = outcome_acceptable(summary)
        if summary.get("format") == "exit-code-only":
            acceptable = False
            reason = "trusted check must report nonzero structured test counts"
        deliverable = Path(request.workspace) if pending_path is not None else snapshot.dir
        missing = [p for p in request.spec.required_artifacts if not (deliverable / p).is_file()]
        outputs = {} if inputs is not None else None
        after = revision(deadline=deadline, manifest=outputs)
        if inputs is not None and not _unchanged_inputs(inputs, outputs, request.workspace, snapshot.dir):
            acceptable = False
            reason = "independent check modified or removed a staged input"
        passed = (
            result.exit_code == 0
            and not result.timed_out
            and not result.truncated
            and acceptable
            and not missing
        )
        reference = folder / "result.json"
        reference.write_text(
            json.dumps(
                dict(
                    passed=passed,
                    check_sha256=hashlib.sha256(self.raw).hexdigest(),
                    source_revision_before=before,
                    source_revision_after=after,
                    protected_source=pending_path,
                    identity_scope="snapshot content;external runtime dependencies separately identified by CPU profile",
                    summary=summary,
                    reason=reason,
                    missing_required_artifacts=missing,
                    process=result.__dict__,
                    wall_s=time.monotonic() - started,
                    independent_of_agent_submission=True,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf8",
        )
        return FinalAcceptance(bool(passed), str(reference))
