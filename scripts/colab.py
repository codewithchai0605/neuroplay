"""Foreground Rust trainer and verified Drive transfers. Stdlib only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import uuid

GENERATION = re.compile(r"[0-9]{20}-[0-9]{20}-[0-9a-f]{32}")


def write_json(path, obj):
    with path.open("x", encoding="utf8") as file:
        json.dump(obj, file, allow_nan=False, sort_keys=True)
    if json.loads(path.read_bytes()) != obj:
        raise IOError(f"Read-back failed for {path}")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)
    return {"bytes": path.stat().st_size, "sha256": hasher.hexdigest()}


def verified_copy(source, dest, expected=None):
    stamp = expected if expected is not None else digest(source)
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    if digest(dest) != stamp:
        raise IOError(f"Size or SHA-256 mismatch for {source} -> {dest}")
    return stamp


@contextmanager
def writer(run, session):
    lock = run / "ACTIVE"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Writer lock at {lock}. Confirm the prior VM has stopped "
                           "before manually removing this stale directory.") from None
    owner = lock / session
    try:
        owner.touch(exist_ok=False)
        yield
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


def inspect(binary, source):
    return json.loads(subprocess.check_output(
        [binary, "inspect", "--checkpoint", source], text=True))


def compatible(info, run_id, seed, revision, preset):
    p = info["progress"]
    algorithm = {"gentle": "neuroplay-double-dqn-sgd-v1",
                 "improved": "neuroplay-double-dqn-extended-v1"}[preset]
    return (info["schema"] == 1 and info["recording_defaults"] and info.get(f"{preset}_cpu", False)
            and p["identity"] == dict(algorithm=algorithm,
                                      dimensions=[46, 128, 64, 3], observation_schema=1,
                                      seed=seed, run_id=run_id, git_revision=revision))


def generation_name(info):
    return f"{info['steps']:020}-{time.time_ns():020}-{uuid.uuid4().hex}"


class Store:
    """Check all state with Rust. Never read a path supplied by a manifest."""
    def __init__(self, binary, run, local, seed, revision, varied=False,
                 challenge=False, preset="gentle"):
        self.varied, self.challenge, self.preset = varied, challenge, preset
        self.binary, self.run, self.local = binary, run, local
        self.seed, self.revision = seed, revision
        self.latest = run / "checkpoints"
        self.best = run / "models/best"
        self.metrics = run / "metrics"
        self.valid = {self.latest: [], self.best: []}
        for directory in [self.latest, self.best.parent, self.best, self.metrics, local]:
            directory.mkdir(exist_ok=True, parents=True)
            if directory.is_symlink():
                raise ValueError(f"Unexpected symlink {directory}")

    def check(self, path):
        info = inspect(self.binary, path)
        if (info.get("varied", False) != self.varied
                or info.get("challenge", False) != self.challenge):
            raise ValueError("Course mode mismatch. Use the original VARIED and CHALLENGE settings.")
        if not compatible(info, self.run.name, self.seed, self.revision, self.preset):
            raise ValueError("Run ID, seed, revision or trainer configuration mismatch")
        return info

    def restore(self, mode):
        if mode not in ("none", "latest", "auto"):
            raise ValueError("Unknown resume mode")
        found = False
        for root, entries in self.valid.items():
            for folder in sorted(root.iterdir(), reverse=True):
                if not GENERATION.fullmatch(folder.name) or folder.is_symlink():
                    continue
                marker = folder / "complete.json"
                if not marker.is_file():
                    print("Skipping incomplete", folder)
                    continue
                found = True
                if mode == "none":
                    raise ValueError("Existing run. Use auto or choose a new run ID.")
                path = self.local / (root.name + "-" + folder.name + ".json")
                try:
                    manifest = json.loads(marker.read_bytes())
                    if (manifest["version"] != 1 or manifest["generation"] != folder.name
                            or manifest["kind"] != root.name):
                        raise ValueError("Wrong manifest schema, kind or generation")
                    verified_copy(folder / "state.json", path, manifest["file"])
                    info = self.check(path)
                    if (info != manifest["state"] or info["steps"] != int(folder.name[:20])
                            or (root == self.best and info["progress"]["evaluation"] is None)):
                        raise ValueError("Checkpoint and manifest disagree")
                    entries.append((folder, path, info))
                except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as exc:
                    print("Skipping invalid", folder, exc)
                    path.unlink(missing_ok=True)
            self.sort(root)
        if not self.valid[self.latest] and (found or mode == "latest"):
            raise RuntimeError("No valid compatible checkpoint. Check revision, run and seed.")
        # A VM may die after committing latest but before copying an improved best.
        evaluated = [e for e in self.valid[self.latest] if e[2]["progress"]["evaluation"] is not None]
        if evaluated:
            _, path, info = max(evaluated, key=lambda e: e[2]["progress"]["evaluation"])
            self.consider_best(path, info)
        return self.current(self.latest)

    def consider_best(self, path, info):
        score = info["progress"]["evaluation"]
        previous = self.valid[self.best]
        if score is not None and (not previous or score > previous[0][2]["progress"]["evaluation"]):
            self.publish(self.best, generation_name(info), path, info)

    def sort(self, root):
        self.valid[root].sort(key=lambda e: (e[2]["progress"]["evaluation"]
                              if root == self.best else e[0].name), reverse=True)

    def current(self, root):
        return self.valid[root][0][1] if self.valid[root] else None

    def publish(self, root, generation, snapshot, info):
        folder = root / generation
        folder.mkdir()
        stamp = verified_copy(snapshot, folder / "state.json")
        manifest = dict(version=1, kind=root.name, generation=generation, file=stamp, state=info)
        write_json(folder / "complete.json", manifest)
        # Keep independent local names so pruning latest never unlinks the best.
        local = self.local / (root.name + "-" + generation + ".json")
        local.hardlink_to(snapshot)
        entries = self.valid[root]
        entries.append((folder, local, info))
        self.sort(root)
        limit = 3 if root == self.latest else 2
        while len(entries) > limit:
            old, old_local, _ = entries[-1]
            if (old.parent != root or not GENERATION.fullmatch(old.name)
                    or old.is_symlink() or root.is_symlink()):
                raise ValueError(f"Unsafe pruning path {old}")
            (old / "complete.json").unlink()
            (old / "state.json").unlink()
            old.rmdir()
            old_local.unlink()
            entries.pop()

    def persist(self, snapshot, batch):
        start = time.monotonic()
        info = self.check(snapshot)
        row = batch[-1]
        if info["steps"] != row["steps"] or info["progress"]["evaluation"] != row["evaluation"]:
            raise ValueError("Snapshot mismatch")
        name = generation_name(info)
        self.publish(self.latest, name, snapshot, info)
        self.consider_best(snapshot, info)
        row.update(persisted=name, transfer_seconds=time.monotonic() - start)
        log = self.local / (name + ".jsonl")
        log.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in batch), encoding="utf8")
        verified_copy(log, self.metrics / log.name)
        snapshot.unlink()
        print(f"Persisted {name} in {row['transfer_seconds']:.2f}s", flush=True)


def command(binary, local, cfg, session, source=None):
    args = ([binary, "resume", "--checkpoint", source] if source else
            [binary, "train", "--backend", "cpu", "--seed", str(cfg["seed"])])
    args += ["--dir", local, "--session-id", session, "--stream-checkpoints"]
    for key in ("workers", "steps", "duration_seconds", "checkpoint_interval_seconds",
                "eval_interval_seconds", "run_id", "git_revision"):
        if cfg[key] is not None:
            args += ["--" + key.replace("_", "-"), str(cfg[key])]
    if not source:
        args += ["--preset", cfg.get("preset", "gentle")]
        for mode in ("varied", "challenge"):
            if cfg.get(mode):
                args.append(f"--{mode}")
    if cfg["unpaced"]:
        args.append("--unpaced")
    return args


def foreground(args, store):
    # One transfer in flight. Rust waits at the next snapshot if Drive falls behind.
    pending, batch, final = None, [], False
    stop = store.local / "STOP"

    def interrupt(signum, frame):
        stop.touch()

    with ThreadPoolExecutor(max_workers=1) as pool, subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
                if pending and pending.done():
                    pending.result()
                row = json.loads(line)
                if "sequence" not in row:
                    continue
                batch.append(row)
                if row["snapshot"]:
                    if pending:
                        pending.result()
                    pending = pool.submit(store.persist, store.local / row["snapshot"], batch)
                    batch = []
                    proc.stdin.write("queued\n")
                    proc.stdin.flush()
                    final = row["checkpoint"] == "final"
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)
            if not final:
                raise RuntimeError("Trainer exited without a final checkpoint")
        finally:
            try:
                if proc.poll() is None:
                    stop.touch()
                    proc.stdin.close()
                if pending:
                    pending.result()
            finally:
                for sig, original in handlers.items():
                    signal.signal(sig, original)


def train(binary, runs, work, cfg):
    session = uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", cfg["run_id"]):
        raise ValueError("Invalid run ID")
    if cfg.get("preset", "gentle") not in ("gentle", "improved"):
        raise ValueError("Unknown learner preset")
    run = runs / cfg["run_id"]
    run.mkdir(exist_ok=True, parents=True)
    if run.is_symlink():
        raise ValueError("Run must not be a symlink")
    with writer(run, session):
        store = Store(binary, run, work / session, cfg["seed"], cfg["git_revision"],
                      varied=cfg.get("varied", False), challenge=cfg.get("challenge", False),
                      preset=cfg.get("preset", "gentle"))
        source = store.restore(cfg["resume"])
        print("Session", session, cfg, "Restoring" if source else "Fresh run", source, flush=True)
        write_json(run / f"session-{session}.json", dict(config=cfg, resumed_from=source.name if source else None))
        foreground(command(binary, store.local, cfg, session, source), store)
        return store


def records(directory):
    seen = set()
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_bytes().splitlines():
            try:
                row = json.loads(line)
                key = (row["session_id"], row["sequence"])
                if key not in seen and math.isfinite(row["steps"]):
                    seen.add(key)
                    yield row
            except (ValueError, KeyError, TypeError):
                continue


def export(binary, checkpoint, output):
    subprocess.run([binary, "export", "--checkpoint", checkpoint, "--output", output], check=True)
    subprocess.run([binary, "verify-phone-policy", output], check=True)
    return output
