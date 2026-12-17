"""Run after the CPU release build with python -m unittest discover -s tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colab

TARGET = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve()
BINARY = TARGET / "release" / ("neuro-trainer.exe" if os.name == "nt" else "neuro-trainer")


class ColabTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "content"
        self.runs = Path(temp.name) / "runs"
        self.cfg = dict(run_id="trial", seed=42, workers=1, git_revision="a"*40,
                        resume="auto", steps=64, duration_seconds=20,
                        checkpoint_interval_seconds=300, eval_interval_seconds=300, unpaced=True)

    def train(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return colab.train(BINARY, self.runs, self.work, {**self.cfg, **kw})

    def test_retention_fallback_and_independent_best(self):
        with self.assertRaises(RuntimeError):
            self.train(resume="latest")
        for _ in range(4):
            store = self.train()
        self.assertEqual(len(list(store.latest.glob("*/complete.json"))), 3)
        best = store.valid[store.best][0]
        original = colab.digest(best[0] / "state.json")
        trees = sorted(store.latest.iterdir(), reverse=True)
        (trees[0] / "complete.json").unlink()
        (trees[1] / "state.json").write_bytes(b"corrupt")
        shutil.rmtree(self.work)
        with self.assertRaises(RuntimeError):
            self.train(seed=17)
        with self.assertRaises(RuntimeError):
            self.train(git_revision="b"*40)
        with self.assertRaises(ValueError):
            self.train(resume="none")
        store = self.train(resume="latest", steps=1)
        self.assertEqual(colab.inspect(BINARY, store.current(store.latest))["steps"], 129)
        self.assertEqual(colab.digest(best[0] / "state.json"), original)
        self.assertGreaterEqual(store.valid[store.best][0][2]["progress"]["evaluation"],
                                best[2]["progress"]["evaluation"])
        with (store.metrics / "partial.jsonl").open("wb") as f:
            f.write(b'{"partial":')
        self.assertEqual(len(list(colab.records(store.metrics))), 5)

    def test_varied_course_uses_its_own_checkpoint_and_preserves_transitions(self):
        store = self.train(varied=True, steps=2112)
        self.assertTrue(colab.inspect(BINARY, store.current(store.latest))["varied"])
        with self.assertRaises(RuntimeError):
            self.train(varied=False, steps=4)
        resumed = self.train(varied=True, steps=96, workers=2)
        uninterrupted = self.train(varied=True, steps=2208, run_id="continuous")
        def snapshot(run):
            state = json.loads(run.current(run.latest).read_bytes())
            return {k: state[k] for k in ("env", "net", "steps", "rng", "replay")}
        self.assertEqual(snapshot(resumed), snapshot(uninterrupted))
        colab.export(BINARY, resumed.current(resumed.best), self.work / "varied-policy.json")

    def test_repairs_interrupted_best_copy(self):
        store = self.train()
        best = store.valid[store.best][0][0]
        stamp = colab.digest(best / "state.json")
        (best / "complete.json").unlink()
        after = self.train(steps=1)
        self.assertIn(stamp, [colab.digest(e[1]) for e in after.valid[after.best]])

    def test_challenge_preset_resumes_adam_and_rejects_mismatched_settings(self):
        settings = dict(varied=True, challenge=True, preset="improved")
        self.train(**settings, steps=2144)
        with self.assertRaises(RuntimeError):
            self.train(**{**settings, "preset": "gentle"})
        with self.assertRaises(RuntimeError):
            self.train(**{**settings, "challenge": False})
        resumed = self.train(**settings, steps=64, workers=2)
        reference = self.train(**settings, steps=2208, run_id="continuous")

        def snapshot(store):
            state = json.loads(store.current(store.latest).read_bytes())
            return {k: state[k] for k in ("env", "net", "steps", "rng", "replay")}

        state = snapshot(resumed)
        self.assertEqual(state, snapshot(reference))
        self.assertEqual(state["net"]["adam"]["t"], 52)
        self.assertTrue(any(t["expert"] for t in state["replay"]))
        self.assertTrue(list(colab.records(resumed.metrics))[-1]["evaluation_details"])
        colab.export(BINARY, resumed.current(resumed.best), self.work / "challenge-policy.json")

    def test_manifest_and_transfer_failure(self):
        store = self.train()
        path = store.valid[store.latest][0][0] / "complete.json"
        manifest = json.loads(path.read_bytes())
        manifest["state"]["schema"] = 99
        path.write_text(json.dumps(manifest))
        with self.assertRaises(RuntimeError):
            self.train()
        with mock.patch.object(colab, "verified_copy", side_effect=IOError("disk full")):
            with self.assertRaisesRegex(IOError, "disk full"):
                self.train(run_id="no-space")
        self.assertFalse(list((self.runs / "no-space").rglob("complete.json")))

    def test_lock_and_periodic_duration(self):
        self.runs.mkdir()
        with colab.writer(self.runs, "one"):
            with self.assertRaises(RuntimeError):
                with colab.writer(self.runs, "two"):
                    self.fail("concurrent writer")
        store = self.train(steps=None, duration_seconds=2, checkpoint_interval_seconds=1)
        rows = list(colab.records(store.metrics))
        self.assertEqual([r["checkpoint"] for r in rows], ["periodic", "final"])
        self.assertGreaterEqual(rows[-1]["elapsed_seconds"], 2)
        self.assertIsNone(rows[0]["evaluation"])
        self.assertIn("persisted", rows[-1])

    def test_interrupt_restore_and_export(self):
        store = self.train(steps=2112)
        prior = store.current(store.latest)
        # Kill a separate continuation after its first periodic save, before finalization.
        scratch = self.work / "kill"
        args = [BINARY, "resume", "--dir", scratch, "--checkpoint", prior,
                "--checkpoint-interval-seconds", "1", "--unpaced", "--duration-seconds", "30"]
        with subprocess.Popen(args) as child:
            try:
                until = time.monotonic() + 15
                while time.monotonic() < until and child.poll() is None:
                    metrics = scratch / "metrics.jsonl"
                    if metrics.exists() and metrics.stat().st_size:
                        break
                    time.sleep(.05)
                else:
                    self.fail("missing periodic checkpoint")
            finally:
                child.kill()
                child.wait()
        local = colab.inspect(BINARY, scratch / "latest.json")
        self.assertGreater(local["steps"], 2112)
        shutil.rmtree(self.work)
        store = self.train(steps=32, workers=2)
        meta = colab.inspect(BINARY, store.current(store.latest))
        self.assertEqual((meta["steps"], meta["updates"]), (2144, 36))
        reference = self.train(steps=2144, run_id="reference")
        def read(path):
            state = json.loads(path.read_bytes())
            for name in ["progress", "best"]:
                state.pop(name)
            return state
        self.assertEqual(read(store.current(store.latest)), read(reference.current(reference.latest)))
        colab.export(BINARY, store.current(store.best), self.work / "policy.json")

    @unittest.skipUnless(sys.platform == "linux", "Linux signals")
    def test_linux_signals(self):
        for sig in [signal.SIGINT, signal.SIGTERM]:
            folder = self.work / str(sig)
            with subprocess.Popen([BINARY, "train", "--backend", "cpu", "--dir", folder,
                                   "--duration-seconds", "15"]) as child:
                for _ in range(100):
                    if (folder / "metrics.jsonl").exists():
                        break
                    time.sleep(.05)
                child.send_signal(sig)
                self.assertEqual(child.wait(timeout=10), 0)
                self.assertTrue((folder / "session.json").exists())


class NotebookTests(unittest.TestCase):
    def test_cells(self):
        notebook = json.loads((ROOT / "notebooks/dude_jump_colab.ipynb").read_bytes())
        self.assertEqual(notebook["nbformat"], 4)
        cells = notebook["cells"]
        self.assertEqual(len(set(c["id"] for c in cells)), len(cells))
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_nbformat(self):
        try:
            import nbformat
        except ImportError:
            self.skipTest("nbformat unavailable")
        nbformat.validate(nbformat.read(ROOT / "notebooks/dude_jump_colab.ipynb", as_version=4))


if __name__ == "__main__":
    unittest.main()
