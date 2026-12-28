import contextlib
import io
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import backward_propagation as train
import model_store as store


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in store.SHAPES:
            shutil.copyfile(store.MODEL / name, self.root / name)
        model = patch.object(store, "MODEL", self.root)
        model.start()
        self.addCleanup(model.stop)

    def test_1000_steps(self):
        rng = random.Random(42)
        weights = store.load_model()
        with patch.object(train, "random", rng), contextlib.redirect_stdout(io.StringIO()):
            for step in range(1000):
                state = rng.getstate()
                x, y = train.sample_batch()
                rng.setstate(state)
                grads = train.backward_propagation(x, y, *weights)
                weights = tuple(w - train.LEARNING_RATE * g for w, g in zip(weights, grads))
                train.backward_task()
                for name, w in zip(store.SHAPES, weights):
                    raw = (self.root / name).read_bytes()
                    self.assertNotRegex(raw, rb"[+-][+-]")
                    self.assertTrue(store.decode(name, raw).tobytes() == w.tobytes(), (step, name))

    def test_interleaved_writers(self):
        # One sign changes the file offset by one byte for all following rows.
        path = self.root / "race.txt"
        with path.open("wb") as a, path.open("wb") as b:
            def row(stream, value):
                np.savetxt(stream, [[value]], newline="\r\n")
                stream.flush()
            row(a, 1.)
            row(b, -1.)
            for value in (-0.5, 7., -2.):
                row(a, value)
                row(b, value)
        raw = path.read_bytes()
        self.assertIn(b"\r--5.", raw)
        self.assertIn(b"\r77.", raw)
        with self.assertRaisesRegex(ValueError, "换行"):
            store.decode("b1.txt", raw)

    def test_float64(self):
        f = np.finfo(float)
        w = -np.ones((16, 784))
        w[0, :8] = [0., -0., f.smallest_subnormal, -f.smallest_subnormal,
                    f.max, -f.max, 1.33, -1e-200]
        for _ in range(20):
            raw = store.encode("w1.txt", w)
            self.assertNotRegex(raw, rb"[+-][+-]")
            self.assertTrue(store.decode("w1.txt", raw).tobytes() == w.tobytes())
        data = b"+2.5\n-1e-10\n" + b"0\n"*8
        self.assertEqual(store.decode("b3.txt", data)[1, 0], -1e-10)

    def test_invalid(self):
        for v in (b"--1", b"+-1", b"NaN", b"-inf", b"1e999", b"1#2", b"1 2"):
            with self.assertRaisesRegex(ValueError, "b3.txt"):
                store.decode("b3.txt", v + b"\n" + b"0\n"*9)
        with self.assertRaisesRegex(ValueError, "形状"):
            store.decode("b3.txt", b"1\n")
        weights = store.load_model()
        weights[-1][0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            store.save_model(weights)
        self.assertTrue(np.isfinite(store.load_model()[-1]).all())

    def test_recovery(self):
        weights = store.load_model()
        expected = tuple(w + 1 for w in weights)
        real_write = store.atomic_write

        def interrupt(path, data):
            if path.name == "w2.txt":
                raise KeyboardInterrupt
            real_write(path, data)

        with patch.object(store, "atomic_write", interrupt), self.assertRaises(KeyboardInterrupt):
            store.save_model(expected)
        with self.assertWarns(UserWarning):
            restored = store.load_model()
        for w, ref in zip(restored, expected):
            np.testing.assert_array_equal(w, ref)
        (self.root / ".current.zip").write_bytes(b"truncated")
        with self.assertWarns(UserWarning):
            restored = store.load_model()
        for w, ref in zip(restored, weights):
            np.testing.assert_array_equal(w, ref)

    def test_lock(self):
        with store.training_lock():
            with self.assertRaisesRegex(OSError, "锁定"):
                train.backward_task()
        with store.training_lock():
            pass

    def test_process_contention(self):
        import subprocess
        import sys
        script = """
import sys
from pathlib import Path
import model_store as store
store.MODEL = Path(sys.argv[1])
try:
    with store.training_lock():
        print('acquired')
except OSError:
    print('blocked')
"""
        with store.training_lock():
            output = subprocess.check_output([sys.executable, "-c", script, str(self.root)])
        self.assertEqual(output.strip(), b"blocked")

    def test_numeric_failure(self):
        before = store.load_model()
        with patch.object(train, "backward_propagation", return_value=tuple(
                np.full_like(w, np.inf) for w in before)):
            with self.assertRaisesRegex(ValueError, "Infinity"):
                train.backward_task()
        for old, new in zip(before, store.load_model()):
            np.testing.assert_array_equal(old, new)
        with contextlib.redirect_stdout(io.StringIO()):
            train.backward_task()

    @unittest.skipUnless(store.os.name == "nt", "Windows sharing semantics")
    def test_windows_temporary_lock(self):
        import threading
        path = self.root / "w1.txt"
        with path.open("rb") as reader:
            timer = threading.Timer(0.12, reader.close)
            timer.start()
            try:
                store.atomic_write(path, b"replacement")
            finally:
                timer.join()
        self.assertEqual(path.read_bytes(), b"replacement")

    @unittest.skipUnless(store.os.name == "nt", "Windows sharing semantics")
    def test_windows_persistent_lock(self):
        initial = store.load_model()
        updated = tuple(w + 1 for w in initial)
        with (self.root / "w1.txt").open("rb"), patch.object(store.time, "sleep"):
            with self.assertWarnsRegex(UserWarning, "TXT"):
                store.save_model(updated)
                recovered = store.load_model()
            for a, b in zip(updated, recovered):
                np.testing.assert_array_equal(a, b)
        with self.assertWarns(UserWarning):
            store.load_model()
        for name, w in zip(store.SHAPES, updated):
            np.testing.assert_array_equal(store.decode(name, (self.root / name).read_bytes()), w)
        with (self.root / ".current.zip").open("rb"), patch.object(store.time, "sleep"):
            with self.assertRaises(PermissionError):
                store.save_model(initial)
        for a, b in zip(store.load_model(), updated):
            np.testing.assert_array_equal(a, b)

    def test_accuracy_interval(self):
        accuracy = train.accuracy
        shutil.copytree(accuracy.ROOT / "images", self.root / "images")
        weights = store.load_model()
        with patch.object(accuracy, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(train, "backward_task", side_effect=[weights]*201 + [KeyboardInterrupt]), patch.object(train.time, "sleep"):
                train.run_training()
            reports = sorted((self.root / "accuracy_reports").glob("*.txt"))
            self.assertEqual(len(reports), 2)
            for group, report in enumerate(reports, 1):
                lines = report.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 11)
                self.assertIn(f"group{group:03d}_step{100*group}_", report.name)
                self.assertIn(f"第 {group} 个 100", lines[-1])
            self.assertEqual(len(accuracy.evaluate().read_text(encoding="utf-8").splitlines()), 11)

    def test_balanced_learning(self):
        from forward_propagation import forward_propagation
        rng = np.random.RandomState(0)
        weights = tuple(rng.randn(*shape) * .1 if name.startswith("w")
                        else np.zeros(shape) for name, shape in store.SHAPES.items())
        with patch.object(train, "random", random.Random(42)):
            for _ in range(400):
                x, y = train.sample_batch()
                np.testing.assert_array_equal(y, np.eye(10))
                grads = train.backward_propagation(x, y, *weights)
                weights = tuple(w - train.LEARNING_RATE * g for w, g in zip(weights, grads))
        paths = sorted(train.IMAGE_ROOT.glob("*/*.jpg"))
        labels = np.array([int(p.parent.name) for p in paths])
        x = np.column_stack([train.image_reader(i, p.name).ravel()
                             for i, p in zip(labels, paths)]) / 255.
        predictions = forward_propagation(x, *weights).argmax(axis=0)
        self.assertGreaterEqual(len(set(predictions)), 8)
        self.assertGreater(np.mean(predictions == labels), .6)

    def test_uniform_prediction_warning(self):
        accuracy = train.accuracy
        shutil.copytree(accuracy.ROOT / "images", self.root / "images")
        with patch.object(accuracy, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            weights = tuple(np.zeros(shape) for shape in store.SHAPES.values())
            lines = accuracy.evaluate(weights=weights).read_text(encoding="utf8").splitlines()
        self.assertEqual(len(lines), 11)
        self.assertIn("全部预测为 0", lines[-1])
        self.assertIn("10%", lines[-1])
