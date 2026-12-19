"""CPU-only checks of trace data and the actual instrumented inference method."""
import ast
import contextlib
import importlib.util
import os
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


class TraceTests(unittest.TestCase):
    def load(self, enabled):
        source = ROOT / "app/processors/utils/performance_trace.py"
        spec = importlib.util.spec_from_file_location("perf_under_test", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"VISOMASTER_PROFILE_DIR": "test-output" if enabled else ""}):
            with patch("atexit.register"):
                spec.loader.exec_module(module)
        return module

    def test_disabled(self):
        tracer = self.load(False)
        fn = lambda self: 42
        self.assertIs(tracer.profile_scope("frame")(fn), fn)
        self.assertIsNone(tracer.start_ort({}, object()))

    def test_nested_scopes_and_csv(self):
        tracer = self.load(True)

        class Worker:
            frame_number = 7

            @tracer.profile_scope("expression_restoration")
            def expression(self):
                session = object()
                trace = tracer.start_ort({"motion": session}, session)
                trace.mark("inference")
                trace.finish(True)
                return 42

            @tracer.profile_scope("frame", frame_attribute=True)
            def frame(self):
                return self.expression()

        self.assertEqual(Worker().frame(), 42)
        inner, expression, outer = tracer._events
        self.assertEqual(inner[1:3], (7, "expression_restoration"))
        self.assertEqual(inner[3], expression[3])
        self.assertEqual(expression[4], outer[3])
        self.assertEqual(inner[5:7], ("motion", "inference"))
        self.assertTrue(all(row[8] >= 0 for row in tracer._events))
        self.assertEqual(tracer._context(), ("", "", "", ""))
        with tempfile.TemporaryDirectory() as directory:
            tracer.OUTPUT = directory
            tracer._save()
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 1)

    def test_inference_order_and_exceptions(self):
        tree = ast.parse((ROOT / "app/processors/workers/function_worker.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FunctionWorker")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run_ort_with_iobinding")
        code = compile(ast.Module(body=[method], type_ignores=[]), "<inference method>", "exec")
        for enabled, session_first in ((False, False), (True, False), (False, True), (True, True)):
            tracer = self.load(enabled)
            for fail in (False, True):
                calls = []

                @contextlib.contextmanager
                def gate(exclusive):
                    calls.append(("gate", exclusive))
                    try:
                        yield
                    finally:
                        calls.append("gate_release")

                @contextlib.contextmanager
                def lock():
                    calls.append("lock")
                    try:
                        yield
                    finally:
                        calls.append("lock_release")

                def infer(_binding):
                    calls.append("infer")
                    if fail:
                        raise RuntimeError("inference error")

                session = types.SimpleNamespace(run_with_iobinding=infer)
                binding = types.SimpleNamespace(synchronize_outputs=lambda: calls.append("post"))
                worker = types.SimpleNamespace(
                    mp=types.SimpleNamespace(models={"GFPGANv1.4": session}, device_type="cuda"),
                    _get_session_lock=lambda _: lock(),
                    _ort_inference_gate=gate,
                )
                namespace = {
                    "Any": object,
                    "ExitStack": contextlib.ExitStack,
                    "SESSION_FIRST": session_first,
                    "performance_trace": tracer,
                    "platform_support": types.SimpleNamespace(blocking_stream_sync=lambda: calls.append("pre")),
                }
                exec(code, namespace)
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "inference error"):
                        namespace["run_ort_with_iobinding"](worker, session, binding)
                else:
                    namespace["run_ort_with_iobinding"](worker, session, binding)
                expected = (
                    ["pre", "lock", ("gate", True), "infer"] if session_first
                    else ["pre", ("gate", True), "lock", "infer"]
                )
                if not fail:
                    expected.append("post")
                release = ["gate_release", "lock_release"] if session_first else ["lock_release", "gate_release"]
                self.assertEqual(calls, expected + release)
            if enabled:
                waits = ["session_wait", "gate_wait"] if session_first else ["gate_wait", "session_wait"]
                self.assertEqual([r[6] for r in tracer._events[:6]], [
                    "lock_lookup", "pre_sync", *waits, "inference", "post_sync"
                ])
                self.assertEqual(tracer._events[-1][-1], "error")
            else:
                self.assertEqual(tracer._events, [])

    def test_session_queue_does_not_hold_gate(self):
        # A deterministic three-thread regression of the actual gate method.
        # While a warp holds its session, another warp queues behind it, then
        # GFPGAN requests exclusive access. Only the old ordering lets the
        # queued warp hold a reader slot and delay GFPGAN.
        tree = ast.parse((ROOT / "app/processors/workers/function_worker.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FunctionWorker")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("_ort_inference_gate", "run_ort_with_iobinding")]
        code = compile(ast.Module(body=methods, type_ignores=[]), "<real scheduling methods>", "exec")
        for session_first in (False, True):
            with self.subTest(session_first=session_first):
                first_entered = threading.Event()
                release_first = threading.Event()
                second_queued = threading.Event()
                order = []
                errors = []
                active = 0
                exclusive_active = False
                state = threading.Lock()

                class ObservedLock:
                    def __init__(self):
                        self.lock = threading.RLock()

                    def __enter__(self):
                        if threading.current_thread().name == "second":
                            second_queued.set()
                        return self.lock.__enter__()

                    def __exit__(self, *args):
                        return self.lock.__exit__(*args)

                def infer(binding):
                    nonlocal active, exclusive_active
                    name = threading.current_thread().name
                    with state:
                        if exclusive_active or (name == "writer" and active) or active:
                            raise AssertionError("same-session or exclusive overlap")
                        active += 1
                        exclusive_active = name == "writer"
                        order.append(name)
                    if name == "first":
                        first_entered.set()
                        if not release_first.wait(5):
                            raise AssertionError("first inference timed out")
                    # The active marker is cleared only by output synchronization,
                    # so the regression also checks that locks cover post-sync.

                def post():
                    nonlocal active, exclusive_active
                    with state:
                        active -= 1
                        exclusive_active = False

                warp = types.SimpleNamespace(run_with_iobinding=infer)
                writer = types.SimpleNamespace(run_with_iobinding=infer)
                warp_lock = ObservedLock()
                writer_lock = threading.RLock()
                worker = types.SimpleNamespace(
                    mp=types.SimpleNamespace(
                        models={"LivePortraitWarpingSpade": warp, "GFPGANv1.4": writer},
                        device_type="cpu",
                    ),
                    _get_session_lock=lambda session: warp_lock if session is warp else writer_lock,
                    _ort_gate_condition=threading.Condition(),
                    _ort_gate_readers=0,
                    _ort_gate_writer_active=False,
                    _ort_gate_writers_waiting=0,
                )
                namespace = {
                    "Any": object, "Iterator": __import__("typing").Iterator,
                    "contextmanager": contextlib.contextmanager, "ExitStack": contextlib.ExitStack,
                    "SESSION_FIRST": session_first, "performance_trace": self.load(False),
                }
                exec(code, namespace)
                worker._ort_inference_gate = types.MethodType(namespace["_ort_inference_gate"], worker)
                run = types.MethodType(namespace["run_ort_with_iobinding"], worker)
                binding = types.SimpleNamespace(synchronize_outputs=post)

                def target(session):
                    try:
                        run(session, binding)
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=target, args=(session,), name=name, daemon=True)
                           for name, session in (("first", warp), ("second", warp), ("writer", writer))]
                try:
                    threads[0].start()
                    self.assertTrue(first_entered.wait(2))
                    threads[1].start()
                    self.assertTrue(second_queued.wait(2))
                    with worker._ort_gate_condition:
                        self.assertEqual(worker._ort_gate_readers, 1 if session_first else 2)
                    threads[2].start()
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        with worker._ort_gate_condition:
                            if worker._ort_gate_writers_waiting == 1:
                                break
                        time.sleep(0.001)
                    else:
                        self.fail("exclusive writer did not queue")
                finally:
                    release_first.set()
                    for thread in threads:
                        if thread.ident is not None:
                            thread.join(5)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                self.assertFalse(errors, repr(errors))
                self.assertEqual(order, ["first", "writer", "second"] if session_first
                                 else ["first", "second", "writer"])
                self.assertEqual(active, 0)
                self.assertEqual(worker._ort_gate_readers, 0)
                self.assertFalse(worker._ort_gate_writer_active)
                self.assertEqual(worker._ort_gate_writers_waiting, 0)

    def test_event_limit(self):
        tracer = self.load(True)
        tracer.MAX_EVENTS = 2
        tracer._append([1, 2, 3])
        tracer._append([4])
        self.assertEqual(tracer._events, [1, 2])
        self.assertEqual(tracer._dropped, 2)


if __name__ == "__main__":
    unittest.main()
