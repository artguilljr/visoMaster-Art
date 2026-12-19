"""CPU-only checks of trace data and the actual instrumented inference method."""
import ast
import contextlib
import importlib.util
import os
from pathlib import Path
import tempfile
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
        for enabled in (False, True):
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
                    "performance_trace": tracer,
                    "platform_support": types.SimpleNamespace(blocking_stream_sync=lambda: calls.append("pre")),
                }
                exec(code, namespace)
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "inference error"):
                        namespace["run_ort_with_iobinding"](worker, session, binding)
                else:
                    namespace["run_ort_with_iobinding"](worker, session, binding)
                expected = ["pre", ("gate", True), "lock", "infer"]
                if not fail:
                    expected.append("post")
                self.assertEqual(calls, expected + ["lock_release", "gate_release"])
            if enabled:
                self.assertEqual([r[6] for r in tracer._events[:6]], [
                    "lock_lookup", "pre_sync", "gate_wait", "session_wait", "inference", "post_sync"
                ])
                self.assertEqual(tracer._events[-1][-1], "error")
            else:
                self.assertEqual(tracer._events, [])

    def test_event_limit(self):
        tracer = self.load(True)
        tracer.MAX_EVENTS = 2
        tracer._append([1, 2, 3])
        tracer._append([4])
        self.assertEqual(tracer._events, [1, 2])
        self.assertEqual(tracer._dropped, 2)


if __name__ == "__main__":
    unittest.main()
