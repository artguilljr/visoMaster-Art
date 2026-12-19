"""CPU-only validation of opt-in WarpSpade replica routing and loader changes."""
import ast
import os
import importlib.util
from pathlib import Path
import threading
import types
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "warp_replica", ROOT / "app/processors/utils/warp_replica.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
GIB = 1024 ** 3


class ReplicaTests(unittest.TestCase):
    def test_saved_setting_and_override(self):
        self.assertEqual(mod.requested_sessions({}), 1)
        self.assertEqual(mod.requested_sessions({mod.WARP_CONTROL: mod.PERFORMANCE}), 2)
        self.assertEqual(mod.requested_sessions({mod.WARP_CONTROL: mod.PERFORMANCE}, "1"), 1)
        self.assertEqual(mod.requested_sessions({}, "2"), 2)

    def test_unified_memory_guard(self):
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        self.free = 5 * GIB
        self.assertIs(router.select(self.primary, self.models, lambda: self.free,
                                    self.load, self.discard, minimum_before=6,
                                    minimum_after=4), self.primary)
        self.assertEqual(self.loads, 0)

    def setUp(self):
        self.primary = object()
        self.replica = object()
        self.models = {mod.WARP_MODEL: self.primary}
        self.loads = 0
        self.discards = 0
        self.free = 6 * GIB

    def load(self):
        self.loads += 1
        self.models[mod.WARP_REPLICA] = self.replica
        return self.replica

    def discard(self):
        self.discards += 1
        self.models.pop(mod.WARP_REPLICA, None)

    def select(self, router):
        return router.select(
            self.primary, self.models, lambda: self.free, self.load, self.discard
        )

    def test_disabled_and_not_warmed(self):
        for enabled in (False, True):
            self.assertIs(self.select(mod.WarpReplicaRouter(enabled)), self.primary)
        self.assertEqual(self.loads, 0)

    def test_two_sessions_alternate_and_load_once(self):
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        self.assertEqual([self.select(router) for _ in range(6)], [self.replica, self.primary] * 3)
        self.assertEqual(self.loads, 1)
        self.discard()
        router.reset()
        self.assertIs(self.select(router), self.primary)
        router.ready = True
        self.assertIs(self.select(router), self.replica)
        self.assertEqual(self.loads, 2)

    def test_insufficient_memory(self):
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        self.free = 3 * GIB
        self.assertIs(self.select(router), self.primary)
        self.assertEqual(self.loads, 0)
        self.free = 6 * GIB
        self.assertIs(self.select(router), self.primary)  # one attempt per warm-up

    def test_post_load_memory_guard(self):
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        def load():
            result = self.load()
            self.free = GIB
            return result
        selected = router.select(self.primary, self.models, lambda: self.free, load, self.discard)
        self.assertIs(selected, self.primary)
        self.assertNotIn(mod.WARP_REPLICA, self.models)
        self.assertEqual(self.discards, 1)

    def test_failed_creation_preserves_primary(self):
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        def load():
            raise RuntimeError("load failed")
        selected = router.select(self.primary, self.models, lambda: self.free, load, self.discard)
        self.assertIs(selected, self.primary)
        self.assertIs(self.models[mod.WARP_MODEL], self.primary)
        self.assertNotIn(mod.WARP_REPLICA, self.models)

    def test_primary_unload_removes_replica_and_resets_router(self):
        tree = ast.parse((ROOT / "app/processors/models_processor.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelsProcessor")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "unload_model")
        namespace = {
            "WARP_MODEL": mod.WARP_MODEL, "WARP_REPLICA": mod.WARP_REPLICA,
            "gc": types.SimpleNamespace(collect=lambda: None),
            "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<real unload>", "exec"), namespace)
        self.load()
        router = mod.WarpReplicaRouter(True)
        router.ready = True
        router.attempted = True
        mgr = types.SimpleNamespace(
            force_unload_in_progress=True, model_lock=threading.RLock(),
            models=self.models, warp_replica=router,
        )
        namespace["unload_model"](mgr, mod.WARP_MODEL)
        self.assertIsNone(mgr.models[mod.WARP_MODEL])
        self.assertNotIn(mod.WARP_REPLICA, mgr.models)
        self.assertFalse(router.ready)
        self.assertFalse(router.attempted)

    def test_real_loader_preserves_primary_and_cache_configuration(self):
        source = ROOT / "app/processors/models_processor.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelsProcessor")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_model")
        constructors = []
        providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        class Session:
            def get_providers(self):
                return providers
        primary = Session()
        def constructor(path, sess_options, providers):
            constructors.append((path, providers))
            return Session()
        runtime = types.SimpleNamespace(
            SessionOptions=types.SimpleNamespace, InferenceSession=constructor
        )
        namespace = {
            "Any": object, "WARP_MODEL": mod.WARP_MODEL, "WARP_REPLICA": mod.WARP_REPLICA,
            "os": os, "onnxruntime": runtime, "fp16_safe_models_list": {mod.WARP_MODEL},
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<real loader>", "exec"), namespace)
        mgr = types.SimpleNamespace(
            model_lock=threading.RLock(), provider_name="TensorRT-Engine",
            _warp_replica_provider=lambda: "TensorrtExecutionProvider",
            models={mod.WARP_MODEL: primary},
            models_path={mod.WARP_MODEL: "warp.onnx"},
            _ensure_trt_ready_onnx=lambda name, path: path,
            trt_ep_options={"trt_engine_cache_enable": True, "trt_dump_ep_context_model": True},
            _check_tensorrt_cache_state=lambda name, path: "EXPLICIT",
            providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        load = namespace["load_model"]
        replica = load(mgr, mod.WARP_MODEL, _warp_replica=True)
        self.assertIsNot(replica, primary)
        self.assertIs(mgr.models[mod.WARP_MODEL], primary)
        self.assertIs(mgr.models[mod.WARP_REPLICA], replica)
        self.assertEqual(constructors[0][0], "warp.onnx")
        opts = constructors[0][1][0][1]
        self.assertEqual(opts["trt_engine_cache_prefix"], mod.WARP_MODEL)
        self.assertTrue(opts["trt_fp16_enable"])
        self.assertFalse(opts["trt_dump_ep_context_model"])
        self.assertTrue(mgr.trt_ep_options["trt_dump_ep_context_model"])
        self.assertIs(load(mgr, mod.WARP_MODEL), primary)
        mgr.models.pop(mod.WARP_REPLICA)
        mgr._check_tensorrt_cache_state = lambda name, path: None
        self.assertIsNone(load(mgr, mod.WARP_MODEL, _warp_replica=True))
        self.assertEqual(len(constructors), 1)

    def test_real_coreml_loader_without_trt_cache(self):
        source = ROOT / "app/processors/models_processor.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelsProcessor")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_model")
        constructors = []
        class Session:
            def get_providers(self):
                return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        primary = Session()
        def constructor(path, sess_options, providers):
            constructors.append((path, providers))
            return Session()
        namespace = {
            "Any": object, "WARP_MODEL": mod.WARP_MODEL, "WARP_REPLICA": mod.WARP_REPLICA,
            "onnxruntime": types.SimpleNamespace(SessionOptions=types.SimpleNamespace, InferenceSession=constructor),
            "fp16_safe_models_list": set(), "os": os,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<real loader>", "exec"), namespace)
        opts = {"ModelFormat": "MLProgram", "RequireStaticInputShapes": "1"}
        mgr = types.SimpleNamespace(
            model_lock=threading.RLock(), provider_name="CoreML",
            _warp_replica_provider=lambda: "CoreMLExecutionProvider",
            models={mod.WARP_MODEL: primary},
            models_path={mod.WARP_MODEL: "warp.onnx"},
            _ensure_trt_ready_onnx=lambda name, path: path,
            trt_ep_options={"trt_engine_cache_enable": True},
            _check_tensorrt_cache_state=lambda name, path: None,
            providers=[("CoreMLExecutionProvider", opts), "CPUExecutionProvider"],
        )
        replica = namespace["load_model"](mgr, mod.WARP_MODEL, _warp_replica=True)
        self.assertIsNotNone(replica)
        self.assertIsNot(replica, primary)
        self.assertIs(mgr.models[mod.WARP_MODEL], primary)
        self.assertIs(mgr.models[mod.WARP_REPLICA], replica)
        self.assertEqual(constructors, [("warp.onnx", mgr.providers)])


if __name__ == "__main__":
    unittest.main()
