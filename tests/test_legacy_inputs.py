"""Compatibility tests for saved 1.5.6 workflows passing video/audio."""
import importlib.util
import pathlib
import sys
import types
import unittest


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()


class _IO:
    ComfyNode = object
    NodeOutput = _Dummy()

    @staticmethod
    def Schema(*args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()


def _load_module():
    def register(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
        return module

    register(
        "torch",
        nn=types.SimpleNamespace(
            functional=types.SimpleNamespace(interpolate=lambda *a, **k: None)
        ),
        is_tensor=lambda value: False,
    )
    register("torch.nn")
    register("torch.nn.functional")
    register("node_helpers")
    register("nodes", MAX_RESOLUTION=16384)
    register("comfy_api")
    register("comfy_api.latest", ComfyExtension=object, io=_IO())

    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "ltx_lora_loader"
        / "pk_minimax_h3_combined.py"
    )
    spec = importlib.util.spec_from_file_location("pk_minimax_h3_combined", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LegacyInputCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()

    def _call_with_legacy(self, **legacy):
        def reached_core():
            raise RuntimeError("core reached")

        original = self.module._core
        self.module._core = reached_core
        try:
            with self.assertRaisesRegex(RuntimeError, "core reached"):
                self.module.PK_MiniMaxH3Combined.execute(
                    clip=None, prompt="", **legacy
                )
        finally:
            self.module._core = original

    def test_legacy_video_kwarg_is_accepted(self):
        self._call_with_legacy(video=object())

    def test_legacy_audio_kwarg_is_accepted(self):
        self._call_with_legacy(audio=object())


if __name__ == "__main__":
    unittest.main()
