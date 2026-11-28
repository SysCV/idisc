import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

STUB_SITECUSTOMIZE = """\
import importlib.abc
import importlib.util
import sys
import types

STUB_ROOTS = {
    "numpy",
    "torch",
    "torchvision",
    "timm",
    "cv2",
    "PIL",
    "einops",
    "MultiScaleDeformableAttention",
}


class _StubType(type):
    def __getattr__(cls, name):
        return _make_stub(f"{cls.__name__}.{name}")


class _Stub(metaclass=_StubType):
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Stub()

    def __getitem__(self, item):
        return _Stub()

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False

    def __mro_entries__(self, bases):
        return (_Stub,)


def _make_stub(name):
    class _NamedStub(_Stub):
        pass

    _NamedStub.__name__ = name
    return _NamedStub


class _StubModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        full_name = f"{self.__name__}.{name}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        return _make_stub(full_name)

    def __call__(self, *args, **kwargs):
        return _Stub()


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root not in STUB_ROOTS:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _StubFinder())
"""


@pytest.mark.parametrize("script_name", ["test.py", "train.py"])
@pytest.mark.parametrize("cwd_rel", [".", "scripts"])
def test_script_imports_idisc_without_pythonpath(
    tmp_path: Path, script_name: str, cwd_rel: str
):
    """Running scripts directly should find idisc without PYTHONPATH set."""
    stub_root = tmp_path / "stub_site"
    stub_root.mkdir()
    (stub_root / "sitecustomize.py").write_text(STUB_SITECUSTOMIZE, encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_root)

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
        cwd=str(REPO_ROOT / cwd_rel),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
