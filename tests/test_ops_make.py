import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
OPS_DIR = REPO_ROOT / "idisc" / "models" / "ops"


def _find_bash() -> str:
    bash = shutil.which("bash")
    if bash:
        return bash
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if git_bash.exists():
        return str(git_bash)
    pytest.skip("bash executable not available")


@pytest.mark.parametrize(
    ("virtual_env", "conda_prefix", "expected_args"),
    [
        ("", "", ["setup.py", "build", "install"]),
        (
            "",
            "/opt/conda/envs/idisc",
            ["setup.py", "build", "install", "--prefix", "/opt/conda/envs/idisc"],
        ),
        (
            "/tmp/my venv",
            "",
            ["setup.py", "build", "install", "--prefix", "/tmp/my venv"],
        ),
    ],
)
def test_make_sh_handles_env_prefix(
    tmp_path: Path,
    virtual_env: str,
    conda_prefix: str,
    expected_args: list[str],
):
    """make.sh should use VIRTUAL_ENV, fall back to CONDA_PREFIX, or omit --prefix."""
    bash = _find_bash()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "python_args.txt"
    stub_python = bin_dir / "python"
    stub_python.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > "{args_file.as_posix()}"\n',
        encoding="utf-8",
        newline="\n",
    )
    stub_python.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if virtual_env:
        env["VIRTUAL_ENV"] = virtual_env
    else:
        env.pop("VIRTUAL_ENV", None)
    if conda_prefix:
        env["CONDA_PREFIX"] = conda_prefix
    else:
        env.pop("CONDA_PREFIX", None)

    result = subprocess.run(
        [bash, "./make.sh"],
        cwd=str(OPS_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    recorded = args_file.read_text(encoding="utf-8").splitlines()
    assert recorded == expected_args
