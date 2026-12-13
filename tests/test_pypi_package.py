"""Packaging, CLI entry point, and wheel/sdist hygiene tests for PyPI release."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

import xlstm_metal

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_version_alignment_between_pyproject_and_package():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m_name = re.search(r'^name\s*=\s*"([^"]+)"', pyproject, re.M)
    m_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    assert m_name and m_name.group(1) == "xlstm-metal"
    assert m_ver and m_ver.group(1) == xlstm_metal.__version__


def test_cli_entry_points_help_and_version():
    # Unified CLI
    ver = subprocess.run(
        [sys.executable, "-c", "from xlstm_metal.cli import main; main(['--version'])"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ver.stdout.strip() == f"xlstm-metal {xlstm_metal.__version__}"

    for subcmd in (["--help"], ["generate", "--help"], ["serve", "--help"]):
        proc = subprocess.run(
            [sys.executable, "-c", f"from xlstm_metal.cli import main; main({subcmd!r})"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip()

    # Root wrappers still match
    g_help = subprocess.run([sys.executable, "generate.py", "--help"], capture_output=True, text=True, check=True)
    assert "--repetition-penalty" in g_help.stdout
    s_help = subprocess.run([sys.executable, "serve.py", "--help"], capture_output=True, text=True, check=True)
    assert "--max-tokens-cap" in s_help.stdout


def test_build_wheel_and_sdist_contents_and_hygiene(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not installed")

    out_dir = tmp_path / "dist"
    subprocess.run(
        [uv, "build", "--out-dir", str(out_dir)],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(out_dir.glob("*.whl"))
    sdists = list(out_dir.glob("*.tar.gz"))
    assert len(wheels) == 1 and len(sdists) == 1

    forbidden = re.compile(r"(^|/)\.env($|\.)|xlstm_7b_model|__pycache__|\.pyc$|(^|/)tests/")
    with zipfile.ZipFile(wheels[0]) as zf:
        whl_names = zf.namelist()
    assert not [p for p in whl_names if forbidden.search(p)]
    for req in (
        "xlstm_metal/__init__.py",
        "xlstm_metal/cli.py",
        "xlstm_metal/mlx_jit/server.py",
        "xlstm_metal/mlx_jit/blocks/rms_norm/rmsnorm.py",
        "xlstm_metal/mlx_jit/utils/safetensors_mmap.py",
        "xlstm_metal/torch_native/blocks/rms_norm/rms_norm_extension.mm",
        "xlstm_metal/torch_native/blocks/rms_norm/rms_norm_kernel.metal",
    ):
        assert req in whl_names, f"Missing {req} from wheel"

    with tarfile.open(sdists[0], "r:gz") as tf:
        sdist_names = tf.getnames()
    assert not [p for p in sdist_names if forbidden.search(p)]
