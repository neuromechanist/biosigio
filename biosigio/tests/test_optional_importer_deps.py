"""The importer-only packages are extras, and the exporters never need them.

wfdb (the `wfdb` extra) and pyxdf (the `xdf` extra) are imported only by their
importers. These tests run each case in a fresh interpreter with the package
made unimportable (``sys.modules[name] = None`` makes Python's own import
machinery raise ImportError), so nothing imported earlier in the pytest process
can leak in, and the code under test runs its real import and its real
try/except.

The CI job `core-plus-zarr` also runs this file in an environment that installs
only the core and the `zarr` extra, where wfdb and pyxdf are absent for real.
"""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
IMPORTER_ONLY = ("wfdb", "pyxdf")


def _run_without(modules: tuple[str, ...], code: str, *args: str) -> subprocess.CompletedProcess:
    blocker = "import sys\n" + "".join(f"sys.modules[{m!r}] = None\n" for m in modules)
    return subprocess.run(
        [sys.executable, "-c", blocker + code, *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


# Matches on our own install hint ("uv sync --extra <name>"), not on the package
# name: Python's own message for a halted import already names the package, so
# a match on it would pass even if the importer's try/except were deleted.
_LOAD_EXPECTING_IMPORT_ERROR = """
from biosigio import Recording

try:
    Recording.from_file(sys.argv[1])
except ImportError as e:
    print(str(e))
else:
    raise SystemExit("no ImportError")
"""


@pytest.mark.parametrize(
    ("module", "example", "extra"),
    [
        ("wfdb", "100.hea", "wfdb"),
        ("pyxdf", "test.xdf", "xdf"),
    ],
)
def test_importer_names_its_extra_when_package_is_absent(module, example, extra):
    done = _run_without((module,), _LOAD_EXPECTING_IMPORT_ERROR, str(EXAMPLES / example))
    assert done.returncode == 0, done.stdout + done.stderr
    message = done.stdout.strip()
    assert f"uv sync --extra {extra}" in message
    assert f"biosigio[{extra}]" in message


_EXPORT_ZARR = """
import biosigio
from biosigio import Recording

source, store = sys.argv[1], sys.argv[2]
rec = Recording.from_file(source)
rec.to_zarr(store)
back = Recording.from_file(store)
assert list(back.signals.columns) == list(rec.signals.columns), (
    list(back.signals.columns),
    list(rec.signals.columns),
)
assert len(back.signals) > 0
loaded = sorted(m for m in ("wfdb", "pyxdf") if sys.modules.get(m) is not None)
assert not loaded, loaded
print("ok", len(back.signals.columns))
"""


def test_zarr_export_needs_no_importer_only_package(tmp_path):
    pytest.importorskip("zarr", reason="needs the 'zarr' extra")
    store = tmp_path / "one_minute.zarr"
    done = _run_without(
        IMPORTER_ONLY,
        _EXPORT_ZARR,
        str(EXAMPLES / "one_minute" / "edf" / "one_minute.edf"),
        str(store),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.startswith("ok ")
    assert (store / "zarr.json").is_file()


# Imports every module of the package except the tests, so a module-level import
# of wfdb or pyxdf anywhere fails here, not only in a hand-picked list. A module
# whose import needs some other extra that this environment lacks (mne, neo,
# pyarrow, h5py in the core-plus-zarr CI job) is reported and passed over; a
# module whose import needs wfdb or pyxdf is a failure.
_IMPORT_EVERY_MODULE = """
import importlib
import pkgutil

import biosigio

blocked = {"wfdb", "pyxdf"}
needs_blocked, needs_other, imported = [], [], 0
for info in pkgutil.walk_packages(biosigio.__path__, "biosigio."):
    if info.name == "biosigio.tests" or info.name.startswith("biosigio.tests."):
        continue
    try:
        importlib.import_module(info.name)
    except ImportError as e:
        root = (e.name or "").split(".")[0]
        if root in blocked or any(b in str(e) for b in blocked):
            needs_blocked.append(f"{info.name}: {e}")
        else:
            needs_other.append(f"{info.name}: {e}")
    else:
        imported += 1
assert not needs_blocked, needs_blocked
for name in (
    "biosigio.exporters.edf",
    "biosigio.exporters.zarr",
    "biosigio.exporters.zarr_stream",
    "biosigio.importers.wfdb",
    "biosigio.importers.xdf",
):
    assert name in sys.modules, name
for line in needs_other:
    print("other extra:", line)
print("ok", imported)
"""


def test_every_module_imports_without_importer_only_packages():
    done = _run_without(IMPORTER_ONLY, _IMPORT_EVERY_MODULE)
    assert done.returncode == 0, done.stdout + done.stderr
    last = done.stdout.strip().splitlines()[-1]
    assert last.startswith("ok "), done.stdout


def test_summarize_xdf_needs_no_pyxdf():
    """``summarize_xdf`` parses the chunks itself, so the docs promise it works without the extra."""
    done = _run_without(
        ("pyxdf",),
        "from biosigio.importers.xdf import summarize_xdf\n"
        "summary = summarize_xdf(sys.argv[1])\n"
        "assert summary.streams, summary\n"
        "print('ok', len(summary.streams))\n",
        str(EXAMPLES / "test.xdf"),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.startswith("ok ")
