"""Sync Python modes, core lens/pipeline modules, and .vplens.json profiles into web/py/ for static hosting."""

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
WEB_PY = Path(__file__).resolve().parent / "py"


def sync() -> dict:
    if WEB_PY.exists():
        shutil.rmtree(WEB_PY)
    WEB_PY.mkdir(parents=True, exist_ok=True)

    manifest = {
        "modes": [],
        "core_files": [],
        "lens_profiles": [],
    }

    # 1. Copy utils.py and compositor.py
    for top_file in ("utils.py", "compositor.py"):
        src = ROOT / top_file
        if src.exists():
            shutil.copy2(src, WEB_PY / top_file)
            manifest["core_files"].append(top_file)

    # 2. Copy modes/*.py
    modes_dst = WEB_PY / "modes"
    modes_dst.mkdir(exist_ok=True)
    for py_file in sorted((ROOT / "modes").glob("*.py")):
        shutil.copy2(py_file, modes_dst / py_file.name)
        if py_file.name != "__init__.py":
            manifest["modes"].append(f"modes/{py_file.name}")

    # 3. Copy core/__init__.py, core/pipeline.py, core/patchbay.py, and core/lens/*.py
    core_dst = WEB_PY / "core"
    core_dst.mkdir(exist_ok=True)
    for rel in ("core/__init__.py", "core/pipeline.py", "core/patchbay.py"):
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, WEB_PY / rel)
            manifest["core_files"].append(rel)

    lens_dst = core_dst / "lens"
    lens_dst.mkdir(exist_ok=True)
    for py_file in sorted((ROOT / "core" / "lens").glob("*.py")):
        shutil.copy2(py_file, lens_dst / py_file.name)
        manifest["core_files"].append(f"core/lens/{py_file.name}")

    # 4. Copy lens_profiles/*.vplens.json
    prof_src = ROOT / "lens_profiles"
    prof_dst = WEB_PY / "lens_profiles"
    prof_dst.mkdir(exist_ok=True)
    if prof_src.exists():
        for jf in sorted(prof_src.glob("*.vplens.json")):
            shutil.copy2(jf, prof_dst / jf.name)
            manifest["lens_profiles"].append(f"lens_profiles/{jf.name}")

    (WEB_PY / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = sync()
    print(
        f"Synced web/py/: {len(m['modes'])} modes, "
        f"{len(m['core_files'])} core files, "
        f"{len(m['lens_profiles'])} lens profiles."
    )
