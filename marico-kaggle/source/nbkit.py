"""Notebook-building helpers shared by build_notebooks.py."""
import json
import pathlib

import nbformat as nbf

CORE = pathlib.Path(__file__).parent / "core"
REL_PATH = "/kaggle/working/release/marico-core"

GPU_SETTINGS = "**Accelerator: GPU T4 x2 · Internet: On**"
CPU_SETTINGS = "**Accelerator: None (CPU) · Internet: On (pip only)**"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


def header_cell(user="<user>"):
    return code(f'''
# Cell 1 - header (kaggle_run_guide.md §2.2)
import os, sys, json, shutil, pathlib, time, subprocess, datetime, glob
USER = "{user}"                                   # your Kaggle username (only needed for API publishing)
IN, WORK = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
REL = WORK / "release" / "marico-core"            # cumulative core release (NB01+)
REPORTS = WORK / "reports"; REPORTS.mkdir(parents=True, exist_ok=True)
DRY_RUN = os.environ.get("MARICO_DRY_RUN") == "1" # local CPU dry-run only; never set on Kaggle
def mdtable(df, index=False):
    try:
        return df.to_markdown(index=index)
    except Exception:                                # tabulate not installed
        return "```\\n" + df.to_string(index=index) + "\\n```"
T0 = time.time(); STARTED = datetime.datetime.now().isoformat(timespec="seconds")
print(sorted(p.name for p in IN.iterdir()) if IN.exists() else "no /kaggle/input")

def find_input(marker, base=IN, max_depth=6, prefer=None):
    """Directory under /kaggle/input that directly contains `marker` (Kaggle mount layouts vary)."""
    hits = []
    if not pathlib.Path(base).exists():
        return None
    b = len(pathlib.Path(base).parts)
    for d, dirs, files in os.walk(base):
        if marker in files or marker in dirs:
            hits.append(pathlib.Path(d))
        if len(pathlib.Path(d).parts) - b >= max_depth:
            dirs[:] = []
    if prefer:
        hits.sort(key=lambda p: (not prefer(p), len(p.parts)))
    else:
        hits.sort(key=lambda p: len(p.parts))
    return hits[0] if hits else None
''')


def bootstrap_cell(prev, nxt, demo_mode_flag=False):
    demo = "DEMO_MODE" if demo_mode_flag else "False"
    return code(f'''
# Cell 2 - bootstrap: copy the previous marico-core release, check its version, put it on sys.path
PREV, NEXT = "{prev}", "{nxt}"                     # change per notebook (table in kaggle_run_guide.md §3)
def _core_dirs():
    out = []
    for d, dirs, files in os.walk(IN):
        if "VERSION.txt" in files and "marico_core" in dirs:
            out.append(pathlib.Path(d))
    return out
cands = _core_dirs()
assert cands, "marico-core not attached: Add Input -> Your datasets -> marico-core"
def _rank(p):
    v = (p / "VERSION.txt").read_text().strip()
    return (v != PREV, "release" in p.parts, len(p.parts))
src = sorted(cands, key=_rank)[0]
print("marico-core source:", src, "->", (src / "VERSION.txt").read_text().strip())
if REL.exists():
    shutil.rmtree(REL)
shutil.copytree(src, REL, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
_ver = (REL / "VERSION.txt").read_text().strip()
assert _ver == PREV or {demo}, f"wrong marico-core version attached: {{_ver}} (expected {{PREV}})"
sys.path.insert(0, str(REL))
shutil.copy(REL / "data/processed/marico.db", WORK / "marico_working.db")   # writable copy
import marico_core; print("marico_core", marico_core.__version__, "release", _ver)
''')


def mkdirs_cell(files):
    dirs = sorted({str(pathlib.PurePosixPath(f).parent) for f in files})
    return code("# create package folders for the files written below\n"
                f"for d in {json.dumps(dirs)}:\n    (REL / d).mkdir(parents=True, exist_ok=True)\nprint('ok')")


def writefile_cells(files):
    cells = []
    for f in files:
        src = (CORE / f).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {REL_PATH}/{f}\n{src}"))
    return cells


def release_cells(nxt_note, first=False, gpu=False, notebook=""):
    cells = []
    if gpu:
        cells.append(code(f'''
# GPU wall-clock -> reports/quota_log.csv (fill the quota ledger in kaggle_run_guide.md §5 from this)
import csv
_hours = (time.time() - T0) / 3600
_log = REPORTS / "quota_log.csv"
_new = not _log.exists()
with open(_log, "a", newline="") as f:
    w = csv.writer(f)
    if _new: w.writerow(["notebook", "started", "ended", "wall_hours", "accelerator"])
    w.writerow(["{notebook}", STARTED, datetime.datetime.now().isoformat(timespec="seconds"), round(_hours, 3),
                os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "") + " GPU"])
print(open(_log).read())
'''))
    cells.append(code('''
# Last cells - release (reports travel inside marico-core under docs/reports so NB08 can package them)
(REL / "docs/reports").mkdir(parents=True, exist_ok=True)
for f in list(REPORTS.glob("*.md")) + list(REPORTS.glob("*.csv")):
    if f.stat().st_size < 2_000_000:
        shutil.copy(f, REL / "docs/reports" / f.name)
for p in list(REL.rglob("__pycache__")) + list(REL.rglob(".pytest_cache")):
    shutil.rmtree(p, ignore_errors=True)
(REL / "VERSION.txt").write_text(NEXT + "\\n")
tot = sum(f.stat().st_size for f in REL.rglob("*") if f.is_file()) / 1e6
print(NEXT, f"{tot:.1f} MB"); assert tot < 1500
print("\\n".join(sorted(str(p.relative_to(REL)) for p in REL.iterdir())))
'''))
    verb = "create" if first else "version"
    cells.append(code(f'''
# Publish marico-core {{NEXT}} (kaggle_run_guide.md §2.3)
PUBLISH_WITH_API = False   # Method A: set True (needs Internet + KAGGLE_USERNAME / KAGGLE_KEY secrets attached)
if PUBLISH_WITH_API and not DRY_RUN:
    from kaggle_secrets import UserSecretsClient
    s = UserSecretsClient()
    os.environ["KAGGLE_USERNAME"] = s.get_secret("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = s.get_secret("KAGGLE_KEY")
    json.dump({{"title": "marico-core", "id": f"{{USER}}/marico-core", "licenses": [{{"name": "CC0-1.0"}}]}},
              open(REL / "dataset-metadata.json", "w"))
    cmd = {"['kaggle', 'datasets', 'create', '-p', str(REL), '-r', 'zip']" if first else
           "['kaggle', 'datasets', 'version', '-p', str(REL), '-r', 'zip', '-m', f'{NEXT}: " + nxt_note + "']"}
    print(subprocess.run(cmd, capture_output=True, text=True))
    (REL / "dataset-metadata.json").unlink()
else:
    print("Method B (manual): after this commit -> Output tab -> Download All -> unzip ->")
    print("  open release/marico-core/ -> Kaggle Datasets -> marico-core -> " +
          {"'New Dataset (title marico-core, Private)'" if first else "'New Version'"} +
          " -> drag in the CONTENTS of that folder ->", f"note '{{NEXT}}: {nxt_note}'")
'''))
    return cells


def notebook(cells, gpu=False):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True,
                              "isGpuEnabled": bool(gpu)}}
    return nb
