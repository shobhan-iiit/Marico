"""Execute Kaggle notebooks locally on CPU, simulating dataset publishing between steps.

Usage: python source/dryrun.py --fresh --raw-dir upload/marico-raw 01_data_audit_contracts_and_tools
"""
import os, sys, shutil, pathlib, time, argparse
import nbformat, nbclient
B = pathlib.Path(__file__).parent
PROJECT = B.parent
LOCAL = pathlib.Path(os.environ.get("MARICO_LOCAL_DIR", PROJECT / "local_run")).resolve()
IN, WORK = LOCAL / "input", LOCAL / "working"
os.environ["MARICO_DRY_RUN"] = "1"
os.environ["MARICO_INPUT_DIR"] = str(IN)
os.environ["MARICO_WORK_DIR"] = str(WORK)

def reset_inputs(raw_dir):
    if IN.exists(): shutil.rmtree(IN)
    raw = IN / "marico-raw"
    raw.mkdir(parents=True)
    if raw_dir:
        raw_dir = pathlib.Path(raw_dir).expanduser().resolve()
        xlsx = next(iter(raw_dir.glob("*.xlsx")), None)
        docx = next(iter(raw_dir.glob("*.docx")), None)
        if not xlsx:
            raise FileNotFoundError(f"No .xlsx workbook found in {raw_dir}")
        shutil.copy2(xlsx, raw / "Marico_Synthetic_Data.xlsx")
        if docx:
            shutil.copy2(docx, raw / "Marico_Candidate_Challenge.docx")

def run(name, keep=("marico-core",), extra_inputs=None, timeout=1800):
    if WORK.exists(): shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    for k, v in (extra_inputs or {}).items():
        dst = IN / k
        if dst.exists(): shutil.rmtree(dst)
        shutil.copytree(v, dst)
    nb = nbformat.read(PROJECT / "notebooks" / f"{name}.ipynb", as_version=4)
    # Keep the checked-in notebooks Kaggle-ready while redirecting their paths for local execution.
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = cell.source.replace("/kaggle/input", str(IN)).replace("/kaggle/working", str(WORK))
    t0 = time.time()
    client = nbclient.NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(WORK)}})
    try:
        client.execute()
        status = "OK"
    except Exception as e:
        status = f"FAIL: {str(e)[-3000:]}"
    out = B / "dryrun_out" / name
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    nbformat.write(nb, out / f"{name}.executed.ipynb")
    shutil.copytree(WORK, out / "working", ignore=shutil.ignore_patterns("*.db", "fuzz"), dirs_exist_ok=True)
    # Expose each local run as an input dataset, matching Kaggle notebook-output attachments.
    attached = IN / name.replace("_", "-")
    if attached.exists(): shutil.rmtree(attached)
    shutil.copytree(WORK, attached, ignore=shutil.ignore_patterns("*.db", "fuzz"))
    rel = WORK / "release" / "marico-core"
    if status == "OK" and rel.exists():
        dst = IN / "marico-core"
        if dst.exists(): shutil.rmtree(dst)
        shutil.copytree(rel, dst)
    print(f"{name}: {status[:3000]}  ({time.time()-t0:.0f}s)")
    return status == "OK"

def attach_heldout():
    dst = IN / "marico-heldout"
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(PROJECT / "upload" / "marico-heldout", dst)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="reset local inputs; provide --raw-dir to attach source data")
    parser.add_argument("--raw-dir", help="folder containing Marico_Synthetic_Data.xlsx and optional challenge .docx")
    parser.add_argument("--heldout", action="store_true", help="attach the bundled held-out examples")
    parser.add_argument("--with", dest="with_outputs", action="append", default=[], metavar="INPUT:NOTEBOOK",
                        help="attach a prior notebook output, e.g. --with marico-core:01_data_audit_contracts_and_tools")
    parser.add_argument("notebooks", nargs="*", help="notebook names without .ipynb; run in order")
    args = parser.parse_args()
    if args.fresh:
        reset_inputs(args.raw_dir)
    if args.heldout:
        attach_heldout()
    nbout = dict(x.split(":", 1) for x in args.with_outputs)
    for a in args.notebooks:
        if not run(a, extra_inputs={k: B / "dryrun_out" / v / "working" for k, v in nbout.items()}): sys.exit(1)
