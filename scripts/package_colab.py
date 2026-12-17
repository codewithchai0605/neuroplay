"""Build a portable course notebook from the working tree, without a Git upload."""
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/dude_jump_colab.ipynb"
OUTPUT = ROOT / "notebooks/build/NeuroPlay-0.5-Colab.ipynb"


def snapshot():
    files = [ROOT / name for name in (
        "Cargo.toml", "Cargo.lock", "scripts/colab.py", "configs/gentle.json", "configs/improved.json",
        "configs/recording.json", "configs/annotations.json")]
    files.extend([NOTEBOOK, *(ROOT / "crates").glob("*/Cargo.toml")])
    files.extend((ROOT / "crates").glob("*/src/*.rs"))
    files.append(ROOT / "crates/neuro-trainer/src/ddqn.spv")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for file in sorted(files):
            name = file.relative_to(ROOT).as_posix()
            data = file.read_bytes()
            if file.suffix != ".spv":
                data = data.replace(b"\r\n", b"\n")
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def portable():
    raw = snapshot()
    digest = hashlib.sha256(raw).hexdigest()
    archive = "\n".join(textwrap.wrap(base64.b64encode(raw).decode("ascii"), 112))
    notebook = json.loads(NOTEBOOK.read_bytes())
    notebook["metadata"]["colab"]["name"] = OUTPUT.name
    cells = {c["id"]: c for c in notebook["cells"]}

    def update(key, text):
        cells[key]["source"] = text.strip().splitlines(keepends=True)

    update("welcome", """# NeuroPlay 0.5 | CPU training on Colab Free

Choose **Runtime > Change runtime type > CPU**. This portable notebook includes the Rust training source.
Choose your session settings below, run all cells and authorize Google Drive. The full training run is step 8.

Only open trusted copies. Colab can stop without warning. Work after the latest persisted snapshot may be lost.
To continue, use this same notebook, run ID, course and seed. Use one active session per run.""")
    update("configuration", """## 1 | Configure the run

The challenge course and improved CPU preset are enabled by default. Use a fresh run ID for this experiment.
An optional 4,096-step limit is useful for a quick check. Set MAX_STEPS to None for the four-hour session.""")
    config = "".join(cells["configuration-code"]["source"])
    config = config[config.index("DRIVE_DIR = "):]
    config = config[:config.index("from urllib.parse")] + "\n" + config[config.index('if not re.fullmatch(r"[A-Za-z0-9]'):]
    update("configuration-code", config.replace("PRIVATE_GITHUB, ", ""))
    update("repository", """## 4 | Verify and unpack the included Rust project

This cell contains compressed source files. Their SHA-256 digest identifies this version for checkpoint compatibility.
Extraction uses a new temporary directory on the VM. Internet access is still required for Rust and build dependencies.""")
    update("repository-code", '''#@title Verify and unpack Rust source
import base64, hashlib, io, zipfile

source = base64.b64decode("""
''' + archive + '''
""")
commit = "sha256-''' + digest + '''"
if "sha256-" + hashlib.sha256(source).hexdigest() != commit:
    raise RuntimeError("Source snapshot changed. Reopen the original notebook.")
REPO = Path(tempfile.mkdtemp(dir=WORK, prefix="rust-src-"))
with zipfile.ZipFile(io.BytesIO(source)) as bundle:
    for entry in bundle.infolist():
        path = (REPO / entry.filename).resolve()
        if not path.is_relative_to(REPO.resolve()):
            raise ValueError("Source path outside working directory")
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(bundle.read(entry))
print("Source snapshot", commit)''')
    update("train", "".join(cells["train"]["source"]).replace(
        "A different commit needs a new run or the original pinned revision.",
        "Use the same portable source snapshot to resume."))
    for cell in cells.values():
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return notebook


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(portable(), indent=1) + "\n", encoding="utf8")
    print(OUTPUT)
