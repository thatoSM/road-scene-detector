import ast
import json
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks" / "train_yolo_kaggle.ipynb"


def code_cells():
    nb = json.loads(NB.read_text())
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_has_no_saved_outputs():
    # Outputs bloat the repo and may leak paths.
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code_cells())


def test_every_code_cell_is_valid_python():
    for i, c in enumerate(code_cells()):
        # Drop "!shell" lines, which are notebook-only syntax.
        src = "".join(line for line in c["source"] if not line.lstrip().startswith(("!", "%")))
        ast.parse(src, filename=f"cell {i}")


def test_notebook_uses_known_model_and_exports_onnx():
    text = "".join("".join(c["source"]) for c in code_cells())
    assert 'MODEL = "yolo26s.pt"' in text
    assert 'format="onnx"' in text
