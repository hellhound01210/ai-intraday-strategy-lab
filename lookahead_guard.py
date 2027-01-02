import ast
import numpy as np
import pandas as pd

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "requests",
    "http", "pathlib", "glob", "pickle", "importlib", "builtins", "ctypes",
}
FORBIDDEN_CALLS = {"open", "eval", "exec", "compile", "__import__", "input"}


def validate_code_ast(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "score_universe":
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                for arg in node.args:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                        return False, "Negative shift() detected (lookahead)"
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0:
                        return False, "Negative shift() detected (lookahead)"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Forbidden dunder attribute: {node.attr}"

    if not has_fn:
        return False, "Missing score_universe(panel) function"
    return True, "OK"


def compile_score_fn(code: str):
    ok, msg = validate_code_ast(code)
    if not ok:
        raise ValueError(msg)
    safe_globals = {
        "__builtins__": {
            "abs": abs, "min": min, "max": max, "len": len, "range": range,
            "float": float, "int": int, "bool": bool, "sum": sum, "zip": zip,
            "enumerate": enumerate, "round": round, "isinstance": isinstance,
            "Exception": Exception, "ValueError": ValueError,
        },
        "np": np,
        "pd": pd,
    }
    local_ns = {}
    exec(code, safe_globals, local_ns)
    return local_ns["score_universe"]


def _slice_panel(panel: dict, end_idx: int) -> dict:
    return {k: v.iloc[:end_idx].copy() for k, v in panel.items()}


def check_lookahead(score_fn, disc_panel: dict) -> tuple[bool, str]:
    """Prefix-truncation test: cross-sectional scores at day t must not change when future days are removed."""
    ref = disc_panel["close"]
    n = len(ref)
    if n < 500:
        return False, "Panel too short for lookahead test"

    try:
        full_scores = score_fn(_slice_panel(disc_panel, n))
    except Exception as e:
        return False, f"Execution error on full panel: {e}"

    if not isinstance(full_scores, pd.DataFrame) or full_scores.shape != ref.shape:
        return False, f"Output must be DataFrame with shape {ref.shape}"
    if not full_scores.index.equals(ref.index) or not full_scores.columns.equals(ref.columns):
        return False, "Output index/columns must match panel['close']"

    full_vals = full_scores.astype(np.float64).values
    for cutoff in (250, 450, min(650, n - 50)):
        try:
            trunc_scores = score_fn(_slice_panel(disc_panel, cutoff))
        except Exception as e:
            return False, f"Execution error at cutoff={cutoff}: {e}"

        trunc_vals = trunc_scores.astype(np.float64).values
        if not np.allclose(full_vals[:cutoff], trunc_vals, rtol=1e-5, atol=1e-7, equal_nan=True):
            return False, f"Lookahead bias detected at cutoff={cutoff}"

    return True, "PASS"
