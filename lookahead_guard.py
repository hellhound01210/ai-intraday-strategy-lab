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
        if isinstance(node, ast.FunctionDef) and node.name == "generate_signals":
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
            # Block negative shifts like .shift(-1)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                for arg in node.args:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                        return False, "Negative shift() detected (lookahead)"
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0:
                        return False, "Negative shift() detected (lookahead)"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Forbidden dunder attribute: {node.attr}"

    if not has_fn:
        return False, "Missing generate_signals(df) function"
    return True, "OK"


def compile_signal_fn(code: str):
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
    return local_ns["generate_signals"]


def check_lookahead(signal_fn, sample_df: pd.DataFrame) -> tuple[bool, str]:
    """Prefix-truncation test: signals at bar t must not change when future bars are removed."""
    if len(sample_df) < 1500:
        return False, "Sample DataFrame too short for lookahead test"

    sub = sample_df.iloc[:2000].copy()
    try:
        full_sig = pd.Series(signal_fn(sub.copy()), index=sub.index).fillna(0).astype(np.int8)
    except Exception as e:
        return False, f"Execution error on full slice: {e}"

    if not set(full_sig.unique()).issubset({-1, 0, 1}):
        return False, "Signals must only contain -1, 0, or 1"

    for cutoff in (600, 1200, 1750):
        try:
            trunc_sig = pd.Series(
                signal_fn(sub.iloc[:cutoff].copy()), index=sub.index[:cutoff]
            ).fillna(0).astype(np.int8)
        except Exception as e:
            return False, f"Execution error on truncated slice ({cutoff}): {e}"

        if not np.array_equal(full_sig.values[:cutoff], trunc_sig.values):
            diffs = int(np.sum(full_sig.values[:cutoff] != trunc_sig.values))
            return False, f"Lookahead bias detected: {diffs} bars changed at cutoff={cutoff}"

    return True, "PASS"
