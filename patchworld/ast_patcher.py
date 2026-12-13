"""AST-based surgical method splicing for PatchWorld v2 modular CEGIS repair.

Instead of regenerating an entire 300-line WorldModel file on every repair round
(which frequently introduces regressions in already-working methods), this module
extracts updated method definitions from a `PatchStub` snippet and splices them
directly into the existing `BaseWorldModel` subclass via Python `ast`.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Set, Tuple


_ERROR_BUCKET_TO_METHODS: Dict[str, List[str]] = {
    "readout_mismatch": ["readout_observation"],
    "render_roundtrip_mismatch": ["parse_observation", "readout_observation", "predict_belief"],
    "roundtrip_parse_mismatch": ["parse_observation", "readout_observation"],
    "parser_empty": ["parse_observation", "correct_belief"],
    "alfworld_state_mismatch": ["predict_belief", "correct_belief", "readout_observation"],
    "babyai_state_mismatch": ["predict_belief", "correct_belief", "readout_observation"],
    "sciworld_state_mismatch": ["predict_belief", "correct_belief", "readout_observation"],
    "balrog_state_mismatch": ["predict_belief", "correct_belief", "readout_observation", "parse_observation"],
    "maze_state_mismatch": ["predict_belief", "readout_observation"],
    "wordle_state_mismatch": ["predict_belief", "correct_belief", "readout_observation"],
    "textcraft_state_mismatch": ["predict_belief", "readout_observation"],
    "webshop_state_mismatch": ["predict_belief", "readout_observation"],
    "rollout_drift_mismatch": ["predict_belief", "correct_belief", "readout_observation"],
    "rollout_runtime_error": ["predict_belief", "readout_observation"],
    "rollout_drift": ["predict_belief", "correct_belief", "readout_observation"],
    "belief_missing_latent_support": ["init_belief", "correct_belief"],
    "action_change_collapse": ["predict_belief", "readout_observation"],
}


def infer_target_methods_from_errors(errors: List[Dict[str, Any]], max_methods: int = 3) -> List[str]:
    """Map dominant validator failure types to the specific WorldModel methods responsible."""
    counts: Dict[str, int] = {}
    for err in errors:
        etype = str(err.get("type") or err.get("error_type") or "").strip()
        msg = str(err.get("message") or err.get("error") or "")
        methods = _ERROR_BUCKET_TO_METHODS.get(etype)
        if not methods:
            if "readout" in etype or "readout_observation" in msg:
                methods = ["readout_observation"]
            elif "parse" in etype or "parse_observation" in msg:
                methods = ["parse_observation"]
            elif "correct_belief" in msg:
                methods = ["correct_belief"]
            else:
                methods = ["predict_belief", "readout_observation"]
        for rank, m_name in enumerate(methods):
            counts[m_name] = counts.get(m_name, 0) + max(1, 3 - rank)

    if not counts:
        return ["predict_belief", "readout_observation"]
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [m for m, _ in ordered[:max_methods]]


def _find_worldmodel_class(tree: ast.Module) -> Optional[ast.ClassDef]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                bname = getattr(base, "id", None) or getattr(base, "attr", None)
                if bname == "BaseWorldModel":
                    return node
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            return node
    return None


def _extract_patch_methods_and_imports(
    patch_code: str,
) -> Tuple[List[ast.stmt], Dict[str, ast.FunctionDef]]:
    tree = ast.parse(patch_code)
    new_imports: List[ast.stmt] = []
    methods: Dict[str, ast.FunctionDef] = {}

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            new_imports.append(node)
        elif isinstance(node, ast.FunctionDef):
            methods[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods[item.name] = item
    return new_imports, methods


def splice_methods_into_class(
    base_code: str,
    patch_snippet: str,
    allowed_public_methods: Optional[Set[str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Splice updated methods from `patch_snippet` into `base_code`'s WorldModel class.

    Returns `(spliced_source, error_message)`. If `patch_snippet` is already a complete
    `BaseWorldModel` subclass defining `init_belief`, `predict_belief`, `correct_belief`,
    and `readout_observation`, only `allowed_public_methods` + `_helper` methods are
    replaced so unaffected methods remain bit-for-bit preserved in AST semantics.
    """
    try:
        base_tree = ast.parse(base_code)
    except SyntaxError as exc:
        return None, f"base SyntaxError: {exc}"

    base_cls = _find_worldmodel_class(base_tree)
    if base_cls is None:
        return None, "no class found in base_code"

    try:
        patch_imports, patch_methods = _extract_patch_methods_and_imports(patch_snippet)
    except SyntaxError as exc:
        return None, f"patch SyntaxError: {exc}"

    if not patch_methods:
        return None, "no method definitions found in patch_snippet"

    filtered_methods: Dict[str, ast.FunctionDef] = {}
    for name, fn_node in patch_methods.items():
        if name.startswith("_") and name != "__init__":
            filtered_methods[name] = fn_node
        elif allowed_public_methods is None or name in allowed_public_methods:
            filtered_methods[name] = fn_node

    if not filtered_methods:
        return None, "no allowed target methods in patch_snippet"

    # Merge missing top-level stdlib imports safely
    existing_import_dumps = {
        ast.dump(node) for node in base_tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    forbidden = {"os", "sys", "subprocess", "socket", "requests", "urllib", "shutil", "pickle"}
    insert_pos = 0
    for idx, node in enumerate(base_tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            insert_pos = idx + 1
    for imp in patch_imports:
        mods = (
            [a.name.split(".")[0] for a in imp.names]
            if isinstance(imp, ast.Import)
            else ([imp.module.split(".")[0]] if imp.module else [])
        )
        if any(m in forbidden for m in mods):
            continue
        if ast.dump(imp) not in existing_import_dumps:
            base_tree.body.insert(insert_pos, imp)
            insert_pos += 1

    # Replace matching methods in-place; append new private helpers at the end of class
    replaced: Set[str] = set()
    new_body: List[ast.stmt] = []
    for item in base_cls.body:
        if isinstance(item, ast.FunctionDef) and item.name in filtered_methods:
            new_body.append(filtered_methods[item.name])
            replaced.add(item.name)
        else:
            new_body.append(item)

    for name, fn_node in filtered_methods.items():
        if name not in replaced:
            new_body.append(fn_node)

    base_cls.body = new_body
    ast.fix_missing_locations(base_tree)
    try:
        spliced = ast.unparse(base_tree)
        compile(spliced, "<spliced_world_model>", "exec")
        return spliced, None
    except Exception as exc:
        return None, f"unparse/compile error: {exc}"
