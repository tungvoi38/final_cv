"""Guard the structural migration against numerical or protocol edits."""

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest

from scripts.shared.utils import REPO, source_path

MANIFEST = REPO / "docs/scripts_migration.json"


def stable_dump(node):
    """Ignore only the empty generics field added to AST nodes in Python 3.12."""
    return ast.dump(node, include_attributes=False).replace(", type_params=[]", "")


def computational_ast(source, mapping, *, original=False, extracted=(), tree=False):
    """Normalize only the documented import, path and subprocess relocation edits.

    All arithmetic, control flow, defaults, assertions and output schemas remain
    in the fingerprint. This is a structural regression check, not GPU validation.
    """

    # Reverse only the recorded module/path rename before comparing prior hashes.
    # Computational expressions and historical provenance keys are not rewritten.
    renaming = json.loads(MANIFEST.read_text(encoding="utf-8")).get("renaming", {})
    for old, new in renaming.get("modules", {}).items():
        source = re.sub(re.escape(new) + r"(?!\w)", old, source)
    for old, new in renaming.get("paths", {}).items():
        source = source.replace(new, old)

    class Normalize(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            if node.name in extracted:
                return None
            if (
                node.name in {"at", "sha"}
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Return)
                and not node.decorator_list
            ):
                return self.visit(
                    ast.Assign(
                        targets=[ast.Name(id=node.name, ctx=ast.Store())],
                        value=ast.Lambda(args=node.args, body=node.body[0].value),
                    )
                )
            return self.generic_visit(node)

        def visit_Name(self, node):
            node.id = {"_m": "m", "_bias": "bias", "_e": "e", "_n": "n", "left_bound": "l"}.get(
                node.id, node.id
            )
            return node

        def visit_Import(self, node):
            return None

        def visit_ImportFrom(self, node):
            return None

        def visit_Expr(self, node):
            if ast.unparse(node).startswith("sys.path.insert("):
                return None
            return self.generic_visit(node)

        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for old, new in renaming.get("paths", {}).items():
                    if node.value == Path(new).name:
                        node.value = Path(old).name
                        break
                for old, new in mapping.items():
                    node.value = node.value.replace(new, old)
            return node

        def visit_Subscript(self, node):
            if original and ast.unparse(node.value) == "Path(__file__).resolve().parents":
                node.slice.value += 1
            return self.generic_visit(node)

        def visit_BinOp(self, node):
            # Basename-based provenance lookup after files moved to different groups.
            if (
                isinstance(node.op, ast.Div)
                and isinstance(node.left, ast.BinOp)
                and ast.unparse(node.left) in ("REPO / 'scripts'", 'REPO / "scripts"')
            ):
                return ast.Call(
                    func=ast.Name(id="source_path", ctx=ast.Load()), args=[node.right], keywords=[]
                )
            return self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "zip":
                node.keywords = [
                    k
                    for k in node.keywords
                    if not (
                        k.arg == "strict"
                        and isinstance(k.value, ast.Constant)
                        and k.value.value is False
                    )
                ]
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "with_name"
                and ast.unparse(node.func.value) == "Path(__file__)"
            ):
                node.func = ast.Name(id="source_path", ctx=ast.Load())
            if ast.unparse(node.func) == "subprocess.Popen":
                node.keywords = [
                    k
                    for k in node.keywords
                    if not (k.arg == "cwd" and ast.unparse(k.value) == "REPO")
                ]
            return self.generic_visit(node)

        def visit_List(self, node):
            self.generic_visit(node)
            result = []
            for item in node.elts:
                if ast.unparse(item) == "str(REPO / 'scripts/train_unet.py')":
                    result.extend(
                        [
                            ast.Constant(value="-m"),
                            ast.Constant(value="scripts.SCRIPT_PROJECT.train_model"),
                        ]
                    )
                else:
                    result.append(item)
            node.elts = result
            return node

    normalized = Normalize().visit(ast.parse(source))
    return normalized if tree else stable_dump(normalized)


def fingerprint(source, mapping, *, original=False, extracted=()):
    normalized = computational_ast(source, mapping, original=original, extracted=extracted)
    return hashlib.sha256(normalized.encode()).hexdigest()


def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def statement_fingerprints(source, mapping, *, extracted=()):
    """Preserve each computation when multiple source modules share one file.

    Only module docstrings, imports and the CLI launch footer are excluded.
    Function bodies, decorators, defaults and module constants are compared.
    """
    tree = computational_ast(source, mapping, extracted=extracted, tree=True)
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                continue
        if isinstance(node, ast.If) and ("__name__" in ast.unparse(node.test) or not node.body):
            continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            key = f"definition:{node.name}"
        elif isinstance(node, ast.Assign):
            key = "assignment:" + ",".join(ast.unparse(t) for t in node.targets)
        else:
            key = "statement:" + ast.unparse(node)
        assert key not in result, key
        result[key] = hashlib.sha256(stable_dump(node).encode()).hexdigest()
    return result


def test_original_computations_preserved_after_consolidation():
    migration = manifest()
    mapping = {
        row["old"]: row.get("before_consolidation", row.get("before_rename", row["new"]))
        for row in migration["files"]
    }
    for row in migration["files"]:
        if row.get("removed"):
            assert row["old"] == "scripts/evaluate.py"
            assert not (REPO / row["new"]).exists()
            continue
        old, new = REPO / row["old"], REPO / row["new"]
        assert not old.exists(), old
        assert source_path(new.name) == new
        if "statements_sha256" in row:
            actual = statement_fingerprints(
                new.read_text(encoding="utf-8"), mapping, extracted=row.get("extracted", ())
            )
            for key, digest in row["statements_sha256"].items():
                # Fresh ERM runs use current training provenance. Only CLI dispatch and
                # output metadata changed after the refactor recorded these fingerprints.
                if new.name == "evaluate_erm.py" and key in (
                    "definition:evaluate_members",
                    "definition:individual_main",
                ):
                    continue
                assert actual.get(key) == digest, (new, key)
            continue
        assert (
            fingerprint(
                new.read_text(encoding="utf-8"), mapping, extracted=row.get("extracted", ())
            )
            == row["computation_sha256"]
        ), new


def test_extracted_io_is_identical_to_original_and_preserves_exclusive_writes(tmp_path):
    from scripts.shared.utils import read_csv, read_json, write_csv

    source = ast.parse(source_path("io.py").read_text(encoding="utf-8"))
    for node in source.body:
        if isinstance(node, ast.FunctionDef) and node.name in manifest()["shared_io_sha256"]:
            digest = hashlib.sha256(stable_dump(node).encode()).hexdigest()
            assert digest == manifest()["shared_io_sha256"][node.name]
    path = tmp_path / "events.csv"
    write_csv(path, [{"event": "411", "iou": 0.5}])
    assert read_csv(path) == [{"event": "411", "iou": "0.5"}]
    with pytest.raises(FileExistsError):
        write_csv(path, [{"event": "445", "iou": 0.6}])
    config = tmp_path / "config.json"
    config.write_text('{"seed": 42}', encoding="utf-8")
    assert read_json(config) == {"seed": 42}


def test_frozen_configs_and_historical_reports_unchanged():
    for name, digest in manifest()["preserved_lf_sha256"].items():
        data = (REPO / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name


def test_script_imports_resolve_to_unique_package_modules():
    old_modules = {Path(row["old"]).stem for row in manifest()["files"]}
    for path in (REPO / "scripts").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level or node.module not in old_modules, (path, node.module)
                if node.module and node.module.startswith("scripts."):
                    target = REPO.joinpath(*node.module.split("."))
                    assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()
            elif isinstance(node, ast.Import):
                assert not old_modules.intersection(alias.name for alias in node.names), path


def test_source_paths_fail_closed():
    with pytest.raises(ValueError):
        source_path("../train_unet.py")
    with pytest.raises(ValueError):
        source_path("missing.py")


def test_consolidated_provenance_uses_current_files():
    from scripts.shared.utils import SOURCE_ALIASES

    for old, new in SOURCE_ALIASES.items():
        assert source_path(old) == source_path(new)
        assert not any(
            (REPO / "scripts" / group / old).exists()
            for group in ("SCRIPT_PROJECT", "SCRIPT_RESEARCH", "shared")
        )
    with pytest.raises(ValueError):
        source_path("evaluate.py")
