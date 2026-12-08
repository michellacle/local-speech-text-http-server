"""Offline only: export native data from the pinned, installed Misaki wheel."""

import ast
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys


def literal(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "chr":
        return chr(ast.literal_eval(node.args[0]))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left) + literal(node.right)
    return ast.literal_eval(node)


def export(output):
    misaki = distribution("misaki")
    if misaki.version != "0.9.4":
        raise SystemExit("requires Misaki 0.9.4")
    cutlet = Path(misaki.locate_file("misaki/cutlet.py"))
    words = Path(misaki.locate_file("misaki/data/ja_words.txt"))
    for source, expected in [
        (cutlet, "7695fc7d853ae4e99679dff4ca0c8404d4804a6fb1059a9d6ad02baeabc4d4de"),
        (words, "a93a8e8aee24db307a32becb8bf01c4c2908ecf37e6c91f7a705fafdfeba67ff"),
    ]:
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"unexpected Misaki source: {source}")

    table = {}
    # Read the three kana literals before punctuation, without importing Misaki
    # or executing third-party source. No Japanese Python extras are needed.
    for stmt in ast.parse(cutlet.read_text(encoding="utf-8")).body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "HEPBURN" for t in stmt.targets
        ):
            mapping = stmt.value
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if not (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "HEPBURN"
                and call.func.attr == "update"
            ):
                continue
            mapping = call.args[0]
        else:
            continue
        table.update({literal(k): literal(v) for k, v in zip(mapping.keys, mapping.values)})
        if len(table) == 164:
            break
    if len(table) != 164:
        raise SystemExit("unexpected Misaki kana table size")

    license_file = next(p for p in misaki.files if str(p).endswith("/licenses/LICENSE"))
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(words, output / "ja_words.txt")
    shutil.copyfile(misaki.locate_file(license_file), output / "MISAKI-LICENSE.txt")
    shutil.copyfile(Path(__file__).with_name("JAPANESE-CUTLET-LICENSE.txt"),
                    output / "CUTLET-LICENSE.txt")
    (output / "cutlet-kana.tsv").write_text(
        "".join(f"{kana}\t{ipa}\n" for kana, ipa in sorted(table.items())), encoding="utf-8"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: export-japanese-tables.py TABLES_DIR")
    export(Path(sys.argv[1]))
