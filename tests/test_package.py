"""The Python package: it imports, and it depends on nothing but the standard library, numpy and (in .torch) PyTorch."""
import ast
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1] / "python" / "distributed_bridge"


def _imported_modules(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


class PackageTest(unittest.TestCase):
    def test_imports(self):
        import distributed_bridge
        self.assertTrue(distributed_bridge.__version__)

    def test_dependencies_are_generic(self):
        for path in sorted(PACKAGE.rglob("*.py")):
            allowed = set(sys.stdlib_module_names) | {"numpy", "distributed_bridge"}
            if "torch" in path.relative_to(PACKAGE).parts:
                allowed.add("torch")
            for module in _imported_modules(path):
                with self.subTest(file=str(path.relative_to(PACKAGE)), module=module):
                    self.assertIn(module, allowed)


if __name__ == "__main__":
    unittest.main()
