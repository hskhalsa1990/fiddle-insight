import contextlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from cli import main
from helpers import make_repo


class CliTests(unittest.TestCase):
    def test_analyze_folder_writes_report_summary_and_figures(self):
        with tempfile.TemporaryDirectory() as t:
            repo = make_repo(Path(t) / "repo"); out = Path(t) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["analyze", str(repo), "--out", str(out)])
            self.assertEqual(code, 0)
            s = json.loads((out / "summary.json").read_text())
            self.assertEqual(s["files"], 13); self.assertEqual(s["import cycle groups"], 1)
            self.assertGreaterEqual(len(s["figures"]), 15)
            self.assertTrue((out / "report.md").read_text().startswith("# Fiddle architecture report"))
            self.assertTrue(all((out / f).exists() for f in s["figures"]))

    def test_analyze_zip(self):
        with tempfile.TemporaryDirectory() as t:
            repo = make_repo(Path(t) / "proj-main"); z = Path(t) / "proj.zip"
            with zipfile.ZipFile(z, "w") as zf:
                for p in repo.rglob("*"):
                    if p.is_file(): zf.write(p, Path("proj-main") / p.relative_to(repo))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["analyze", str(z), "--out", str(Path(t) / "out")]), 0)

    def test_unrecognised_layout_exits_2(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "x.ts").write_text("export const a = 1;\n")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["analyze", t, "--out", str(Path(t) / "o")]), 2)
            self.assertIn("Fiddle layout", err.getvalue())


if __name__ == "__main__":
    unittest.main()
