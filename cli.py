"""Command line entry point: `fiddle-insight analyze <repo-or-zip> --out report/`."""
from __future__ import annotations

import argparse
import sys

__version__ = "0.1.0"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fiddle-insight", description="Architecture analysis and 3D diagrams for an Electron Fiddle checkout.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse a repo folder or .zip and write a report")
    a.add_argument("src", help="path to a fiddle checkout (folder) or a .zip of it")
    a.add_argument("--out", default="fiddle-insight-report", help="output folder (default: %(default)s)")
    a.add_argument("--ml", action="store_true", help="also run the machine-learning figures (slower, needs scikit-learn)")
    args = p.parse_args(argv)
    import matplotlib; matplotlib.use("Agg")
    from report import LayoutError, run_report
    try:
        s = run_report(args.src, args.out, ml=args.ml)
    except (LayoutError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr); return 2
    print(f"{s['files']} files, {s['LOC']:,} lines, {s['internal imports']} imports, {len(s['figures'])} figures -> {args.out}/report.md")
    if s["skipped"]: print(f"{len(s['skipped'])} figure(s) skipped, see report.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
