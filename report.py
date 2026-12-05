"""End-to-end report generation used by the command line tool."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import analysis as A


class LayoutError(RuntimeError):
    """Raised when the repository does not look like the Fiddle layout (packages/*/src/<layer>)."""


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, set): return sorted(o)
    return str(o)


def run_report(src, out, ml: bool = False) -> dict:
    """Analyse `src` (folder or .zip) and write summary.json, report.md and figures/ into `out`."""
    import diagrams as D  # imported lazily so `--help` stays fast and matplotlib backend can be chosen first

    out = Path(out); (out / "figures").mkdir(parents=True, exist_ok=True)
    root = A.open_repo(src); df = A.collect(root)
    if len(set(df.layer) & set(A.MAIN_LAYERS)) < 3:
        raise LayoutError("This does not look like the Fiddle layout: expected packages/app/src/<layer>/ with layers such as main, renderer, shared.")
    edges, ext = A.resolve(df, root); c = A.coupling(df, edges); cy = A.cycles(edges); rules = A.rule_checks(df, edges, ext)
    summary = A.summary(df, edges, ext, c, cy, rules); recs = A.recommendations(df, c, cy, rules)
    df3 = A.add_complexity(df, root)
    figures, skipped = [], []

    def step(name, fn):
        path = out / "figures" / f"{name}.png"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); res = fn(str(path))
            figures.append(f"figures/{name}.png"); return res if res is not None else True
        except Exception as e:  # keep going: one failing diagram should not lose the whole report
            skipped.append((name, f"{type(e).__name__}: {e}")); return None

    core = [
        ("architecture", lambda p: D.architecture_stack(df, p)), ("dependencies", lambda p: D.dependency_bars(df, edges, p)),
        ("import_graph", lambda p: D.graph_3d(df, edges, p)), ("coupling", lambda p: D.coupling_3d(c, p)),
        ("size_histogram", lambda p: D.size_histogram_3d(df, p)), ("code_city", lambda p: D.code_city(df, p)),
        ("stability", lambda p: D.stability_3d(c, p)), ("tests_vs_source", lambda p: D.test_vs_src_3d(df, p)),
        ("packages", lambda p: D.packages_3d(ext, p)), ("file_graph", lambda p: D.file_graph_3d(df, edges, p)),
        ("ring_towers", lambda p: D.ring_towers(df, p)), ("concentration", lambda p: D.lorenz_surface(df, p)),
        ("api_surface", lambda p: D.exports_3d(df3, p)), ("directory_tree", lambda p: D.dir_tree_3d(df, p)),
        ("arc_diagram", lambda p: D.arc_diagram_3d(df, edges, p)), ("complexity", lambda p: D.complexity_3d(df3, c, p)),
        ("cycles", lambda p: D.cycles_3d(edges, p)), ("stacked_folders", lambda p: D.stacked_folders_3d(df, p)),
        ("most_connected", lambda p: D.fan_ranking_3d(c, p)), ("sibling_tests", lambda p: D.test_sibling_3d(df, p)),
        ("chain_depth", lambda p: D.chain_depth_3d(df, edges, c, p)), ("matrix_surface", lambda p: D.matrix_surface(df, edges, p)),
        ("branch_density", lambda p: D.branch_bins_3d(df3, p)), ("polar_skyline", lambda p: D.polar_towers(df, p)),
        ("folders", lambda p: D.folder_scatter_3d(df, c, p)),
    ]
    for name, fn in core: step(name, fn)

    if ml:
        ml_out = {}; F = A.feature_table(df3, c)
        r = step("kmeans", lambda p: D.kmeans_pca_3d(F, p)); F = r if hasattr(r, "columns") else F
        r = step("anomaly", lambda p: D.anomaly_3d(F, p)); F = r if hasattr(r, "columns") else F
        r = step("layer_classifier", lambda p: D.layer_classifier(F, p))
        if isinstance(r, dict): ml_out["layer_classifier"] = dict(accuracy_metrics_only=float(r["acc_metrics"]), accuracy_with_imports=float(r["acc"]), majority_baseline=float(r["base"]))
        r = step("regression", lambda p: D.regression_3d(F, p))
        if isinstance(r, tuple): F, r2 = r; ml_out["complexity_r2"] = float(r2)
        r = step("mlp", lambda p: D.mlp_compare(F, p))
        if r is not None and r is not True: ml_out["mlp"] = r.to_dict("records")
        r = step("autoencoder", lambda p: D.autoencoder_3d(F, p))
        if isinstance(r, tuple): F = r[0]
        step("tfidf", lambda p: D.import_embedding_3d(df, p)); step("tsne", lambda p: D.tsne_3d(F, p))
        r = step("learning_curves", lambda p: D.learning_curves_3d(F, p))
        if r is not None and r is not True: ml_out["learning_curves"] = r.to_dict("records")
        if {"iso_score", "resid", "recon_err"} <= set(F.columns):
            F = A.refactor_priority(F); step("priority", lambda p: D.priority_3d(F, p))
            ml_out["review_first"] = [dict(file=x.file, priority=round(float(x.priority), 3)) for x in F.nlargest(10, "priority").itertuples()]
        summary["ml"] = ml_out

    summary["figures"] = figures; summary["skipped"] = [dict(figure=n, reason=r) for n, r in skipped]
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    (out / "report.md").write_text(_markdown(summary, rules, recs, figures, skipped))
    return summary


def _markdown(summary, rules, recs, figures, skipped) -> str:
    L = ["# Fiddle architecture report", "", "| metric | value |", "|---|---|"]
    for k in ("files", "LOC", "test LOC / source LOC", "internal imports", "import cycle groups", "avg fan-out (source)"): L.append(f"| {k} | {summary[k]} |")
    L += ["", "## Rule checks", ""]
    for name, n, hits in rules:
        L.append(f"- {'PASS' if n == 0 else 'CHECK'}: {name} ({n})"); L += [f"  - `{h}`" for h in hits[:10]]
    L += ["", "## Recommendations", ""] + [f"{i}. {r}" for i, r in enumerate(recs, 1)]
    if "ml" in summary and summary["ml"].get("review_first"):
        L += ["", "## Review first (blended ML signals)", ""] + [f"{i}. `{x['file']}` ({x['priority']})" for i, x in enumerate(summary["ml"]["review_first"], 1)]
    L += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figures]
    if skipped: L += ["", "## Skipped", ""] + [f"- {n}: {r}" for n, r in skipped]
    return "\n".join(L) + "\n"
