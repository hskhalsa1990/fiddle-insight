"""Builds fiddle_architecture.ipynb from the package source (single source of truth).

The notebook is self-contained: the library cell inlines analysis.py and diagrams.py.
Usage: python build_notebook.py --src fiddle-main.zip [--out fiddle_architecture.ipynb] [--no-run]
"""
import argparse, ast, base64, contextlib, io, json, os, re, sys, tempfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PKG = ROOT


def compose_library():
    """Union of the third-party imports, then the bodies of analysis.py and diagrams.py without package-relative imports."""
    imports, bodies = set(), []
    for name in ("analysis", "diagrams"):
        tree = ast.parse((PKG / f"{name}.py").read_text()); lines = (PKG / f"{name}.py").read_text().splitlines(); drop = set()
        for n in tree.body:
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant): drop.update(range(n.lineno, n.end_lineno + 1))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                drop.update(range(n.lineno, n.end_lineno + 1))
                if not (isinstance(n, ast.ImportFrom) and (n.level or n.module in ("analysis", "diagrams"))): imports.add(ast.get_source_segment("\n".join(lines), n))
        bodies.append("\n".join(l for i, l in enumerate(lines, 1) if i not in drop).strip("\n"))
    head = "import warnings, os, json\nwarnings.filterwarnings('ignore')\n" + "\n".join(sorted(imports, key=lambda t: (t.startswith("from"), t)))
    return head + "\n\n\n" + "\n\n\n".join(bodies) + "\n"


lib = compose_library()

def md(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n").splitlines(True)}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n").splitlines(True)}
FIG = lambda p, w, h: f'plt.figure(figsize=({w},{h})); plt.imshow(plt.imread("{p}")); plt.axis("off"); plt.show()'
cells = [
md("""# Electron Fiddle: architecture explorer (single file)
Everything lives in this one notebook: the analysis code, 35 3D diagrams, a coupling/cycle report and the `CLAUDE.md` rule checks.
Set `SRC` to the repo folder **or** the `fiddle-main.zip` itself. Needs `pandas`, `numpy`, `matplotlib`, `networkx` and `scikit-learn`; `plotly` is optional (section 8)."""),
md("## 0. Library (analysis and plotting code)"),
code(lib),
code('''SRC = "fiddle-main.zip"   # folder or .zip
os.makedirs("figures", exist_ok=True)
ROOT = open_repo(SRC)
df = collect(ROOT); edges, ext = resolve(df, ROOT)
print(f"{len(df)} TypeScript files, {df['loc'].sum():,} lines, {len(edges)} internal imports")
df.groupby("layer").agg(files=("file","count"), loc=("loc","sum")).sort_values("loc", ascending=False)'''),
md("## Summary"),
code('''c = coupling(df, edges); cy = cycles(edges); rules = rule_checks(df, edges, ext)
summary(df, edges, ext, c, cy, rules)'''),
md("## 1. Layers as 3D blocks\nHeight = lines of code, depth = file count."),
code('architecture_stack(df, "figures/3d_architecture.png")\n'+FIG("figures/3d_architecture.png",11,8)),
md("## 2. Layer-to-layer dependencies\nRow imports column."),
code('dependency_bars(df, edges, "figures/3d_dependencies.png")\n'+FIG("figures/3d_dependencies.png",10,8)+'\nlayer_matrix(df, edges)'),
md("## 3. Folder-level import graph\nVertical position = layer; size = lines of code."),
code('graph_3d(df, edges, "figures/3d_import_graph.png")\n'+FIG("figures/3d_import_graph.png",12,9)),
md("## 4. Coupling in 3D\nEach dot is a file. High fan-in plus high fan-out plus large size marks refactoring candidates."),
code('c = coupling(df, edges)\ncoupling_3d(c, "figures/3d_coupling.png")\n'+FIG("figures/3d_coupling.png",11,8)+'\nc[~c.is_test].assign(score=lambda d: d.fan_in*d.fan_out).nlargest(10,"score")[["file","layer","loc","fan_in","fan_out","instability"]]'),
md("## 5. 3D gallery: diagrams 5 to 15"),
md("### Diagram 5: Size distribution"),
code('size_histogram_3d(df, "figures/3d_size_hist.png")'+"\n"+FIG("figures/3d_size_hist.png",10,7.5)),
md("### Diagram 6: Code city"),
code('code_city(df, "figures/3d_city.png")'+"\n"+FIG("figures/3d_city.png",12,8)),
md("### Diagram 7: Stability"),
code('stability_3d(c, "figures/3d_stability.png")'+"\n"+FIG("figures/3d_stability.png",10,7.5)),
md("### Diagram 8: Source vs tests"),
code('test_vs_src_3d(df, "figures/3d_tests.png")'+"\n"+FIG("figures/3d_tests.png",10,7.5)),
md("### Diagram 9: Third-party packages"),
code('packages_3d(ext, "figures/3d_packages.png")'+"\n"+FIG("figures/3d_packages.png",11,8)),
md("### Diagram 10: File-level graph (core + fiddle)"),
code('file_graph_3d(df, edges, "figures/3d_file_graph.png")'+"\n"+FIG("figures/3d_file_graph.png",11,8)),
md("### Diagram 11: Ring towers"),
code('ring_towers(df, "figures/3d_rings.png")'+"\n"+FIG("figures/3d_rings.png",10,8)),
md("### Diagram 12: Code concentration surface"),
code('lorenz_surface(df, "figures/3d_lorenz.png")'+"\n"+FIG("figures/3d_lorenz.png",10,7.5)),
md("### Diagram 13: API surface"),
code('df2 = add_exports(df, ROOT)\nexports_3d(df2, "figures/3d_api.png")'+"\n"+FIG("figures/3d_api.png",10,7.5)),
md("### Diagram 14: Directory tree"),
code('dir_tree_3d(df, "figures/3d_tree.png")'+"\n"+FIG("figures/3d_tree.png",11,8)),
md("### Diagram 15: Arc diagram"),
code('arc_diagram_3d(df, edges, "figures/3d_arcs.png")'+"\n"+FIG("figures/3d_arcs.png",10,8)),
md("## 6. Deep dive: complexity, cycles, more 3D, recommendations"),
md("### Diagram 16: Complexity hotspots"),
code('df3 = add_complexity(df, ROOT)\ncomplexity_3d(df3, c, "figures/3d_complexity.png")\n'+FIG("figures/3d_complexity.png",11,8)+'\ndf3[~df3.is_test].nlargest(10, "branches")[["file","layer","loc","branches","branch_density"]]'),
md("### Diagram 17: Import cycles"),
code('cycles_3d(edges, "figures/3d_cycles.png")\n'+FIG("figures/3d_cycles.png",11,8)),
md("### Diagram 18: Layers stacked by sub-folder"),
code('stacked_folders_3d(df, "figures/3d_stacked.png")'+"\n"+FIG("figures/3d_stacked.png",11,8)),
md("### Diagram 19: Most connected files"),
code('fan_ranking_3d(c, "figures/3d_fanrank.png")'+"\n"+FIG("figures/3d_fanrank.png",11,8)),
md("### Diagram 20: Sibling test files"),
code('test_sibling_3d(df, "figures/3d_sibling.png")'+"\n"+FIG("figures/3d_sibling.png",10,7.5)),
md("### Diagram 21: Import-chain depth"),
code('chain_depth_3d(df, edges, c, "figures/3d_depth.png")'+"\n"+FIG("figures/3d_depth.png",10,7.5)),
md("### Diagram 22: Dependency matrix surface"),
code('matrix_surface(df, edges, "figures/3d_matrix.png")'+"\n"+FIG("figures/3d_matrix.png",10,7.5)),
md("### Diagram 23: Branch density by size"),
code('branch_bins_3d(df3, "figures/3d_branchbins.png")'+"\n"+FIG("figures/3d_branchbins.png",10,7.5)),
md("### Diagram 24: Circular skyline"),
code('polar_towers(df, "figures/3d_polar.png")'+"\n"+FIG("figures/3d_polar.png",10,8)),
md("### Diagram 25: Folders in 3D"),
code('folder_scatter_3d(df, c, "figures/3d_folders.png")'+"\n"+FIG("figures/3d_folders.png",10,7.5)),
md("### Recommendations (generated from the findings above)"),
code('for i, r in enumerate(recommendations(df, c, cy, rules), 1): print(f"{i}. {r}")'),
md("## 7. Pandas, machine learning and deep learning\nA feature table (one row per source file) feeds classical ML (K-means, Isolation Forest, Random Forest, Gradient Boosting) and neural networks (scikit-learn MLP and a NumPy autoencoder). Results describe this codebase's structure; with only a few hundred files they are exploratory, not statistically strong."),
md("### 7.1 pandas feature table"),
code('df3 = add_complexity(df, ROOT)\nF = feature_table(df3, c)\nprint(F.shape)\nF[FEATS].describe().T.round(2)'),
code('F.groupby("layer")[FEATS].mean().round(2).assign(files=F.groupby("layer").size())'),
code('F[FEATS].corr().round(2)'),
md("### Diagram 26: K-means clusters (PCA to 3D)"),
code('F = kmeans_pca_3d(F, "figures/3d_kmeans.png")\nprint("PCA variance explained:", [round(float(x),2) for x in F.attrs["ev"]])\n'+FIG("figures/3d_kmeans.png",10,7.5)+'\nF.groupby("cluster")[FEATS].mean().round(1).assign(files=F.groupby("cluster").size())'),
md("### Diagram 27: Isolation Forest (unusual files)"),
code('F = anomaly_3d(F, "figures/3d_anomaly.png")\n'+FIG("figures/3d_anomaly.png",10,7.5)+'\nF.nsmallest(10, "iso_score")[["file","layer","loc","fan_in","fan_out","iso_score"]].round(3)'),
md("### Diagram 28: Random Forest predicts a file's layer\nTwo models: metrics only (size, coupling, complexity) and metrics plus the vocabulary of what each file imports. Files confidently assigned to another layer may import like that layer; treat it as a prompt to look, not a verdict."),
code('res = layer_classifier(F, "figures/3d_confusion.png")\nprint(f"5-fold accuracy: metrics only {res[\'acc_metrics\']:.2f}, metrics + imports {res[\'acc\']:.2f}, majority baseline {res[\'base\']:.2f}")\nprint("feature importance of the metrics-only model (weak, near baseline):")\nprint(res["importance"].round(3).to_string())\n'+FIG("figures/3d_confusion.png",10,7.5)+'\nres["suspicious"].head(10).round(2)'),
md("### Diagram 29: Gradient boosting predicts complexity"),
code('F, r2 = regression_3d(F, "figures/3d_regression.png")\nprint(f"cross-validated R2 (log branches): {r2:.2f}")\n'+FIG("figures/3d_regression.png",10,7.5)+'\nF.nlargest(8, "resid")[["file","loc","branches","pred_branches","resid"]].round(1)'),
md("### Diagram 30: Deep learning: MLP training curves\nSmall feed-forward networks of increasing depth on metrics plus import-vocabulary features, compared with a Random Forest on the same train/test split."),
code('mres = mlp_compare(F, "figures/3d_mlp.png")\n'+FIG("figures/3d_mlp.png",10,7.5)+'\nmres'),
md("### Diagram 31: Autoencoder latent space\nA 7-8-3-8-7 autoencoder written in NumPy compresses each file's metrics to 3 numbers. Files that reconstruct badly are structurally unusual."),
code('F, ae = autoencoder_3d(F, "figures/3d_autoencoder.png")\nprint(f"reconstruction MSE: start {ae.loss[0]:.3f} -> end {ae.loss[-1]:.3f}")\n'+FIG("figures/3d_autoencoder.png",10,7.5)+'\nF.nlargest(8, "recon_err")[["file","layer","loc","recon_err"]].round(2)'),
md("### Diagram 32: TF-IDF embedding of import lists, and similar files"),
code('emb = import_embedding_3d(df, "figures/3d_tfidf.png")\n'+FIG("figures/3d_tfidf.png",10,7.5)+'\nsimilar_files(emb, F.nlargest(1, "loc").file.iloc[0])'),
md("### Diagram 33: Refactor priority (all signals combined)\nBlends five percentile-ranked signals: Isolation Forest, complexity gap, autoencoder error, coupling and size. Equal weights (`PRIO`), which is a judgement call. Use it to choose what to read first, not as a quality score."),
code('F = refactor_priority(F)\npriority_3d(F, "figures/3d_priority.png")\n'+FIG("figures/3d_priority.png",11,8)+'\nF.nlargest(12, "priority")[["file","layer","loc","priority"]].round(2)'),
md("### Diagram 34: t-SNE in 3D"),
code('tsne_3d(F, "figures/3d_tsne.png")\n'+FIG("figures/3d_tsne.png",10,7.5)),
md("### Diagram 35: Learning curves\nCross-validated accuracy as the training set grows, for three model families."),
code('lc = learning_curves_3d(F, "figures/3d_learning.png")\n'+FIG("figures/3d_learning.png",10,7.5)+'\nlc'),
md("### Optional: PyTorch autoencoder (needs `torch`)\nSame idea as diagram 31 on the GPU/CPU with PyTorch autograd."),
code('''try:
    import torch, torch.nn as nn
    Xt = torch.tensor(X_of(F), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(Xt.shape[1], 8), nn.Tanh(), nn.Linear(8, 3), nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, Xt.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for ep in range(1500):
        opt.zero_grad(); loss = nn.functional.mse_loss(net(Xt), Xt); loss.backward(); opt.step()
    print("PyTorch autoencoder final MSE:", float(loss))
except ImportError:
    print("torch not installed: pip install torch")'''),
md("## 8. Interactive 3D graph (optional, needs `plotly`)"),
code('''try:
    import plotly.graph_objects as go
    keep = {"core","fiddle","main","shared","ipc","preload","renderer","ui"}
    d = df[df.layer.isin(keep) & ~df.is_test]
    e = edges[edges.src.isin(d.file) & edges.dst.isin(d.file)]
    z = {l:i for i,l in enumerate(["core","fiddle","main","shared","ipc","preload","renderer","ui"])}
    node = lambda f: "/".join(f.split("/")[:5])
    lay = d.assign(n=d.file.map(node)).groupby("n").agg(layer=("layer","first"), loc=("loc","sum"))
    G = nx.Graph(); G.add_nodes_from(lay.index)
    for s,t in e.itertuples(index=False):
        a,b = node(s), node(t)
        if a!=b and a in lay.index and b in lay.index: G.add_edge(a,b)
    p = nx.spring_layout(G, seed=7, k=.9)
    X=[p[n][0] for n in lay.index]; Y=[p[n][1] for n in lay.index]; Z=[z[lay.layer[n]] for n in lay.index]
    ex,ey,ez=[],[],[]
    for a,b in G.edges:
        ex+=[p[a][0],p[b][0],None]; ey+=[p[a][1],p[b][1],None]; ez+=[z[lay.layer[a]],z[lay.layer[b]],None]
    go.Figure([go.Scatter3d(x=ex,y=ey,z=ez,mode="lines",line=dict(color="rgba(120,120,120,.25)",width=1),hoverinfo="none"),
      go.Scatter3d(x=X,y=Y,z=Z,mode="markers",text=[f"{n}<br>{lay.loc[n]:,} LOC" for n in lay.index],
        marker=dict(size=[4+l/400 for l in lay["loc"]],color=Z,colorscale="Turbo"),hoverinfo="text")]
    ).update_layout(height=700,showlegend=False,scene=dict(zaxis_title="layer")).show()
except ImportError:
    print("plotly not installed: pip install plotly")'''),
md("## 9. Import cycles"),
code('''cy = cycles(edges)
print(f"{len(cy)} import cycle group(s)")
for s in cy[:5]: print(len(s), "files, e.g.", sorted(s)[:3])'''),
md("## 10. Rule checks from `CLAUDE.md`\nType-only imports are counted too, so inspect each hit."),
code('''for name, n, hits in rule_checks(df, edges, ext):
    print(("PASS " if n==0 else "CHECK"), name, f"({n})")
    for h in hits: print("    ", h)'''),
md("## 11. Export\nWrites a JSON summary you can diff between commits."),
code('''summary = dict(files=len(df), loc=int(df["loc"].sum()), edges=len(edges),
               layers=df.groupby("layer")["loc"].sum().to_dict(), cycles=[len(s) for s in cy])
Path("fiddle_summary.json").write_text(json.dumps(summary, indent=1)); summary'''),
]
# execute cells, capturing outputs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True, help="fiddle checkout folder or .zip used to execute the notebook")
    ap.add_argument("--out", default=str(ROOT / "fiddle_architecture.ipynb")); ap.add_argument("--no-run", action="store_true", help="write the notebook without outputs")
    global args; args = ap.parse_args(); out = Path(args.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    work = tempfile.mkdtemp(); os.chdir(work)
    if args.no_run:
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        out.write_text(json.dumps(nb, ensure_ascii=False)); print("written (no outputs)", out); return
    ns = {}
    def run(src):
        outs=[]; buf=io.StringIO(); last=None
        tree=ast.parse(src); body=tree.body
        if body and isinstance(body[-1], ast.Expr):
            last=ast.Expression(body[-1].value); tree.body=body[:-1]
        with contextlib.redirect_stdout(buf):
            exec(compile(tree,"cell","exec"),ns)
            val = eval(compile(last,"cell","eval"),ns) if last else None
        if buf.getvalue(): outs.append({"output_type":"stream","name":"stdout","text":buf.getvalue().splitlines(True)})
        for n in plt.get_fignums():
            b=io.BytesIO(); plt.figure(n).savefig(b,format="png",dpi=110,bbox_inches="tight")
            outs.append({"output_type":"display_data","metadata":{},"data":{"image/png":base64.b64encode(b.getvalue()).decode(),"text/plain":["<Figure>"]}}); plt.close(n)
        if val is not None:
            d={"text/plain":str(val).splitlines(True)}
            if hasattr(val,"to_html"): d["text/html"]=val.to_html().splitlines(True)
            outs.append({"output_type":"execute_result","metadata":{},"execution_count":None,"data":d})
        return outs
    k=0
    for c in cells:
        if c["cell_type"]=="code":
            k+=1; src="".join(c["source"])
            if k==2: src=src.replace('"fiddle-main.zip"', repr(str(Path(args.src).resolve())))
            c["outputs"]=run(src); c["execution_count"]=k
            for o in c["outputs"]:
                if o["output_type"]=="execute_result": o["execution_count"]=k
    nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}


    out.write_text(json.dumps(nb, ensure_ascii=False)); print("ok", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
