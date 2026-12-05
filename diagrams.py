"""3D diagrams (matplotlib) and the model-driven figures (clustering, anomaly detection, classifiers, autoencoder, ...)."""

import collections
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import os
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import learning_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from analysis import BINS, BIN_LABELS, FEATS, LAYER_ORDER, MAIN_LAYERS, NumpyAE, PRIO, X_of, _labelled, _layers, _pcs, _sub, _tok, layer_features, layer_matrix


PAL = dict(zip(LAYER_ORDER, plt.cm.tab20(np.linspace(0, 1, 20))[:len(LAYER_ORDER)]))

def _cuboid(ax, x, y, z, dx, dy, dz, color, alpha=.85):
    v = np.array([[x,y,z],[x+dx,y,z],[x+dx,y+dy,z],[x,y+dy,z],[x,y,z+dz],[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]])
    f = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]
    ax.add_collection3d(Poly3DCollection([v[i] for i in f], facecolor=color, edgecolor="k", linewidths=.4, alpha=alpha))

def architecture_stack(df, path):
    """Layer blocks: height = lines of code, depth = file count."""
    g = df.groupby("layer").agg(loc=("loc", "sum"), n=("file", "count")).reindex([l for l in LAYER_ORDER if l in set(df.layer)])
    fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(111, projection="3d")
    for i, (name, r) in enumerate(g.iterrows()):
        _cuboid(ax, i*1.4, 0, 0, 1, 1 + np.sqrt(r.n)/4, r["loc"], PAL[name])
        ax.text(i*1.4+.5, 0, r["loc"]*1.04, f"{name}\n{int(r['loc']):,}", ha="center", fontsize=8)
    ax.set_xlim(0, len(g)*1.4); ax.set_ylim(0, 6); ax.set_zlim(0, g["loc"].max()*1.2)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zlabel("lines of code")
    ax.set_title("Fiddle architecture: layers as 3D blocks (height = LOC, depth = file count)")
    ax.view_init(24, -58); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)

def dependency_bars(df, e, path):
    M = layer_matrix(df, e).reindex(index=[l for l in LAYER_ORDER if l in set(df.layer)], columns=[l for l in LAYER_ORDER if l in set(df.layer)])
    M = M.drop(index=["e2e", "tools"], errors="ignore").drop(columns=["e2e", "tools"], errors="ignore")
    n = len(M); X, Y = np.meshgrid(range(n), range(n))
    Z = M.values; fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(111, projection="3d")
    cols = plt.cm.viridis(np.log1p(Z.ravel())/np.log1p(Z.max()))
    ax.bar3d(X.ravel()-.4, Y.ravel()-.4, 0, .8, .8, Z.ravel(), color=cols, shade=True)
    ax.set_xticks(range(n)); ax.set_xticklabels(M.columns, rotation=40, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(M.index, fontsize=8)
    ax.set_xlabel("imported layer"); ax.set_ylabel("importing layer"); ax.set_zlabel("import edges")
    ax.set_title("Layer-to-layer dependencies"); ax.view_init(32, -62)
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)

def graph_3d(df, e, path, seed=7):
    keep = {"core","fiddle","main","shared","ipc","preload","renderer","ui"}
    df = df[df.layer.isin(keep) & ~df.is_test].copy(); e = e[e.src.isin(df.file) & e.dst.isin(df.file)]
    """Folder-level import graph in 3D; z = layer height, x/y from spring layout."""
    dirs = lambda f: "/".join(f.split("/")[:5] if f.startswith("packages/app/src") else f.split("/")[:3])
    lay = dict(zip(df.file, df.layer)); loc = df.groupby(df.file.map(dirs))["loc"].sum()
    G = nx.DiGraph()
    for s, d in e.itertuples(index=False):
        a, b = dirs(s), dirs(d)
        if a != b: G.add_edge(a, b, w=G.get_edge_data(a, b, {"w": 0})["w"] + 1)
    G.add_nodes_from(loc.index)
    zmap = {l: i for i, l in enumerate(["core", "fiddle", "main", "shared", "ipc", "preload", "renderer", "ui"])}
    nl = {n: df[df.file.map(dirs) == n].layer.iloc[0] for n in G if (df.file.map(dirs) == n).any()}
    G = G.subgraph(nl).copy()
    pos2 = nx.spring_layout(G.to_undirected(), seed=seed, k=.9)
    pos = {n: (*pos2[n], zmap.get(nl[n], 8)*.45) for n in G}
    fig = plt.figure(figsize=(12, 9)); ax = fig.add_subplot(111, projection="3d")
    for s, d, w in G.edges(data="w"):
        ax.plot(*zip(pos[s], pos[d]), color="gray", alpha=min(.12 + w/40, .6), lw=.5 + min(w, 12)/6)
    for n in G:
        ax.scatter(*pos[n], s=30 + loc.get(n, 50)/40, color=PAL.get(nl[n], "k"), edgecolor="k", lw=.3, depthshade=False)
        if loc.get(n, 0) > 1500: ax.text(*pos[n], n.split("/")[-1], fontsize=7)
    for l, i in zmap.items(): ax.text(1.1, 1.1, i*.45, l, fontsize=8, color=PAL.get(l, "k"), fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title("Module import graph (z = architectural layer, size = LOC)"); ax.view_init(20, 35)
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)

def coupling_3d(c, path):
    c = c[~c.is_test & c.layer.isin(LAYER_ORDER)]
    fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(111, projection="3d")
    for l, g in c.groupby("layer"):
        ax.scatter(g.fan_in, g.fan_out, g["loc"], s=14, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("fan-in (who imports it)"); ax.set_ylabel("fan-out (what it imports)"); ax.set_zlabel("lines of code")
    ax.set_title("Files in 3D: coupling vs size"); ax.legend(fontsize=7, ncol=2); ax.view_init(22, -50)
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)

def _fin(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)

def _ax3(size=(10, 7.5)):
    fig = plt.figure(figsize=size); return fig, fig.add_subplot(111, projection="3d")

def size_histogram_3d(df, path):
    L = _layers(df, ("other",)); M = np.array([np.histogram(df[df.layer == l]["loc"], BINS)[0] for l in L])
    fig, ax = _ax3(); X, Y = np.meshgrid(range(len(BIN_LABELS)), range(len(L)))
    ax.bar3d(X.ravel()-.4, Y.ravel()-.4, 0, .8, .8, M.ravel(), color=[PAL[L[i]] for i in Y.ravel()], shade=True)
    ax.set_xticks(range(len(BIN_LABELS))); ax.set_xticklabels(BIN_LABELS, rotation=35, fontsize=7)
    ax.set_yticks(range(len(L))); ax.set_yticklabels(L, fontsize=7); ax.set_zlabel("files")
    ax.set_xlabel("file size (LOC)"); ax.set_title("File-size distribution per layer"); ax.view_init(30, -60); _fin(fig, path)

def code_city(df, path):
    d = df[~df.is_test & ~df.layer.isin(["i18n", "other"])]; fig, ax = _ax3((12, 8)); off = 0
    for l in _layers(d):
        g = d[d.layer == l].sort_values("file"); n = len(g); s = int(np.ceil(np.sqrt(n)))
        xs, ys = np.arange(n) % s, np.arange(n) // s
        ax.bar3d(xs+off, ys, 0, .85, .85, g["loc"].values, color=PAL[l], shade=True)
        ax.text(off+s/2, -2, 0, l, fontsize=8, color="k"); off += s + 2
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zlabel("lines of code")
    ax.set_title("Code city: one building per file, one district per layer"); ax.view_init(32, -70); _fin(fig, path)

def stability_3d(c, path):
    c = c[~c.is_test & c.instability.notna() & c.layer.isin(LAYER_ORDER)]; fig, ax = _ax3()
    for l, g in c.groupby("layer"): ax.scatter(g.fan_in, g.instability, g["loc"], s=14, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("fan-in"); ax.set_ylabel("instability (0 stable, 1 volatile)"); ax.set_zlabel("LOC")
    ax.set_title("Stability vs popularity vs size"); ax.legend(fontsize=7, ncol=2); ax.view_init(24, -55); _fin(fig, path)

def test_vs_src_3d(df, path):
    L = _layers(df, ("other",)); fig, ax = _ax3(); i = np.arange(len(L))
    for k, (flag, name, col) in enumerate([(False, "source", "#4c78a8"), (True, "tests", "#f58518")]):
        v = [df[(df.layer == l) & (df.is_test == flag)]["loc"].sum() for l in L]
        ax.bar3d(i-.4, k*1.2, 0, .8, .8, v, color=col, shade=True, label=name)
    ax.set_xticks(i); ax.set_xticklabels(L, rotation=40, fontsize=7); ax.set_yticks([0, 1.2]); ax.set_yticklabels(["source", "tests"])
    ax.set_zlabel("LOC"); ax.set_title("Source vs test code per layer"); ax.view_init(28, -60); _fin(fig, path)

def packages_3d(ext, path, top=10):
    e = ext[~ext.pkg.str.startswith("node:") & ~ext.pkg.str.startswith(".")]
    P = e.pkg.value_counts().head(top).index.tolist(); L = _layers(e.assign(layer=e.layer), ("other",))
    M = np.array([[((e.layer == l) & (e.pkg == p)).sum() for p in P] for l in L]); fig, ax = _ax3((11, 8))
    X, Y = np.meshgrid(range(len(P)), range(len(L)))
    ax.bar3d(X.ravel()-.4, Y.ravel()-.4, 0, .8, .8, M.ravel(), color=[PAL[L[i]] for i in Y.ravel()], shade=True)
    ax.set_xticks(range(len(P))); ax.set_xticklabels(P, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(L))); ax.set_yticklabels(L, fontsize=7); ax.set_zlabel("files importing")
    ax.set_title("Top third-party packages by layer"); ax.view_init(30, -65); _fin(fig, path)

def file_graph_3d(df, e, path, layers=("core", "fiddle")):
    d = df[df.layer.isin(layers) & ~df.is_test]; E = e[e.src.isin(d.file) & e.dst.isin(d.file)]
    G = nx.Graph(); G.add_nodes_from(d.file); G.add_edges_from(E.itertuples(index=False, name=None))
    P = nx.spring_layout(G, dim=3, seed=3, k=.6); lay = dict(zip(d.file, d.layer)); loc = dict(zip(d.file, d["loc"]))
    fig, ax = _ax3((11, 8))
    for a, b in G.edges: ax.plot(*zip(P[a], P[b]), color="gray", alpha=.35, lw=.6)
    for n in G: ax.scatter(*P[n], s=15+loc[n]/25, color=PAL[lay[n]], edgecolor="k", lw=.3, depthshade=False)
    ax.set_axis_off(); ax.set_title(f"File-level import graph, true 3D layout ({', '.join(layers)})"); _fin(fig, path)

def ring_towers(df, path):
    d = df[~df.is_test & ~df.layer.isin(["i18n", "other"])]; L = _layers(d); fig, ax = _ax3((10, 8))
    for r, l in enumerate(L, 1):
        g = d[d.layer == l]; a = np.linspace(0, 2*np.pi, len(g), endpoint=False)
        x, y = r*np.cos(a), r*np.sin(a)
        for xi, yi, h in zip(x, y, g["loc"]): ax.plot([xi, xi], [yi, yi], [0, h], color=PAL[l], lw=1.4)
        ax.scatter(x, y, g["loc"], s=6, color=PAL[l])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zlabel("LOC"); ax.set_title("Ring towers: one ring per layer, one spike per file")
    ax.view_init(35, -50); _fin(fig, path)

def lorenz_surface(df, path):
    d = df[~df.is_test]; L = _layers(d, ("other",)); q = np.linspace(0, 100, 41); Z = []
    for l in L:
        s = np.sort(d[d.layer == l]["loc"].values)[::-1]; cs = np.cumsum(s)/s.sum()*100
        Z.append(np.interp(q, np.linspace(0, 100, len(s)), cs))
    Z = np.array(Z); X, Y = np.meshgrid(q, range(len(L))); fig, ax = _ax3()
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k", lw=.2, alpha=.9)
    ax.set_yticks(range(len(L))); ax.set_yticklabels(L, fontsize=7); ax.set_xlabel("top N% of files (largest first)")
    ax.set_zlabel("% of layer's code"); ax.set_title("Code concentration surface"); ax.view_init(28, -125); _fin(fig, path)

def exports_3d(df, path):
    d = df[~df.is_test & df.layer.isin(LAYER_ORDER)]; fig, ax = _ax3()
    for l, g in d.groupby("layer"): ax.scatter(g.n_imports, g.exports, g["loc"], s=14, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("imports in file"); ax.set_ylabel("exports in file"); ax.set_zlabel("LOC")
    ax.set_title("API surface: imports vs exports vs size"); ax.legend(fontsize=7, ncol=2); ax.view_init(24, -50); _fin(fig, path)

def dir_tree_3d(df, path, depth=6):
    T = collections.defaultdict(set); size = collections.Counter()
    for f, n in zip(df.file, df["loc"]):
        if not f.startswith(("packages/app/src", "packages/core/src")) or "/i18n/locales" in f: continue
        parts = f.split("/")[:-1][:depth]
        for i in range(1, len(parts)+1):
            size["/".join(parts[:i])] += n
            if i > 1: T["/".join(parts[:i-1])].add("/".join(parts[:i]))
    leaves = {}
    def cnt(n): leaves[n] = max(1, sum(cnt(c) for c in T[n])); return leaves[n]
    roots = [r for r in size if "/" not in r]; cnt(roots[0])
    pos = {}
    def place(n, a0, a1, dep):
        a = (a0+a1)/2; pos[n] = (dep*np.cos(a), dep*np.sin(a), -dep); s = a0
        for c in sorted(T[n]):
            w = (a1-a0)*leaves[c]/leaves[n]; place(c, s, s+w, dep+1); s += w
    place(roots[0], 0, 2*np.pi, 0); fig, ax = _ax3((11, 8))
    for p, cs in T.items():
        for c in cs: ax.plot(*zip(pos[p], pos[c]), color="gray", lw=.7, alpha=.6)
    for n, p in pos.items(): ax.scatter(*p, s=10+size[n]/150, color=plt.cm.viridis(-p[2]/depth), edgecolor="k", lw=.3, depthshade=False)
    ax.set_axis_off(); ax.set_title("Directory tree in 3D (depth = vertical, size = LOC)"); ax.view_init(18, 30); _fin(fig, path)

def arc_diagram_3d(df, e, path):
    L = _layers(df, ("other", "e2e", "tools")); lay = dict(zip(df.file, df.layer)); loc = df.groupby("layer")["loc"].sum()
    ang = {l: 2*np.pi*i/len(L) for i, l in enumerate(L)}; P = {l: np.array([np.cos(ang[l]), np.sin(ang[l]), 0]) for l in L}
    cnt = collections.Counter((lay[s], lay[d]) for s, d in e.itertuples(index=False) if lay[s] in L and lay[d] in L and lay[s] != lay[d])
    fig, ax = _ax3((10, 8)); t = np.linspace(0, 1, 40)
    for (a, b), n in cnt.items():
        h = .5 + np.linalg.norm(P[a]-P[b]); pts = np.outer(1-t, P[a]) + np.outer(t, P[b]); pts[:, 2] = 4*h*t*(1-t)
        ax.plot(*pts.T, color=PAL[a], lw=.5+np.log1p(n)*.9, alpha=.7)
    for l in L:
        ax.scatter(*P[l], s=40+loc[l]/60, color=PAL[l], edgecolor="k"); ax.text(*(P[l]*1.18), l, fontsize=8, ha="center")
    ax.set_axis_off(); ax.set_title("3D arc diagram: layer dependencies (arc colour = importer)"); ax.view_init(35, -50); _fin(fig, path)

def complexity_3d(df, c, path):
    d = df.merge(c[["file", "fan_in"]], on="file"); d = d[~d.is_test & d.layer.isin(LAYER_ORDER)]
    fig, ax = _ax3((11, 8))
    for l, g in d.groupby("layer"): ax.scatter(g["loc"], g.branches, g.fan_in, s=14, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("LOC"); ax.set_ylabel("branch tokens (complexity proxy)"); ax.set_zlabel("fan-in")
    ax.set_title("Hotspots: size vs complexity vs reuse"); ax.legend(fontsize=7, ncol=2); ax.view_init(24, -55); _fin(fig, path)

def cycles_3d(e, path, limit=3):
    G = nx.DiGraph(list(e.itertuples(index=False, name=None))); S = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    S = [s for s in S if len(s) > 1][:limit]; fig, ax = _ax3((11, 8)); cols = ["#d62728", "#1f77b4", "#2ca02c"]
    for k, s in enumerate(S):
        H = G.subgraph(s); P = nx.spring_layout(H.to_undirected(), dim=3, seed=k, k=.8)
        off = np.array([k*3.2, 0, 0])
        for a, b in H.edges:
            pa, pb = P[a]+off, P[b]+off; ax.plot(*zip(pa, pb), color=cols[k], alpha=.45, lw=.9)
        for n in H: ax.scatter(*(P[n]+off), s=45, color=cols[k], edgecolor="k", lw=.3, depthshade=False)
        ax.text(*(off+np.array([0, 0, 1.25])), f"cycle {k+1}: {len(s)} files", ha="center", fontsize=9)
    ax.set_axis_off(); ax.set_title("Import cycles in 3D (each cluster is one strongly connected group)"); _fin(fig, path)

def stacked_folders_3d(df, path, top=5):
    d = df[~df.is_test & ~df.layer.isin(["i18n", "other", "e2e", "tools"])].assign(sub=lambda x: x.file.map(_sub))
    L = _layers(d); fig, ax = _ax3((11, 8))
    for i, l in enumerate(L):
        g = d[d.layer == l].groupby("sub")["loc"].sum().sort_values(ascending=False)
        g = pd.concat([g.head(top), pd.Series({"rest": g.iloc[top:].sum()})]) if len(g) > top else g
        z = 0
        for k, (name, v) in enumerate(g.items()):
            ax.bar3d(i, 0, z, .7, .7, v, color=plt.cm.tab20c(k*4+i % 4), edgecolor="k", lw=.3, shade=True)
            if v > 1500: ax.text(i+.35, 0, z+v/2, name, fontsize=6, ha="center")
            z += v
    ax.set_xticks(np.arange(len(L))+.35); ax.set_xticklabels(L, rotation=40, fontsize=7); ax.set_yticks([]); ax.set_zlabel("LOC")
    ax.set_title("Layers stacked by sub-folder"); ax.view_init(24, -62); _fin(fig, path)

def fan_ranking_3d(c, path, top=15):
    d = c[~c.is_test].assign(t=lambda x: x.fan_in+x.fan_out).nlargest(top, "t").iloc[::-1]; i = np.arange(len(d)); fig, ax = _ax3((11, 8))
    ax.bar3d(i, 0, 0, .7, .7, d.fan_in.values, color="#4c78a8", shade=True); ax.bar3d(i, 1.2, 0, .7, .7, d.fan_out.values, color="#f58518", shade=True)
    ax.set_xticks(i+.35); ax.set_xticklabels([os.path.basename(f) for f in d.file], rotation=55, ha="right", fontsize=6)
    ax.set_yticks([.35, 1.55]); ax.set_yticklabels(["fan-in", "fan-out"]); ax.set_zlabel("import edges")
    ax.set_title("Most connected files"); ax.view_init(26, -62); _fin(fig, path)

def test_sibling_3d(df, path):
    known = set(df.file); src = df[~df.is_test & df.layer.isin(["fiddle", "main", "renderer", "shared", "ui", "ipc", "core"])]
    def has(f): b = os.path.splitext(f)[0]; return any(f"{b}.test{x}" in known for x in (".ts", ".tsx"))
    src = src.assign(t=src.file.map(has)); L = _layers(src); fig, ax = _ax3(); i = np.arange(len(L))
    for k, (flag, name, col) in enumerate([(True, "has sibling test", "#54a24b"), (False, "no sibling test", "#e45756")]):
        v = [((src.layer == l) & (src.t == flag)).sum() for l in L]; ax.bar3d(i-.4, k*1.2, 0, .8, .8, v, color=col, shade=True)
    ax.set_xticks(i); ax.set_xticklabels(L, rotation=40, fontsize=7); ax.set_yticks([.4, 1.6]); ax.set_yticklabels(["tested", "untested"], fontsize=7)
    ax.set_zlabel("source files"); ax.set_title("Sibling test files (heuristic: X.ts has X.test.ts)"); ax.view_init(26, -62); _fin(fig, path)

def chain_depth_3d(df, e, c, path):
    G = nx.DiGraph(list(e.itertuples(index=False, name=None))); C = nx.condensation(G); h = {}
    for n in reversed(list(nx.topological_sort(C))): h[n] = 1 + max((h[s] for s in C.successors(n)), default=-1)
    m = C.graph["mapping"]; d = c[~c.is_test & c.file.isin(m)].assign(depth=lambda x: x.file.map(lambda f: h[m[f]]))
    fig, ax = _ax3()
    for l, g in d.groupby("layer"):
        if l in PAL: ax.scatter(g.depth, g.fan_in, g["loc"], s=14, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("dependency depth (longest import chain below)"); ax.set_ylabel("fan-in"); ax.set_zlabel("LOC")
    ax.set_title("Import-chain depth"); ax.legend(fontsize=7, ncol=2); ax.view_init(24, -55); _fin(fig, path)

def matrix_surface(df, e, path):
    M = layer_matrix(df, e); L = _layers(df, ("other", "e2e", "tools")); Z = np.log1p(M.reindex(index=L, columns=L).values)
    X, Y = np.meshgrid(range(len(L)), range(len(L))); fig, ax = _ax3()
    ax.plot_surface(X, Y, Z, cmap="magma", edgecolor="k", lw=.3, alpha=.95)
    ax.set_xticks(range(len(L))); ax.set_xticklabels(L, rotation=40, fontsize=7); ax.set_yticks(range(len(L))); ax.set_yticklabels(L, fontsize=7)
    ax.set_xlabel("imported"); ax.set_ylabel("importer"); ax.set_zlabel("log(1 + edges)"); ax.set_title("Dependency matrix as a surface"); ax.view_init(32, -55); _fin(fig, path)

def branch_bins_3d(df3, path):
    d = df3[~df3.is_test]; L = _layers(d, ("other", "i18n")); Z = np.zeros((len(L), len(BIN_LABELS)))
    for i, l in enumerate(L):
        g = d[d.layer == l]; b = pd.cut(g["loc"], BINS, labels=False, right=False)
        for j in range(len(BIN_LABELS)):
            v = g[b == j].branch_density.mean(); Z[i, j] = 0 if np.isnan(v) else v
    X, Y = np.meshgrid(range(len(BIN_LABELS)), range(len(L))); fig, ax = _ax3()
    ax.bar3d(X.ravel()-.4, Y.ravel()-.4, 0, .8, .8, Z.ravel(), color=[PAL[L[i]] for i in Y.ravel()], shade=True)
    ax.set_xticks(range(len(BIN_LABELS))); ax.set_xticklabels(BIN_LABELS, rotation=35, fontsize=7); ax.set_yticks(range(len(L))); ax.set_yticklabels(L, fontsize=7)
    ax.set_zlabel("branch tokens per 100 LOC"); ax.set_title("Branch density by layer and file size"); ax.view_init(30, -60); _fin(fig, path)

def polar_towers(df, path, top=45):
    d = df[~df.is_test & ~df.layer.isin(["i18n", "other"])].assign(sub=lambda x: x.file.map(_sub))
    g = d.groupby(["layer", "sub"])["loc"].sum().reset_index().nlargest(top, "loc")
    g["o"] = g.layer.map({l: i for i, l in enumerate(LAYER_ORDER)}); g = g.sort_values(["o", "loc"], ascending=[True, False])
    a = np.linspace(0, 2*np.pi, len(g), endpoint=False); fig, ax = _ax3((10, 8))
    ax.bar3d(4*np.cos(a), 4*np.sin(a), 0, .45, .45, g["loc"].values, color=[PAL[l] for l in g.layer], shade=True)
    for ai, (_, r) in zip(a, g.iterrows()):
        if r["loc"] > 2500: ax.text(5.3*np.cos(ai), 5.3*np.sin(ai), r["loc"], f"{r.layer}/{r['sub']}", fontsize=6, ha="center")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zlabel("LOC"); ax.set_title("Biggest folders on a circular skyline"); ax.view_init(32, -45); _fin(fig, path)

def folder_scatter_3d(df, c, path):
    d = df[~df.is_test].merge(c[["file", "fan_in"]], on="file").assign(dir=lambda x: x.file.map(os.path.dirname))
    g = d.groupby("dir").agg(files=("file", "count"), loc=("loc", "sum"), fan=("fan_in", "mean"), layer=("layer", "first")); g = g[g.layer.isin(LAYER_ORDER)]
    fig, ax = _ax3()
    for l, x in g.groupby("layer"): ax.scatter(x.files, x["loc"], x.fan, s=20, color=PAL[l], label=l, alpha=.85)
    ax.set_xlabel("files in folder"); ax.set_ylabel("folder LOC"); ax.set_zlabel("mean fan-in"); ax.set_title("Folders in 3D")
    ax.legend(fontsize=7, ncol=2); ax.view_init(24, -55); _fin(fig, path)

def kmeans_pca_3d(F, path, k=4):
    X = X_of(F); F = F.copy(); F["cluster"] = KMeans(k, n_init=10, random_state=0).fit_predict(X); F = _pcs(F, X); ev = F.attrs["ev"]
    fig, ax = _ax3()
    for j in range(k):
        g = F[F.cluster == j]; ax.scatter(g.pc1, g.pc2, g.pc3, s=14, color=plt.cm.Set1(j), label=f"cluster {j} ({len(g)})", alpha=.85)
    ax.set_xlabel(f"PC1 {ev[0]:.0%}"); ax.set_ylabel(f"PC2 {ev[1]:.0%}"); ax.set_zlabel(f"PC3 {ev[2]:.0%}")
    ax.set_title("K-means clusters of files in PCA space"); ax.legend(fontsize=7); ax.view_init(22, -55); _fin(fig, path); return F

def anomaly_3d(F, path):
    X = X_of(F); F = _pcs(F.copy(), X); F["iso_score"] = IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X)
    fig, ax = _ax3(); sc = ax.scatter(F.pc1, F.pc2, F.pc3, c=F.iso_score, cmap="plasma", s=10+(F.iso_score.max()-F.iso_score)*120, alpha=.85)
    for r in F.nsmallest(6, "iso_score").itertuples(): ax.text(r.pc1, r.pc2, r.pc3, os.path.basename(r.file), fontsize=6)
    fig.colorbar(sc, ax=ax, shrink=.5, label="isolation score (low = unusual)"); ax.set_title("Isolation Forest: unusual files")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3"); ax.view_init(22, -55); _fin(fig, path); return F

def layer_classifier(F, path):
    d = _labelled(F).reset_index(drop=True); y = d.layer.values; cls = np.unique(y); Xm = d[FEATS].values; X = layer_features(d)
    rf = RandomForestClassifier(300, random_state=0, class_weight="balanced"); cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc_metrics = accuracy_score(y, cross_val_predict(rf, Xm, y, cv=cv)); P = cross_val_predict(rf, X, y, cv=cv, method="predict_proba"); pred = cls[P.argmax(1)]
    cm = pd.crosstab(pd.Series(y, name="actual"), pd.Series(pred, name="predicted")).reindex(index=cls, columns=cls, fill_value=0)
    fig, ax = _ax3(); n = len(cls); Xg, Yg = np.meshgrid(range(n), range(n))
    ax.bar3d(Xg.ravel()-.4, Yg.ravel()-.4, 0, .8, .8, cm.values.ravel(), color=plt.cm.YlGnBu(np.log1p(cm.values.ravel())/np.log1p(cm.values.max())), shade=True)
    ax.set_xticks(range(n)); ax.set_xticklabels(cls, rotation=40, fontsize=7); ax.set_yticks(range(n)); ax.set_yticklabels(cls, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_zlabel("files"); ax.set_title("Random Forest: predict a file's layer from its metrics (5-fold CV)")
    ax.view_init(30, -60); _fin(fig, path)
    sus = d.assign(predicted=pred, confidence=P.max(1)).query("layer != predicted").sort_values("confidence", ascending=False)[["file", "layer", "predicted", "confidence"]]
    imp = pd.Series(rf.fit(Xm, y).feature_importances_, index=FEATS).sort_values(ascending=False)
    return dict(acc=accuracy_score(y, pred), acc_metrics=acc_metrics, base=pd.Series(y).value_counts(normalize=True).max(), cm=cm, suspicious=sus, importance=imp)

def regression_3d(F, path):
    cols = ["loc_log", "fan_in", "fan_out", "exports", "n_imports"]; y = np.log1p(F.branches.values)
    pred = cross_val_predict(GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0), F[cols].values, y, cv=KFold(5, shuffle=True, random_state=0))
    F = F.assign(pred_branches=np.expm1(pred)); F["resid"] = F.branches - F.pred_branches; r2 = r2_score(y, pred); m = np.abs(F.resid).quantile(.95)
    fig, ax = _ax3(); sc = ax.scatter(F.branches, F.pred_branches, F["loc"], c=F.resid, cmap="coolwarm", vmin=-m, vmax=m, s=14, alpha=.85)
    fig.colorbar(sc, ax=ax, shrink=.5, label="actual - predicted branches"); ax.set_xlabel("actual branches"); ax.set_ylabel("predicted branches"); ax.set_zlabel("LOC")
    ax.set_title("Gradient boosting: complexity predicted from size and coupling"); ax.view_init(24, -55); _fin(fig, path); return F, r2

def mlp_compare(F, path):
    d = _labelled(F); X = StandardScaler().fit_transform(layer_features(d)); y = d.layer.values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=0)
    rows, curves = [], {}
    for h in [(8,), (32,), (64, 32), (128, 64, 32)]:
        m = MLPClassifier(h, max_iter=400, random_state=0).fit(Xtr, ytr); n = sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_)
        name = "MLP " + "-".join(map(str, h)); curves[name] = m.loss_curve_; rows.append(dict(model=name, parameters=n, epochs=m.n_iter_, test_acc=round(accuracy_score(yte, m.predict(Xte)), 3)))
    rf = RandomForestClassifier(300, random_state=0, class_weight="balanced").fit(Xtr, ytr); rows.append(dict(model="Random Forest (baseline)", parameters=np.nan, epochs=np.nan, test_acc=round(accuracy_score(yte, rf.predict(Xte)), 3)))
    fig, ax = _ax3()
    for i, (name, cv) in enumerate(curves.items()): ax.plot(np.arange(len(cv)), np.full(len(cv), i), cv, lw=1.8, label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("model"); ax.set_yticks(range(len(curves))); ax.set_yticklabels(list(curves), fontsize=6); ax.set_zlabel("training loss")
    ax.set_title("Neural networks learning to predict a file's layer"); ax.view_init(26, -60); _fin(fig, path); return pd.DataFrame(rows)

def autoencoder_3d(F, path):
    X = X_of(F); ae = NumpyAE([X.shape[1], 8, 3, 8, X.shape[1]]).fit(X); Z = ae.encode(X); err = ((ae.predict(X)-X)**2).mean(1)
    F = F.assign(z1=Z[:, 0], z2=Z[:, 1], z3=Z[:, 2], recon_err=err); fig, ax = _ax3()
    for l, g in F.groupby("layer"): ax.scatter(g.z1, g.z2, g.z3, s=8+g.recon_err*25, color=PAL[l], label=l, alpha=.8)
    ax.set_xlabel("latent 1"); ax.set_ylabel("latent 2"); ax.set_zlabel("latent 3"); ax.set_title("Autoencoder latent space (dot size = reconstruction error)")
    ax.legend(fontsize=7, ncol=2); ax.view_init(24, -55); _fin(fig, path); return F, ae

def import_embedding_3d(df, path):
    d = df[~df.is_test & df.layer.isin(MAIN_LAYERS)].reset_index(drop=True); docs = [" ".join(_tok(i) for i in imps) for imps in d.imports]
    tf = TfidfVectorizer(token_pattern=r"\S+", min_df=2); X = tf.fit_transform(docs); Z = TruncatedSVD(3, random_state=0).fit_transform(X)
    fig, ax = _ax3()
    for l in MAIN_LAYERS:
        k = (d.layer == l).values; ax.scatter(Z[k, 0], Z[k, 1], Z[k, 2], s=12, color=PAL[l], label=l, alpha=.8)
    ax.set_title("TF-IDF of import lists, projected to 3D (NLP-style embedding)"); ax.legend(fontsize=7, ncol=2); ax.view_init(22, -55); _fin(fig, path)
    return dict(files=d.file.tolist(), layers=d.layer.tolist(), X=X)

def priority_3d(F, path, top=15):
    d = F.nlargest(top, "priority").iloc[::-1]; comps = list(PRIO); w = pd.Series(PRIO)/sum(PRIO.values()); fig, ax = _ax3((11, 8)); base = np.zeros(len(d))
    for k, cn in enumerate(comps):
        h = (d[cn]*w[cn]).values; ax.bar3d(np.arange(len(d)), 0, base, .7, .7, h, color=plt.cm.Set2(k), shade=True, label=cn); base += h
    ax.set_xticks(np.arange(len(d))+.35); ax.set_xticklabels([os.path.basename(f) for f in d.file], rotation=55, ha="right", fontsize=6); ax.set_yticks([])
    ax.set_zlabel("priority score"); ax.set_title("Review priority: which signals put each file on the list"); ax.legend(fontsize=7, loc="upper left"); ax.view_init(24, -62); _fin(fig, path)

def tsne_3d(F, path):
    d = _labelled(F); Z = TSNE(3, perplexity=30, random_state=0, init="pca").fit_transform(layer_features(d)); fig, ax = _ax3()
    for l in MAIN_LAYERS:
        k = (d.layer == l).values
        if k.any(): ax.scatter(Z[k, 0], Z[k, 1], Z[k, 2], s=14, color=PAL[l], label=l, alpha=.85)
    ax.set_title("t-SNE (3D) of metrics + import vocabulary"); ax.legend(fontsize=7, ncol=2); ax.view_init(22, -55); _fin(fig, path)

def learning_curves_3d(F, path):
    d = _labelled(F); X = StandardScaler().fit_transform(layer_features(d)); y = d.layer.values; cv = StratifiedKFold(5, shuffle=True, random_state=0)
    models = {"Logistic regression": LogisticRegression(max_iter=3000), "Random Forest": RandomForestClassifier(200, random_state=0, class_weight="balanced"),
              "MLP 64-32": MLPClassifier((64, 32), max_iter=300, random_state=0)}
    fig, ax = _ax3(); rows = []
    for i, (n, m) in enumerate(models.items()):
        ts, _, te = learning_curve(m, X, y, train_sizes=np.linspace(.2, 1, 5), cv=cv, scoring="accuracy"); ax.plot(ts, np.full(len(ts), i), te.mean(1), marker="o", lw=2)
        rows.append(dict(model=n, **{f"n={t}": round(v, 3) for t, v in zip(ts, te.mean(1))}))
    ax.set_xlabel("training files"); ax.set_yticks(range(len(models))); ax.set_yticklabels(list(models), fontsize=7); ax.set_zlabel("CV accuracy")
    ax.set_title("Learning curves: does more data help?"); ax.view_init(24, -60); _fin(fig, path); return pd.DataFrame(rows)
