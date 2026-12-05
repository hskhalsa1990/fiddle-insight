"""Data side of fiddle-insight: scan a repo, build the import graph, compute metrics, rule checks and ML features."""

import collections
import networkx as nx
import numpy as np
import os
import pandas as pd
import re
import tempfile
import zipfile
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


IMPORT_RE = re.compile(r"""(?:import|export)\s[^'"]*?from\s+['"]([^'"]+)['"]|import\(\s*['"]([^'"]+)['"]\s*\)|import\s+['"]([^'"]+)['"]""")

EXTS = (".ts", ".tsx", ".mts")

def layer_of(rel):
    p = rel.replace("\\", "/")
    if p.startswith("packages/core/"): return "core"
    m = re.match(r"packages/app/(src|e2e|tools)/([^/]+)", p)
    if m:
        return m.group(2) if m.group(1) == "src" else m.group(1)
    return "other"

def collect(root):
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix in EXTS and "node_modules" not in p.parts and ".yarn" not in p.parts]
    rows = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        text = p.read_text(errors="ignore")
        imps = [a or b or c for a, b, c in IMPORT_RE.findall(text)]
        rows.append(dict(file=rel, layer=layer_of(rel), loc=text.count("\n") + 1,
                         is_test=bool(re.search(r"(\.test\.|\.e2e\.|/tests?/)", rel)), imports=imps))
    return pd.DataFrame(rows)

def resolve(df, root):
    """Turn relative imports into file->file edges; collect external packages."""
    known = set(df.file)
    edges, ext = [], []
    for r in df.itertuples():
        base = os.path.dirname(r.file)
        for imp in r.imports:
            if imp.startswith("."):
                t = os.path.normpath(os.path.join(base, imp)).replace("\\", "/")
                for cand in (t, t + ".ts", t + ".tsx", t + ".mts", t + "/index.ts", t + "/index.tsx"):
                    if cand in known:
                        edges.append((r.file, cand)); break
            else:
                ext.append((r.file, imp if imp.startswith("@") is False else "/".join(imp.split("/")[:2]), r.layer))
    e = pd.DataFrame(edges, columns=["src", "dst"])
    x = pd.DataFrame(ext, columns=["file", "pkg", "layer"])
    x["pkg"] = x.pkg.str.split("/").str[0].where(~x.pkg.str.startswith("@"), x.pkg)
    return e, x

def layer_matrix(df, e):
    lay = dict(zip(df.file, df.layer))
    m = collections.Counter((lay[s], lay[d]) for s, d in e.itertuples(index=False))
    names = sorted(df.layer.unique())
    return pd.DataFrame([[m[(a, b)] for b in names] for a in names], index=names, columns=names)

def rule_checks(df, e, x):
    """Checks for rules stated in CLAUDE.md."""
    out = []
    bad = x[(x.pkg == "electron") & x.file.str.startswith("packages/app/src/fiddle/")]
    out.append(("fiddle/ must not import electron", len(bad), sorted(set(bad.file))))
    bad = x[(x.pkg == "electron") & x.file.str.startswith("packages/app/src/renderer/")]
    out.append(("renderer must not import electron", len(bad), sorted(set(bad.file))))
    lay = dict(zip(df.file, df.layer))
    cross = [(s, d) for s, d in e.itertuples(index=False) if lay[s] == "renderer" and lay[d] == "main"]
    out.append(("renderer must not import main", len(cross), [f"{s} -> {d}" for s, d in cross]))
    return out

LAYER_ORDER = ["ui", "renderer", "preload", "ipc", "shared", "main", "fiddle", "i18n", "core", "e2e", "tools", "other"]

def open_repo(src):
    """Accept a folder or a .zip; return the folder containing the repo."""
    src = Path(src)
    if src.is_dir(): return src
    tmp = Path(tempfile.mkdtemp()); zipfile.ZipFile(src).extractall(tmp)
    kids = [p for p in tmp.iterdir() if p.is_dir()]
    return kids[0] if len(kids) == 1 else tmp

def coupling(df, e):
    """Per-file fan-in / fan-out and instability I = out/(in+out)."""
    fo = e.groupby("src").size(); fi = e.groupby("dst").size()
    c = df[["file", "layer", "loc", "is_test"]].set_index("file")
    c["fan_out"] = fo.reindex(c.index).fillna(0).astype(int); c["fan_in"] = fi.reindex(c.index).fillna(0).astype(int)
    c["instability"] = c.fan_out / (c.fan_in + c.fan_out).replace(0, np.nan)
    return c.reset_index()

def cycles(e, limit=15):
    G = nx.DiGraph(list(e.itertuples(index=False, name=None)))
    sccs = [s for s in nx.strongly_connected_components(G) if len(s) > 1]
    return sorted(sccs, key=len, reverse=True)[:limit]

def _layers(df, skip=()):
    return [l for l in LAYER_ORDER if l in set(df.layer) and l not in skip]

BINS = [0, 50, 100, 200, 400, 800, 1600, 10**9]

BIN_LABELS = ["<50", "50-100", "100-200", "200-400", "400-800", "800-1.6k", ">1.6k"]

def add_metrics(df):
    df = df.copy(); df["n_imports"] = df.imports.map(len)
    return df

def add_exports(df, root):
    df = add_metrics(df)
    df["exports"] = [len(re.findall(r"^export\s", (Path(root) / f).read_text(errors="ignore"), re.M)) for f in df.file]
    return df

BRANCH_RE = re.compile(r"\b(if|for|while|case|catch)\b|&&|\|\||\?\?|\?(?=[^.?:])")

def add_complexity(df, root):
    """Cheap cyclomatic proxy: count branching tokens per file."""
    df = add_exports(df, root)
    df["branches"] = [len(BRANCH_RE.findall((Path(root) / f).read_text(errors="ignore"))) for f in df.file]
    df["branch_density"] = df.branches / df["loc"].clip(lower=1) * 100
    return df

def summary(df, e, ext, c, cy, rules):
    src = df[~df.is_test]; tst = df[df.is_test]; out = {}
    out["files"] = len(df); out["LOC"] = int(df["loc"].sum()); out["test LOC / source LOC"] = float(round(tst["loc"].sum()/max(1, src["loc"].sum()), 2))
    out["internal imports"] = len(e); out["import cycle groups"] = len(cy)
    out["rule hits"] = {n: k for n, k, _ in rules if k}; out["avg fan-out (source)"] = float(round(c[~c.is_test].fan_out.mean(), 1))
    return out

def recommendations(df, c, cy, rules):
    r = []
    for n, k, hits in rules:
        if k: r.append(f"Rule '{n}': {k} import(s), e.g. {hits[0]}. Move the shared bit to shared/ or expose it via IPC.")
    for s in cy[:3]: r.append(f"Break the {len(s)}-file import cycle containing {sorted(s)[0]}: extract the common types to a leaf module.")
    h = c[~c.is_test & (c["loc"] > 200)].assign(score=lambda d: d.fan_in*d.fan_out).nlargest(3, "score")  # skip small barrel files
    for x in h.itertuples(): r.append(f"Hotspot {x.file}: fan-in {x.fan_in}, fan-out {x.fan_out}, {x.loc} LOC. Consider splitting.")
    big = df[~df.is_test].nlargest(3, "loc")
    for x in big.itertuples(): r.append(f"Largest file {x.file} ({x.loc} LOC): check for separable responsibilities.")
    return r

def _sub(f):
    p = f.split("/")
    if f.startswith("packages/app/src/"): return p[4] if len(p) > 5 else "(root)"
    if f.startswith("packages/core/src/"): return p[3] if len(p) > 4 else "(root)"
    return "(root)"

MAIN_LAYERS = ["core", "fiddle", "main", "shared", "ipc", "preload", "renderer", "ui"]

FEATS = ["loc_log", "fan_in", "fan_out", "branches", "branch_density", "exports", "n_imports"]

def feature_table(df3, c):
    d = df3.merge(c[["file", "fan_in", "fan_out"]], on="file"); d = d[~d.is_test & d.layer.isin(MAIN_LAYERS)].copy()
    d["loc_log"] = np.log1p(d["loc"]); return d.reset_index(drop=True)

def X_of(F):
    X = F[FEATS].astype(float).copy()
    for col in FEATS:
        if col not in ("loc_log", "branch_density"): X[col] = np.log1p(X[col].clip(lower=0))
    return StandardScaler().fit_transform(X)

def _pcs(F, X):
    if "pc1" not in F:
        p = PCA(3, random_state=0); Z = p.fit_transform(X); F[["pc1", "pc2", "pc3"]] = Z; F.attrs["ev"] = [float(x) for x in p.explained_variance_ratio_]
    return F

def _labelled(F, minn=5):
    vc = F.layer.value_counts(); keep = vc[vc >= minn].index; return F[F.layer.isin(keep)]

def layer_features(d, n=30):
    """Scaled structural metrics + SVD of TF-IDF over each file's import list (what it imports)."""
    docs = [" ".join(_tok(i) for i in imps) for imps in d.imports]
    S = TruncatedSVD(n, random_state=0).fit_transform(TfidfVectorizer(token_pattern=r"\S+", min_df=2).fit_transform(docs))
    return np.hstack([X_of(d), S])

class NumpyAE:
    """Small autoencoder (tanh hidden layers, linear latent/output) with Adam, pure NumPy."""
    def __init__(self, sizes, seed=0):
        r = np.random.default_rng(seed); self.W = [r.normal(0, np.sqrt(1/a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]; self.lin = {1, len(self.W)-1}
    def _fwd(self, X):
        a = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)): z = a[-1] @ W + b; a.append(z if i in self.lin else np.tanh(z))
        return a
    def fit(self, X, epochs=2000, lr=.01):
        m = [np.zeros_like(p) for p in self.W+self.b]; v = [np.zeros_like(p) for p in self.W+self.b]; self.loss = []; L = len(self.W)
        for t in range(1, epochs+1):
            a = self._fwd(X); d = 2*(a[-1]-X)/X.size; gW, gb = [None]*L, [None]*L
            for i in reversed(range(L)):
                gW[i] = a[i].T @ d; gb[i] = d.sum(0)
                if i > 0: d = d @ self.W[i].T; d = d if (i-1) in self.lin else d*(1-a[i]**2)
            for k, (p, g) in enumerate(zip(self.W+self.b, gW+gb)):
                m[k] = .9*m[k]+.1*g; v[k] = .999*v[k]+.001*g*g; p -= lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
            self.loss.append(float(((a[-1]-X)**2).mean()))
        return self
    def encode(self, X): return self._fwd(X)[2]
    def predict(self, X): return self._fwd(X)[-1]

def _tok(imp):
    if imp.startswith("."): return "rel_" + re.sub(r"\W", "_", os.path.splitext(imp.rstrip("/").split("/")[-1])[0])
    p = imp.split("/"); return "pkg_" + re.sub(r"\W", "_", "/".join(p[:2]) if imp.startswith("@") else p[0])

def similar_files(res, file, k=5):
    i = res["files"].index(file); nn = NearestNeighbors(n_neighbors=k+1, metric="cosine").fit(res["X"]); dist, idx = nn.kneighbors(res["X"][i])
    return pd.DataFrame([dict(file=res["files"][j], layer=res["layers"][j], cosine_distance=round(float(x), 3)) for x, j in zip(dist[0][1:], idx[0][1:])])

PRIO = {"unusual": 1.0, "complexity_gap": 1.0, "ae_error": 1.0, "coupling": 1.0, "size": 1.0}

def refactor_priority(F):
    """Blend five signals (percentile ranks) into one review-priority score. Weights are a judgement call: edit PRIO."""
    comp = pd.DataFrame({"unusual": (-F.iso_score).rank(pct=True), "complexity_gap": F.resid.rank(pct=True), "ae_error": F.recon_err.rank(pct=True),
                         "coupling": (F.fan_in*F.fan_out).rank(pct=True), "size": F["loc"].rank(pct=True)})
    w = pd.Series(PRIO); F = F.copy(); F[list(comp)] = comp; F["priority"] = (comp*w).sum(1)/w.sum(); return F
