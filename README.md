# fiddle-insight

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Architecture analysis for an [Electron Fiddle](https://github.com/electron/fiddle) checkout: layers, import graph, coupling, import cycles, rule checks from `CLAUDE.md`, **25 diagrams** (most of them 3D), plus **10 more machine-learning figures** with `--ml` (35 in total), and machine-learning / deep-learning experiments on the code structure.

| Architecture blocks | Code city | Import graph |
|---|---|---|
| ![architecture](architecture.png) | ![city](code_city.png) | ![graph](import_graph.png) |

| Import cycles | Layer arcs | Review priority |
|---|---|---|
| ![cycles](cycles.png) | ![arcs](arc_diagram.png) | ![priority](priority.png) |

## Install

```bash
git clone https://github.com/hskhalsa1990/fiddle-insight && cd fiddle-insight
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib networkx scikit-learn
```

## Use

```bash
# folder or .zip of a Fiddle checkout
python cli.py analyze path/to/fiddle --out report/          # 25 diagrams + report
python cli.py analyze path/to/fiddle --out report/ --ml     # + 10 machine-learning figures
```

`report/` contains `report.md` (summary, rule checks, recommendations), `summary.json` (diff it between commits) and `figures/*.png`. A diagram that fails is listed under "Skipped" instead of aborting the run.

The single-file notebook [`fiddle_architecture.ipynb`](fiddle_architecture.ipynb) contains the same code, all diagrams and their outputs. Set `SRC` in its second code cell to your checkout or zip. It is generated, do not edit it by hand (see [CONTRIBUTING](CONTRIBUTING.md)).

## What it found (Fiddle snapshot used for development)

706 TypeScript files, 83,159 lines, 1,474 internal imports.

- `fiddle/` and `renderer/` never import `electron`, as `CLAUDE.md` requires.
- 4 imports go from `renderer/` into `main/versions/releases.ts`, which crosses the stated boundary. These are flagged for review, not proven defects.
- 3 import cycles (12, 5 and 4 files), e.g. the `main/*/ipc.ts` files with `services.ts` and `window.ts`.

### Machine learning: what to trust

- A Random Forest predicting a file's layer from size, coupling and complexity alone scored **0.38 accuracy, no better than guessing the majority layer (0.39)**. Adding the vocabulary of what each file imports raises it to **0.80** (5-fold CV).
- Gradient boosting predicts branch counts with cross-validated R² of about 0.65.
- The "review first" ranking blends five percentile signals with equal weights. It is a reading order, not a quality score.
- With a few hundred files these are exploratory results, not statistical claims.

## Limits

- Expects the Fiddle layout `packages/app/src/<layer>/` and `packages/core/src/`. Other layouts exit with an error (generic layouts are not supported yet).
- Imports are found with a regular expression, not a TypeScript parser: path aliases and type-only imports are not distinguished.
- "Complexity" is a count of branching tokens, a rough proxy for cyclomatic complexity.
- The "sibling test" diagram only checks that `X.test.ts(x)` exists next to `X.ts(x)`. It is not test coverage.
- Deep learning uses scikit-learn MLPs and a NumPy autoencoder. A PyTorch cell exists in the notebook but is optional and only runs if `torch` is installed.
- Developed and tested on Python 3.12. Works on Python 3.10 or newer.

## Develop

```bash
python -m unittest discover -s . -p "test_*.py" -v
python build_notebook.py --src path/to/fiddle-main.zip        # regenerate the notebook
```

## Layout

Everything is in one flat folder (no subfolders):

```
analysis.py            data, metrics, features
diagrams.py            3D + model figures
report.py              report writer
cli.py                 entry point
test_*.py, helpers.py  unit tests on a synthetic repo with planted violations and a known cycle
build_notebook.py      generates fiddle_architecture.ipynb
*.png                  README diagrams
```

## License

MIT, see [LICENSE](LICENSE). This project analyses Electron Fiddle but does not include it.
