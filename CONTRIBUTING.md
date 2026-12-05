# Contributing

1. `python -m venv .venv && source .venv/bin/activate && pip install numpy pandas matplotlib networkx scikit-learn`
2. Run the tests: `python -m unittest discover -s . -p "test_*.py" -v`
3. The notebook is **generated**. Edit `analysis.py / diagrams.py` (or the cells in `build_notebook.py`), then regenerate:
   `python build_notebook.py --src /path/to/fiddle-main.zip`
   Use `--no-run` for a notebook without outputs (small diffs, no analysed repo needed).
4. New diagram: add a function to `diagrams.py`, register it in `report.py` and add a cell in `build_notebook.py`.
5. Keep numbers honest: if a model is no better than the baseline, the notebook should say so.
