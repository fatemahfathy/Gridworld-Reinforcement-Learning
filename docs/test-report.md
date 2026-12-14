# Test report

`python -m unittest discover -s tests -v` ran 39 tests and all 39 passed
(Linux, Python 3.13, a fresh install from `requirements.txt`).

The full evaluation, `python evaluate.py`, ran 6,000 episodes using the trained
policies for seeds 0–4. Results are in `results/robustness/` and discussed in
[report.md](report.md).
