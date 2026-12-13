# Applying this contribution

These files are intended for the `fatemah/q-learning` feature branch based on
`kassab/gridworld-environment` (the environment implementation currently in
PR #12). Copy the files into the matching repository paths, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest tests.test_q_learning -v
python -m agents.q_learning --episodes 10000 --seeds 0 1 2 3 4
```

The README/report describe the environment API in PR #12. Do not merge the
report's pending results table as measured results; populate it after the
shared evaluator has all three algorithms' five policies.
