# Paper examples

Each script implements a paper method and includes its default HSTU / Beauty configuration in `TASK`. Follow the repository setup instructions first and configure `OPENRSE_API_KEY`, `OPENRSE_API_BASE` (for a compatible endpoint), and `OPENRSE_MODEL`.

From the repository root, validate the configuration and then start an experiment:

```bash
python examples/run_evorec.py --check
python examples/run_evorec.py --model "$OPENRSE_MODEL"
```

Replace `run_evorec.py` with `run_recharness.py`, `run_recrsi.py`, `run_virtualmle.py`, `run_self_evolverec.py`, `run_tbye.py`, `run_sers.py`, or `run_dualevolve.py`. No external YAML is required; edit `TASK` in the chosen script to change the experiment settings. Use `--run-dir runs/my-experiment` to choose an output directory; `--check` validates method configuration without running training.
