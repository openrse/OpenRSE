# Paper examples

Each script implements a paper method and includes its default HSTU / Beauty configuration in `TASK`. Follow the repository setup instructions first and configure `OPENRSE_API_KEY`, `OPENRSE_API_BASE` (for a compatible endpoint), and `OPENRSE_MODEL`.

From the repository root, validate the configuration and then start an experiment:

```bash
python examples/run_evorec.py --check
python examples/run_evorec.py --model "$OPENRSE_MODEL"
```

Replace `run_evorec.py` with `run_recharness.py`, `run_recrsi.py`, `run_virtualmle.py`, `run_self_evolverec.py`, `run_tbye.py`, `run_sers.py`, or `run_dualevolve.py`. No external YAML is required; edit `TASK` in the chosen script to change the experiment settings. Use `--run-dir runs/my-experiment` to choose an output directory; `--check` validates method configuration without running training.

## Contributors and original proposals

These contributions informed the standalone examples. The links preserve the original designs and discussions, including earlier versions that differed from the current scripts.

| Adaptation | Contributor | Original proposal |
| --- | --- | --- |
| RecRSI and EvoRec (early exploration) | [Ray-Tiann](https://github.com/Ray-Tiann) | [#2](https://github.com/openrse/OpenRSE/pull/2) |
| [RecRSI](run_recrsi.py) and [DualEvolve](run_dualevolve.py) | [duwang-ustc](https://github.com/duwang-ustc) | [#3](https://github.com/openrse/OpenRSE/pull/3) |
| [RecHarness](run_recharness.py) and [VirtualMLE](run_virtualmle.py) | [yejinix](https://github.com/yejinix) | [#5](https://github.com/openrse/OpenRSE/pull/5) |
| [SERS](run_sers.py) and [Self-EvolveRec](run_self_evolverec.py) | [wwya811](https://github.com/wwya811) | [#6](https://github.com/openrse/OpenRSE/pull/6) |
| [Try Before You Evolve](run_tbye.py) and [EvoRec](run_evorec.py) | [Ray-Tiann](https://github.com/Ray-Tiann) | [#7](https://github.com/openrse/OpenRSE/pull/7) |
