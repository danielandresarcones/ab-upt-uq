# Does an AB-UPT surrogate know when it is wrong?

Uncertainty-aware [AB-UPT](https://arxiv.org/abs/2502.09692) surrogate for 2D linear
elasticity across geometries, trained with Emmi AI's
[Noether](https://github.com/Emmi-AI/noether) framework. Work in progress.

## Setup

```bash
mamba env create -f environment.yml
conda activate abupt-uq
pre-commit install
snakemake --cores 4 --configfile config/smoke.yaml   # CPU smoke run
```

## Development workflow

* `main` is always green; work happens on `feat/*`, `fix/*`, `chore/*` branches merged
  with `--no-ff` (pull requests once pushed to GitHub).
* `pre-commit` runs ruff (lint + format) and snakefmt; CI (`.github/workflows/ci.yml`)
  runs pre-commit, pytest and the smoke pipeline on CPU.
* Interfaces between pipeline stages are specified in [docs/contracts.md](docs/contracts.md).

## License

Our code is MIT-licensed (see [LICENSE](LICENSE)). It depends on, but does not vendor,
**Noether**, which is released under the Emmi AI Non-Production License (research use
only; see the Noether repository for terms).
