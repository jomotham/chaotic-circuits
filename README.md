# Chaotic Circuits
Data processing and figure creation for the HMC Ad Lab chaotic circuits experiment.

## Development
Use [uv](https://docs.astral.sh/uv/) for Python package management. [ruff](https://docs.astral.sh/ruff/) and [ty](https://docs.astral.sh/ty/) are included as dev dependencies for linting and typechecking. ty will automatically apply upon syncing, and ruff can be used in Jupyter notebook cells with the context menu.

```sh
# Sync packages
cd /path/to/chaotic-circuits
uv sync
```

```sh
# Manually run linting + formatting + typechecking
uv run ruff check
uv run ruff format
uv run ty check
```
