# TV Viewing Estimation from Survey Data

Estimating what the US population watches on TV from a sample that is not perfectly representative,
using American Time Use Survey (ATUS) microdata from 2021 to 2023. The project covers survey
integration in PySpark, bias correction by raking, imputation, data fusion and small-area estimation.

> Work in progress. See [docs/PLAN.md](docs/PLAN.md) and [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

## Setup
Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and JDK 17 or 21. On macOS the JDK is
picked up automatically via `/usr/libexec/java_home`; elsewhere set `JAVA_HOME`.

```bash
uv sync
uv run pre-commit install
uv run pytest
```
