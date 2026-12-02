"""Run the comparison with private CPU fixtures and a thread executor.

Fixture columns are independent and retain their ordered reduction. Threads
use the host builder's own functions without the interprocess semaphore that
a read-only shared-memory mount cannot supply. All fixture writes belong to
the job-local cache; the fit and its stopping criterion are unmodified.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path

import compare_steps


def main():
    from nova.jax.config import configure_dtypes

    configure_dtypes()
    from scripts.analytic_oracle_fixtures import measure as fixture

    # shards of one allocation share the machine-cache mirror, so each process
    # takes its own fixture directory rather than racing on one name
    root = Path(os.environ["NOVA_MACHINE_CACHE_ROOT"]) / f"cpu-fixtures-{os.getpid()}"
    root.mkdir()
    oracle = root / "oracle"
    oracle.mkdir()
    os.environ["XDG_DATA_HOME"] = str(root)
    os.environ["NOVA_ANALYTIC_ORACLE_CACHE"] = str(oracle)

    @contextmanager
    def executor(workers=None):
        count = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        with ThreadPoolExecutor(
            max_workers=count if workers is None else workers
        ) as pool:
            yield pool

    fixture.polygon_analytic_flux_moment_executor = executor
    print(f"CPU_FIXTURES cache={root} executor=threads", flush=True)
    return compare_steps.main()


if __name__ == "__main__":
    raise SystemExit(main())
