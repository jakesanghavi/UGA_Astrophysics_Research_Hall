# AGENTS.md

Guidance for AI coding agents working in this repository.

## Avoiding AI fluff

Do not add AI fluff in code, comments, or docs. No filler comments that restate
the next line. No "this function does X" text that only repeats the name. No
emoji, hedging, marketing language, or unsolicited README polish. Comments
exist for non-obvious constraints (crash retries, process-pool `chdir`, Fortran
namelist order). Docs state commands, switches, and file names. Match the tone
of nearby files.

## Repository overview

Astrophysics/astrobiology research code (UGA, Dr. Cassandra Hall's group).

- `prod_job/` — **the only code that is actually run in production.** Everything
  else in the repo is scratch work / exploratory analysis and should be treated
  as secondary.
- `N_Body_Simulator/` + `n_body_simulator.py` — standalone N-body simulator
  (pure Python + NumPy/AstroPy).
- `vegetation_modeling/`, `Sapelo2/`, and the various top-level plotting scripts
  are scratch / earlier iterations of the `prod_job` pipeline.

How to run production vs diagnostic grids, and how to switch atmosphere,
physics, and mass: `RUN_INSTRUCTIONS.md`. Atmosphere physics and SIMBA:
`ATMOSPHERES.md`.

## Environment

The Cloud Agent environment is repo-managed via `.cursor/environment.json`, which
runs `.cursor/install.sh`. That script:

1. Installs the system toolchain required to compile ExoPlaSim's Fortran climate
   model: `gcc`, `g++`, `gfortran`, and OpenMPI.
2. Creates a `.venv/` virtual environment and installs `requirements.txt`.
3. Pre-compiles ExoPlaSim's `pyfft` postprocessor. Elsewhere, if
   `import exoplasim.pyfft` fails, every run "crashes" in postprocessing;
   build it with `python -c "import exoplasim; exoplasim.compile_pyfft()"`
   (on macOS with `SDKROOT` set).

Python dependencies live in the virtual environment. Always activate it first:

```bash
source .venv/bin/activate
```

`exoplasim` compiles the PlaSim model the first time a model of a given
resolution/CPU count is run; subsequent runs reuse the compiled binary.

## Running the production job

`prod_job/run_job.sh` is a **SLURM batch script for the Sapelo2 HPC cluster**
(`#SBATCH`, `module load`, and a cluster-specific virtualenv path). It will not
run as-is on a local machine or in the Cloud Agent VM — those `module` commands
don't exist here. On the cluster, submit it with `sbatch run_job.sh`.

The batch script runs `python run_model.py` **once** (deliberately not under
`srun`): exoplasim launches its own `mpiexec -np NCPUS` per planet, and the
driver's process pool runs several planets concurrently. Running under `srun`
with multiple tasks would instead start one full copy of the sweep per task,
oversubscribing cores and clobbering shared output. The script sizes parallelism
from the allocation by exporting `EXOPLASIM_NCPUS` and `EXOPLASIM_WORKERS`
(= cores / NCPUS), which `model_helpers` reads. Keep `WORKERS * NCPUS <=`
allocated cores.

To run the pipeline locally, invoke `run_model.py` directly with the project
virtualenv:

```bash
source .venv/bin/activate
cd prod_job
python run_model.py
```

(`prod_job/5interpolated_seiss_1E9.dat`, the isochrone `run_model.py` reads at
runtime, is committed, so no copy step is needed.)

### Run modes and the Earth reference

`run_model.py` has `RUN_MODE` and a `RUN_CONFIGS` list. Each list entry is one
atmosphere sweep; they run in order (default: four `n2` mass_only sweeps,
mass-scaled pressure with each CO2 scaling, then fixed 1 bar as a control;
see `ATMOSPHERES.md` "Surface pressure").

- `"normal"` — the full sweep over stellar masses (`MSTARS`) and each star's
  habitable-zone distances. Output: `16cpus_test_<mass>_normal_<atmos>.json`
  (plus `_<physics>` when physics is not earth).
- `"mass_only"` — vary planet mass only; every planet sits at 1 AU around a
  1 solar-mass star, which is the present-day Sun (1 L☉, 5772 K, 1361 W/m²;
  other stellar masses use the 4 Gyr table in `model_helpers.py`). Output: `16cpus_test_<mass>_massonly_<atmos>.json`.
  Non-default scaling adds `_pmass_co2mix` / `_pmass_co2pp` / `_pmass_co2area`
  (or `_pfix_...`).

Regardless of `RUN_MODE`, every run first computes an **Earth reference**
(1 Earth-mass planet at 1 AU around a 1 solar-mass star) and stores it in
`earth_reference.json`, giving a known-normal point to compare against. Its
workdir has a `ref_` prefix so the sweep's 1 M⊕ run does not overwrite it.

Each JSON entry is `[avg, tot, startemp, flux, area_avg, planet_total]`.
`avg` / `tot` count every land grid cell equally, so `tot` is `avg` times the
land-cell count and ignores planet size. `area_avg` weights cells by
cos(latitude) (kg C m⁻² s⁻¹); `planet_total` is `area_avg` times land area,
4πR² × land fraction (Pg C yr⁻¹). `backfill_area_gpp.py` adds the last two to
older JSON from each run's final-year NetCDF, skipping any workdir whose
output no longer matches the stored `avg`.

### Plotting

`plot_veg_by_params.py` (run from `prod_job/`) discovers `16cpus_test_*.json`
files, groups them by run mode / mix / physics / scenario, and writes
`gpp_<mode>_<atmos>_<physics>[_<scenario>][_scale]_<perarea|total>.png`
(`--metric cells` gives the old unsuffixed land-cell sum). Crashed (`null`)
points plot as zero; entries missing a metric get no bar. Use `--atmos` / `--mode` / `--physics` to plot one regime, or `--list`
to show what is on disk. See `RUN_INSTRUCTIONS.md`.

## Testing

**The production code is slow.** A full `run_model.py` sweeps every mass ratio in
`MASS_RATIOS` × every star in `MSTARS` × 3 habitable-zone distances, each running
`N_YEARS` sequential ExoPlaSim years. Do **not** run the full grid to smoke-test.

For a quick end-to-end test, shrink the workload rather than editing the
committed source, e.g. from a throwaway script:

```python
import model_helpers as mh
mh.N_YEARS = 1                       # one model year instead of 5
mh.MSTARS = [1.0]                    # one star instead of five
mh.calc_hz_percentiles = lambda m: [mh.calc_hz_percentiles(m)[1]]  # one HZ distance
mh.model_fun(1.0, resolution="T21")  # one mass ratio
```

A single T21 ExoPlaSim year takes on the order of a couple of minutes.

## Performance (prod_job)

The pipeline is sped up in two functionally-equivalent ways:

- Grid-level parallelism: `model_helpers.WORKERS` controls how many independent
  grid points run at once, each in its own worker process (ExoPlaSim uses
  process-wide `os.chdir`, so concurrency must be process-based, not threads).
  Keep `WORKERS * NCPUS <= physical cores` (e.g. `WORKERS=2`, `NCPUS=4` on an
  8-core M1). `WORKERS=1` restores fully sequential behavior. When `WORKERS > 1`,
  runs launch with `mpiexec --bind-to none` so concurrent `mpiexec` invocations
  don't pin to the same cores (otherwise parallel is *slower*, not faster).
  `mass_only` has one grid point per mass, so `run_model.py` runs the masses
  concurrently instead. If any mass needs a PlaSim compile
  (`model_helpers.build_requirements` vs the build stamps), the heaviest such
  mass runs alone first so workers never compile at once; otherwise every
  mass starts in parallel. Workdirs include the scaling scenario and mass
  token so concurrent runs never share one.
- Fewer subprocess/postprocess passes: all `N_YEARS` run in a single subprocess,
  and intermediate years skip pyburn postprocessing (only the final year, which
  is the only one inspected, is postprocessed).

Because `model_fun` uses a process pool, `run_model.py` guards its sweep with
`if __name__ == "__main__":` — required so macOS `spawn` workers don't re-run it.

Note: ExoPlaSim (dynamic vegetation + chaotic climate) is **not deterministic**
run-to-run — repeating an identical run varies the vegetation output by several
percent. Exact bit-reproducibility is not expected; compare results
distributionally, not by exact equality.

### Crash handling

Low-gravity planets (small mass) at high insolation (close to the star) can hit
an intermittent, seed-dependent numerical instability in PlaSim's surface-flux
scheme (`negative z/z0`), which crashes the run. `calculate_veg` retries a
crashed run up to `MAX_RETRIES` (default 2) times with a fresh random seed. If
every attempt still crashes, the grid point's vegetation entries are recorded as
JSON `null` (`[null, null, startemp, flux, null, null]`), which is distinct from a genuine
zero-vegetation result (`[0.0, 0.0, ...]`). On a rerun, successfully-computed
points are skipped but `null` (crashed) points are re-attempted.

As a more deterministic stability aid, `calculate_veg` also scales the model
timestep down by the stricter of surface gravity (`g/g_earth`) and surface
pressure (identity between 0.5 and 3 bar; sqrt(P/0.5) below 0.5 bar, so 30 min
at 0.25 bar and Earth gravity; 5 min at 6.36 mbar; (3/P)^2 from 3 to 10 bar,
so 15 min at 5 bar and 5 min at 7 and 9 bar; 1.5 min above 10 bar).
The smaller factor is used, not the product, so mass-scaled low-mass planets
keep their g-scaled step. Retries halve it again. The step is
snapped to the largest 1440-minute-day divisor within 10% above the target
(so 1 M⊕, g = 9.78, keeps 45 min) and floored at `MIN_TIMESTEP_MIN` (3 min),
or at the thick-column step if that is lower. Low-g needs a
finer step because scale height and the surface-flux lowest-layer height both
go as 1/g. Extreme P needs a finer step because PlaSim's 45 min default is
tuned for ~1 bar. Near-Earth g and ~1 bar are unchanged (scale ≈ 1).

Between 0.1 and 2 bar the column keeps ExoPlaSim's default grid (`vtype=0`,
top interface at ~7.7% of P at any pressure). `venus_surface` /
`mars_surface` change it: Mars lid pinned at 5% of P (`vtype=4`); Venus lid
stays 50 mbar with `vtype=3` so the photosphere is still in the column.
Above 10 bar the column also gets 20 layers and a VIRA-like starting profile
(`TGR`/`DTROP`/`ALR`), following the LMD Venus GCM, and a 2 m top soil layer
(`DZTOP`). Without `DZTOP` the explicit land surface temperature step
overshoots under the dense air and `venus_surface` crashes after ~3 days. Dry mixes outside 0.05–10 bar set `drycore`. Orography is not flattened: ExoPlaSim 3.4.2's
`orography=` writes `OROSCALE` into a namelist PlaSim does not read, which
crashes the run.

## Cursor Cloud specific instructions

- Use the `.venv` created by `.cursor/install.sh`; do not `pip install` into the
  system Python (it is externally managed / PEP 668).
- When testing `prod_job`, always reduce the parameter grid as shown above and
  keep model years small — never launch the full multi-hour sweep.
