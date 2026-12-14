# Running the ExoPlaSim / SIMBA sweep

Production code is `prod_job/`. Atmosphere physics and SIMBA limits are in
`ATMOSPHERES.md`.

## Environment

```bash
source .venv/bin/activate
cd prod_job
```

On Sapelo2 the batch script uses `~/env/exoplasim_16cpu` instead. First PlaSim
compile for a given resolution/CPU count is slow; later runs reuse the binary.

On macOS, `model_helpers` sets `SDKROOT` from `xcrun --show-sdk-path` if it is
unset; without it the Homebrew `mpif90` link fails (`library 'System' not
found`). A failed compile raises `PlaSim build failed` instead of recording
the point as a `null` crash.

ExoPlaSim's binary name ignores precision and `mars=True`.
`model_helpers` records what each binary was built with in
`exoplasim/plasim/.build_stamps.json` and recompiles when precision, the
mars flag, or the SIMBA patch changes.

The postprocessor needs the compiled `exoplasim.pyfft` module. If it is
missing, every run fails after the model year finishes. Build it once:

```bash
SDKROOT=$(xcrun --show-sdk-path) python -c "import exoplasim; exoplasim.compile_pyfft()"
```

## Local vs cluster

Local / Cloud Agent VM:

```bash
python run_model.py
```

Sapelo2: from `prod_job/`, `sbatch run_job.sh`. Do not wrap it in `srun`.
The driver already launches `mpiexec -np NCPUS` per planet and a process pool
for concurrent planets. `srun` would start one full sweep per SLURM task.

`run_job.sh` sets:

```bash
export EXOPLASIM_NCPUS=4
export EXOPLASIM_WORKERS=$(( SLURM_NTASKS / EXOPLASIM_NCPUS ))
```

Keep `WORKERS * NCPUS <=` cores. Local defaults in `model_helpers.py` are
`NCPUS=4`, `WORKERS=2`. Sequential: `export EXOPLASIM_WORKERS=1`.
`mass_only` sweeps run up to `WORKERS` masses at once; `normal` sweeps run
masses in order and parallelize the stars and HZ distances within each mass.

## Switches in `run_model.py`

Edit the constants at the top. Then `python run_model.py`.

`RUN_CONFIGS` is a list. Each entry runs a full mass sweep, then the next
entry starts. Default is four `n2` mass_only sweeps: mass-scaled pressure with
`mixing_ratio`, `partial_pressure`, and `surface_area` CO2, then fixed 1 bar
as a control. Earth reference still runs once first (`n2`, earth
physics, fixed pressure; identical to every scaling at 1 M⊕).

| Switch | Values | Effect |
|---|---|---|
| `RUN_MODE` | `"normal"` / `"mass_only"` | Default for entries that omit `run_mode`: full `MSTARS` × HZ, or 1 AU / 1 M⊙ |
| `RUN_CONFIGS` | list of atmos names or dicts | One sweep per entry, in order. Required key: `atmos_type` |
| `MASS_RATIOS` | `[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2]` | Planet masses in M⊕. Leave the committed list alone; subset only in a throwaway script |

Per-config optional keys: `physics_mode`, `atmos_params`, `ozone`, `run_mode`,
`pressure_scaling`, `co2_scaling`, `rotationperiod`, `synchronous`,
`obliquity`, `extras`. Omitted physics/ozone:
`other` and no ozone for CO2-dominated presets; `earth` and ozone for `n2` /
`evolved`. Earth day is written unless overridden.

| Key | Values | Effect |
|---|---|---|
| `pressure_scaling` | `"mass"` (default) / `"fixed"` | `mass`: every partial pressure × M²/R⁴, normalized to the 1 M⊕ planet (P ≈ 1.01 bar × M^0.872) |
| `co2_scaling` | `"mixing_ratio"` (default) / `"partial_pressure"` / `"surface_area"` | CO2 scales with the other gases / keeps the preset's pCO2 and pO2 / scales with g (CO2 mass ∝ R²) |
| `x_fe` | bulk iron fraction, default `0.35` (Earth-like) | radius, gravity and, with `mass` scaling, the mantle share of the air; non-default adds `_xfe025` etc. to names (`ATMOSPHERES.md`) |

Gravity, radius, timestep, and (for `evolved`) leftover H/He still follow
planet mass inside `calculate_veg`. Timestep also shrinks when surface P is
far from 1 bar (15 min at 5 bar, 5 min at 7–9 bar, 1.5 min above 10 bar,
5 min at 6.36 mbar, then halved on
crash retries down to the floor).

`co2` and `mars` are ~1 bar mixes. Use `venus_surface` (92 bar) or
`mars_surface` (6.36 mbar) only when you want those surface pressures.
`mars_surface` pins the lid to 5% of P; `venus_surface` keeps Earth's 50 mbar
lid with log-ish layers so the photosphere stays in the domain, and gets 20
layers, a VIRA-like starting temperature profile, and a 2 m top soil layer
(`DZTOP`, needed for stability). Dry mixes
turn off evaporation (`drycore`). First extreme-P run compiles an 8-byte
binary. Delete the old `*_crashed/` workdirs (or just rerun — the driver
already removes them per attempt). JSON `null` points are retried.

`physics_mode="mars"` is for actual Mars, not a Mars-composition planet at
1 AU. For Venus- or Mars-like air around a Sun-like star use `other`.

`N_YEARS` and `MSTARS` live in `model_helpers.py` (`N_YEARS = 3`,
`MSTARS = [0.8, 1.0, 1.2]`). Do not cut them in the committed source for a
smoke test.

Every `run_model.py` invocation first writes `earth_reference.json`: 1 M⊕ at
1 AU around 1 M⊙ with `n2` + earth physics, regardless of the sweep's mix.
It runs in `custom_earthlike_modelref_n2_earth_m10_1p0_1p0`.

## Typical specs

Default (committed), with `RUN_MODE = "mass_only"`:

```
RUN_CONFIGS = [
    {"atmos_type": "n2"},
    {"atmos_type": "n2", "pressure_scaling": "mass", "co2_scaling": "mixing_ratio"},
    {"atmos_type": "n2", "pressure_scaling": "mass", "co2_scaling": "partial_pressure"},
    {"atmos_type": "n2", "pressure_scaling": "mass", "co2_scaling": "surface_area"},
]
```

Venus then Mars surface pressure:

```
RUN_CONFIGS = [
    {"atmos_type": "venus_surface"},
    {"atmos_type": "mars_surface"},
]
```

Earth-like only:

```
RUN_CONFIGS = [{"atmos_type": "n2"}]
```

Mass only (1 M⊙, 1 AU), Venus-like 1 bar then Mars-like 1 bar:

```
RUN_MODE = "mass_only"
RUN_CONFIGS = ["co2", "mars"]
```

Evolved H/He leftover on an Earth mix:

```
RUN_CONFIGS = [{"atmos_type": "evolved"}]
```

`EXOPLASIM_ATMOS` and `EXOPLASIM_PHYSICS` set `model_helpers` defaults when
the caller does not pass `atmos_type` / `physics_mode` (default `n2` /
`earth`). `run_model.py` always
passes each config's mix, so those env vars do not change a `run_model.py`
sweep.

## Output files

`16cpus_test_<mass><tag>.json` in `prod_job/`. Mass in the name is
`str(mass).replace(".", "")` (`0.1` → `01`, `1.0` → `10`, `1.5` → `15`).
T21 has no resolution suffix; T42 is `_T42` before `.json`.

| Mix / physics | `normal` tag | `mass_only` tag |
|---|---|---|
| earth physics | `_normal_<atmos>` | `_massonly_<atmos>` |
| other / mars physics | `_normal_<atmos>_<physics>` | `_massonly_<atmos>_<physics>` |

Non-default `pressure_scaling` / `co2_scaling` append `_pfix|_pmass` and
`_co2mix|_co2pp|_co2area`; `plot_veg_by_params.py` plots each scenario
separately (`gpp_massonly_n2_earth_pmass_co2pp_perarea.png`).

Examples: `16cpus_test_10_normal_n2.json`, `16cpus_test_10_massonly_n2.json`,
`16cpus_test_01_massonly_n2_pmass_co2pp.json`,
`16cpus_test_15_massonly_co2_other.json`. Older `_massonly2` / `_massonly`
files are still read as `n2` + earth.

Each entry is `[avg, tot, startemp, flux, area_avg, planet_total]` (see
`AGENTS.md`). Existing successful points are skipped. JSON `null` vegetation
means a crash; those points are retried. `0.0` is a real zero-vegetation
result.

## Plotting a production sweep

`plot_veg_by_params.py` discovers every `16cpus_test_*.json` in `--dir`
(default: cwd), groups by (mode, atmos, physics, resolution), and writes
`gpp_<mode>_<atmos>_<physics>[_<scenario>][_<res>][_scale]_<metric>.png`.
Masses, M*, and AU come from the files.

| `--metric` | Suffix | Plotted |
|---|---|---|
| `per_area` (default) | `_perarea` | GPP per m² of land, cos(latitude)-weighted |
| `planet_total` (default) | `_total` | `per_area` × the planet's land area |
| `cells` | none | unweighted sum over land cells (ignores planet size) |

Baseline is `earth_reference.json`. If it has no value for the metric
(written before the area metrics), the fixed-pressure 1 M⊕ sweep point is
used and the script says so.

```bash
python plot_veg_by_params.py
python plot_veg_by_params.py --list
python plot_veg_by_params.py --atmos n2 --mode mass_only
python plot_veg_by_params.py --metric cells
python plot_veg_by_params.py --atmos co2 --physics other --mode normal
```

JSON from before the area metrics: run `python backfill_area_gpp.py` (add
`--dry-run` to preview) while the `custom_earthlike_model*` workdirs are still
on disk.

## GPP diagnostic (not the production sweep)

Small grid, CLI instead of editing `run_model.py`. Default: 1 year, not
`N_YEARS`.

```bash
python run_gpp_diagnostics.py --dry-run
```

Earth / Venus-like / Mars-like at ~1 bar, masses 1 and 1.5 M⊕, 1 year:

```bash
python run_gpp_diagnostics.py --atmos n2,co2,mars --masses 1,1.5 --years 1 \
    --physics n2=earth,co2=other,mars=other --output gpp_diag.json
```

That writes `gpp_diag.json` and PNGs in `gpp_diag_plots/` (including
`gpp_preset_knobs.png`). `--no-plot` skips the PNGs. To replot later:

```bash
python plot_gpp_diagnostics.py --input gpp_diag.json --outdir gpp_diag_plots
```

Rate charts (`gpp_rates_by_atmos.png`, `gpp_rate_regime_bars.png`) omit
crashed points. `gpp_water_dln_attribution.png` and `gpp_preset_knobs.png`
include Earth (green X) even without a GCM year. `--surface-stubs` (on
`plot_gpp_diagnostics.py`) also adds `venus_surface` / `mars_surface`.

```bash
python run_gpp_diagnostics.py --atmos venus_surface,mars_surface --masses 1 \
    --preset-only --output gpp_surface_knobs.json
```

`--preset-only` also writes `gpp_surface_knobs_plots/gpp_preset_knobs.png`.

Other useful flags: `--axis mass|au|mstar|pressure`, `--hz` (three HZ
distances of `--mstar`), `--years`, `--force` (recompute even if the JSON
already has the point). `--physics` is one mode for every point, or a
per-atmos map.

### Pressure at fixed mass

`--axis pressure` keeps one planet mass and scales every gas in the preset by
the same factor, so surface pressure changes and every mixing ratio (CO2 ppm
included) stays fixed. At 1 M⊕, 0.1 bar crashes and is retried at a smaller
timestep, which stalls the sweep, so the default starts at 0.25 bar. Records get `p_target_bar`, `area_gpp`,
`planet_gpp_pgc_yr`, `ts_global_C` and `ts_land_area_C`.

```bash
python run_gpp_diagnostics.py --axis pressure --atmos n2 --masses 1 \
    --pressures 0.25,0.5,1,2,3,5 --years 3 --output pressure_sweep.json --no-plot
python plot_pressure_sweep.py pressure_sweep.json --mass-sweep .
```

On Sapelo2, `sbatch run_pressure_sweep.sh` (from `prod_job/`) runs
0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 3, 5, 7 and 9 bar for 30 years, six points at a time on 24 cores; size a job to its missing points with `sbatch --ntasks=N --ntasks-per-node=N --mem=...`.
Edit `ATMOS` (`n2` or `mars`), `PHYSICS`, `X_FE` (e.g. 0.25 for
Mars-like iron), `MASS`, `YEARS` and `PRESSURES` at the top of the script;
the output name follows them (`pressure_sweep_mars_xfe025.json`). Copy `pressure_sweep.json`
back and plot locally.

`plot_pressure_sweep.py` writes `pressure_sweep_gpp.png` (per-area GPP, with
the co2mix mass sweep overlaid at its own pressures) and
`pressure_sweep_temp.png`. Between 0.1 and 2 bar the column keeps the default
grid; above 2 bar it switches to `vtype=3` with a 50 mbar top, and above
10 bar pressure broadening is turned off (`column_setup`), so points across
those boundaries are not on identical model setups.

`--max-minutes` (default 20) caps each point's wall-clock time across
retries. When it runs out, the ExoPlaSim process group is killed and the point
is recorded with `crashed` and `timed_out` set, without retrying. Production
runs have no cap unless `EXOPLASIM_RUN_TIME_LIMIT_MIN` is set.

Run from an activated `exoplasim` environment. ExoPlaSim launches
`mpiexec` from `PATH`; another MPI (e.g. Homebrew's) first on `PATH` makes
every run crash at startup.

### Pressure with mass scaled to match

`run_mass_pressure_sweep.py` inverts each target pressure through the
mass-scaled relation to a planet mass, then runs that planet with
`pressure_scaling="mass"`, so gravity, radius, land area and air all follow
the mass. `--dry-run` prints the P → M → R table only.

```bash
python run_mass_pressure_sweep.py --dry-run
python run_mass_pressure_sweep.py --pressures 0.5,1,3,5,7,9 --years 10 --max-minutes 0
python plot_pressure_sweep.py pressure_sweep_n2_pmass_co2mix.json
```

Earth air: 3 bar is 3.5 M⊕ (1.42 R⊕), 9 bar is 12.3 M⊕ (2.03 R⊕). Masses
outside 0.8–2 M⊕ extrapolate the Noack radius, and radii above 1.8 R⊕ are
likely gas-rich rather than rocky; the table flags both. `--co2-scaling` and
`--x-fe` match `RUN_CONFIGS`.

`--pco2-mbar` / `--po2-mbar` replace the preset's partial pressure at
1 M⊕. With `--co2-scaling partial_pressure`, which also holds pO2, they stay
at that value at every mass; with `mixing_ratio` they scale with the air.
Cass's fixed-CO2 scenarios (360 µbar, then 0.04, 4 and 40 mbar):

```bash
python run_mass_pressure_sweep.py --co2-scaling partial_pressure --pco2-mbar 0.36 --years 100 --max-minutes 0
python run_mass_pressure_sweep.py --co2-scaling partial_pressure --pco2-mbar 40 --years 100 --max-minutes 0
```

Output defaults to
`pressure_sweep_<atmos>_pmass_<co2>[_pco2_<x>mbar][_po2_<x>mbar][_xfe..].json`.
Sapelo2: `sbatch run_mass_pressure_sweep.sh` (same switches as
`run_pressure_sweep.sh`, plus `CO2_SCALING`, `PCO2_MBAR`, `PO2_MBAR`).

### Scenario scripts

One SLURM script per atmosphere scenario from the 4 Dec meeting. Each sets
its values and runs `run_mass_pressure_sweep.sh` or `run_pressure_sweep.sh`,
whose settings can also come from the environment. 100 years each. Submit
from `prod_job/`:

| Script | Setup | Output |
|---|---|---|
| `run_scenario2.sh` | pCO2 360 µbar and pO2 held, N2 scales with mass | `pressure_sweep_n2_pmass_co2pp_pco2_0p36mbar.json` |
| `run_scenario3b.sh` | as scenario 2, pCO2 4 mbar | `pressure_sweep_n2_pmass_co2pp_pco2_4mbar.json` |
| `run_scenario3c.sh` | as scenario 2, pCO2 40 mbar | `pressure_sweep_n2_pmass_co2pp_pco2_40mbar.json` |
| `run_paradise_comparison.sh` | 1 M⊕, pCO2 360 µbar and pO2 held, only N2 varies (Paradise et al. 2021) | `pressure_sweep_n2_pco2_0p36mbar_po2_209p46mbar.json` |

Scenario 3a (0.04 mbar) has no script: 40 ppm is below the C3 compensation
point, so β = 0 and GPP is zero on every planet. Scenario 1 is
`run_mass_pressure_sweep.sh` with its defaults. `run_paradise_comparison.sh`
and `run_scenario2.sh` differ only in whether mass follows pressure.

Resubmitting a script into an existing JSON runs only the pressures not yet in
it (and crashed points) and merges them in, so new pressures can be added
to older results. Keep `YEARS` the same as the original run: the JSON
keeps one `years` value. `PRESSURES=1.25,1.75 sbatch run_scenario2.sh` limits
a job to given points.

```bash
sbatch run_scenario2.sh
python plot_pressure_sweep.py pressure_sweep_n2_pmass_co2pp_pco2_0p36mbar.json
```

### Extending finished runs

`EXTEND=1` continues every finished point of a scenario's JSON from its last
restart file (`MOST_REST.<years-1>`) for `YEARS` more years, with the timestep
that run used. Each point runs in a new folder `<old folder>_y<start year>`,
years are numbered on from the old run, and results go to
`<stem>_<total>yr.json`; the old folders and JSON are not touched. The
scenario wrappers set `YEARS=100`, so this takes a 100-year run to 200:

```bash
EXTEND=1 sbatch run_scenario3b.sh
```

Crashed points and points with no restart file are skipped (listed in the
log). If the old folders were moved, `RESTART_DIR=<dir>` points at the
copy; each folder there needs its last `MOST_REST` and `plasim_namelist`.
Directly: `run_mass_pressure_sweep.py ... --years 100 --extend [--restart-dir DIR]`.

`run_gpp_diagnostics.py --axis pressure --pco2-mbar X --po2-mbar Y` holds those
partial pressures at every pressure and scales only the other gases.

### Year-by-year history (spin-up check)

Only the final year is postprocessed, but every year's raw `MOST.000NN` stays
in the run folder until that point is rerun. `yearly_history.py` reads each
raw year with pyburn and records land GPP (per m² and Pg C/yr), area-weighted
LAI, global and land surface temperature and net TOA radiation:

```bash
python yearly_history.py 'custom_earthlike_model_diag_n2_earth_pmass_co2mix_m*_P*' \
    --output history_n2_pmass_co2mix.json --workers 6
```

It writes the JSON, a four-panel `.png`, and prints each run's drift per
decade over the last `--window` years (default 20). About 3 s per model year
per core; `--every N` reads every Nth year; rerunning skips years already in
the JSON. The same glob matches extended folders (`..._P1_y100`), which are
joined to their original folder as one run. Sapelo2: `sbatch run_yearly_history.sh` (`RUNS`, `OUTPUT`, `EVERY`,
`WINDOW`).

## Tests and smoke runs

```bash
python test_gpp_terms.py
```

Do not launch the full `MASS_RATIOS` × `MSTARS` × HZ × `N_YEARS` grid to
check that the code runs. Shrink in a throwaway script, not in the committed
files:

```python
import model_helpers as mh
mh.N_YEARS = 1
mh.MSTARS = [1.0]
mh.calc_hz_percentiles = lambda m: [mh.calc_hz_percentiles(m)[1]]
mh.model_fun(1.0, resolution="T21")
```

One T21 year is a few minutes. PlaSim + SIMBA is not bit-reproducible; compare
distributions, not exact GPP.
