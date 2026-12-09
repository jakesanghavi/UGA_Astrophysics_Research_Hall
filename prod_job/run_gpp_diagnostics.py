#!/usr/bin/env python3
"""Small-grid SIMBA GPP-term diagnostic. Not a production sweep.

Default: n2 (Earth air) × 3 masses at 1 Msun / 1 AU, one year.
See ATMOSPHERES.md for presets (including venus_surface / mars_surface).

--axis pressure holds one planet mass and scales every gas in the preset by
the same factor, so surface pressure changes and every mixing ratio (CO2 ppm
included) stays fixed:

    python run_gpp_diagnostics.py --axis pressure --atmos n2 --masses 1 \
        --pressures 0.25,0.5,1,2,3,5 --years 3 --output pressure_sweep.json

--pco2-mbar / --po2-mbar hold those partial pressures at every pressure and
scale only the other gases (as Paradise et al. 2021 held pCO2 at 360 ubar
and varied pN2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from atmos_presets import (
    ATMOS_TYPES,
    default_physics_mode,
    GAS_KEYS,
    PRESETS,
    gas_overrides,
    gas_tag,
    iron_tag,
    resolve_x_fe,
    resolve_atmos_type,
    resolve_physics_mode,
    total_pressure_bar,
)
from veg_utils import calc_hz_percentiles

DEFAULT_MASSES = [0.25, 1.0, 2.0]
DEFAULT_MSTAR = 1.0
DEFAULT_AU = 1.0
DEFAULT_YEARS = 1
DEFAULT_MAX_MINUTES = 20.0
DEFAULT_OUTPUT = "gpp_diag.json"
# 0.1 bar at full Earth gravity crashes and retries at a smaller timestep,
# which stalls a sweep; 0.25 bar is the default floor.
DEFAULT_PRESSURES = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]


def parse_float_list(text):
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def parse_atmos_list(text):
    names = [part.strip() for part in text.split(",") if part.strip()]
    resolved = []
    unknown = []
    for name in names:
        try:
            resolved.append(resolve_atmos_type(name))
        except ValueError:
            unknown.append(name)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown atmos type(s) {unknown}; expected evolved/n2/co2/mars/"
            f"venus_surface/mars_surface (aliases: earth, venus)"
        )
    return resolved


def parse_physics_spec(text):
    """One mode for every point, or per-atmos mapping like n2=earth,co2=other."""
    text = (text or "").strip()
    if not text:
        return "earth"
    if "=" not in text:
        return resolve_physics_mode(text)
    mapping = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                f"physics mapping {text!r} must look like n2=earth,co2=other"
            )
        atmos, mode = part.split("=", 1)
        mapping[resolve_atmos_type(atmos.strip())] = resolve_physics_mode(mode.strip())
    if not mapping:
        raise argparse.ArgumentTypeError("empty --physics mapping")
    return mapping


def pressure_overrides(atmos, p_target_bar, held=None):
    """Preset partial pressures summing to p_target_bar.

    Without `held` every gas scales by one factor, so mixing ratios are
    unchanged. Gases in `held` ({"pCO2": bar, ...}) keep that partial
    pressure and the others scale to make up the rest.
    """
    gases = {key: float(value or 0.0)
             for key, value in PRESETS[resolve_atmos_type(atmos)]["gases"].items()
             if key in GAS_KEYS}
    held = {key: float(value) for key, value in (held or {}).items() if value is not None}
    free = total_pressure_bar({k: v for k, v in gases.items() if k not in held})
    remaining = float(p_target_bar) - sum(held.values())
    if free <= 0.0 or remaining <= 0.0:
        raise ValueError(f"held gases {held} leave nothing to scale at {p_target_bar} bar")
    factor = remaining / free
    out = {key: (held[key] if key in held else value * factor) for key, value in gases.items()}
    out.update(held)
    return out


def physics_for(atmos, spec):
    """Explicit mode or per-atmos map; otherwise the mix's default (other for CO2 air)."""
    if isinstance(spec, dict):
        return spec.get(atmos, default_physics_mode(atmos))
    return spec or default_physics_mode(atmos)


def build_tasks(args):
    """Return (atmos, mass, mstar, au, physics, pressure) tuples for the tiny grid.

    pressure is None except on --axis pressure.
    """
    atmos_types = args.atmos
    masses = args.masses
    pressures = [None]
    if args.axis == "pressure":
        points = [(args.mstar, args.au)]
        if len(args.masses) != 1:
            print(f"note: --axis pressure uses one planet mass; taking {args.masses[0]:g}")
        masses = [args.masses[0]]
        pressures = args.pressures
    elif args.axis == "mass":
        points = [(args.mstar, args.au)]
        masses = args.masses
    elif args.axis == "au":
        if args.hz:
            aus = list(calc_hz_percentiles(args.mstar))
        else:
            aus = args.aus
        points = [(args.mstar, au) for au in aus]
        if len(args.masses) != 1:
            print(f"note: --axis au uses one planet mass; taking {args.masses[0]:g}")
        masses = [args.masses[0]]
    elif args.axis == "mstar":
        points = [(mstar, args.au) for mstar in args.mstars]
        if len(args.masses) != 1:
            print(f"note: --axis mstar uses one planet mass; taking {args.masses[0]:g}")
        masses = [args.masses[0]]
    else:
        raise ValueError(f"unknown axis {args.axis}")

    tasks = []
    for atmos in atmos_types:
        physics = physics_for(atmos, args.physics)
        for mass in masses:
            for mstar, au in points:
                for pressure in pressures:
                    tasks.append((atmos, mass, mstar, au, physics, pressure))
    return tasks


def record_key(atmos, mass, mstar, au, physics="earth", pressure=None):
    key = f"{atmos}|{mass}|{mstar}|{au}|{physics}"
    if pressure is not None:
        key += f"|p{float(pressure):g}"
    return key


def load_existing(path):
    if not os.path.exists(path):
        return []
    with open(path, "r") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "records" in data:
        return data["records"]
    if isinstance(data, list):
        return data
    raise ValueError(f"{path} is not a diagnostic JSON list/object")


def index_records(records):
    return {
        record_key(
            rec["atmos"],
            rec["mass_ratio"],
            rec["mstar"],
            rec["au"],
            rec.get("physics") or "earth",
            rec.get("p_target_bar"),
        ): rec
        for rec in records
        if rec.get("atmos") is not None
    }


def save_bundle(path, args, records):
    bundle = {
        "axis": args.axis,
        "years": args.years,
        "atmos": args.atmos,
        "physics": args.physics,
        "held_gases": gas_overrides(getattr(args, "pco2_mbar", None),
                                    getattr(args, "po2_mbar", None)),
        "records": records,
    }
    with open(path, "w") as handle:
        json.dump(bundle, handle, indent=2)
        handle.write("\n")


def workdir_suffix(atmos, mass, mstar, au, physics, pressure=None, x_fe=None, held=None):
    def safe(value):
        return str(value).replace(".", "p").replace("-", "m")
    suffix = f"_diag_{atmos}_{physics}_{safe(mass)}_{safe(mstar)}_{safe(au)}"
    suffix += gas_tag(held) + iron_tag(x_fe)
    if pressure is not None:
        suffix += f"_P{safe(float(pressure))}"
    return suffix


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--atmos",
        type=parse_atmos_list,
        default=list(ATMOS_TYPES),
        help="comma-separated knobs: evolved,n2,co2,mars,venus_surface,mars_surface",
    )
    parser.add_argument(
        "--physics",
        type=parse_physics_spec,
        default=None,
        help="earth|mars|other, or per-atmos map n2=earth,co2=other "
             "(default: earth for n2, other for CO2 mixes)",
    )
    parser.add_argument(
        "--masses",
        type=parse_float_list,
        default=DEFAULT_MASSES,
        help="comma-separated planet masses in Mearth (default: 0.25,1,2)",
    )
    parser.add_argument(
        "--mstar",
        type=float,
        default=DEFAULT_MSTAR,
        help="stellar mass for --axis mass/au (default: 1.0)",
    )
    parser.add_argument(
        "--mstars",
        type=parse_float_list,
        default=[0.8, 1.0, 1.2],
        help="stellar masses for --axis mstar",
    )
    parser.add_argument(
        "--au",
        type=float,
        default=DEFAULT_AU,
        help="semi-major axis for --axis mass/mstar (default: 1.0)",
    )
    parser.add_argument(
        "--aus",
        type=parse_float_list,
        default=[0.8, 1.0, 1.2],
        help="AU values for --axis au when --hz is not set",
    )
    parser.add_argument(
        "--x-fe",
        type=float,
        default=None,
        help="bulk iron weight fraction, 0.15-0.8 (default: Earth-like 0.35)",
    )
    parser.add_argument(
        "--pco2-mbar",
        type=float,
        default=None,
        help="--axis pressure: hold pCO2 at this value [mbar] at every pressure",
    )
    parser.add_argument(
        "--po2-mbar",
        type=float,
        default=None,
        help="--axis pressure: hold pO2 at this value [mbar] at every pressure",
    )
    parser.add_argument(
        "--pressures",
        type=parse_float_list,
        default=DEFAULT_PRESSURES,
        help="surface pressures in bar for --axis pressure (default: 0.25,0.5,1,2,3,5)",
    )
    parser.add_argument(
        "--hz",
        action="store_true",
        help="with --axis au, use the three HZ percentiles of --mstar",
    )
    parser.add_argument(
        "--axis",
        choices=("mass", "au", "mstar", "pressure"),
        default="mass",
        help="which coordinate to scan (default: mass at 1 Msun / 1 AU)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=DEFAULT_YEARS,
        help="ExoPlaSim years per point (default: 1, not the production N_YEARS)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=DEFAULT_MAX_MINUTES,
        help="wall-clock limit per point across retries; the run is killed and "
             "recorded as timed out (default: 20, 0 = no limit)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="JSON bundle to write (default: gpp_diag.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the grid and exit without launching ExoPlaSim",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recompute points even if they already exist and did not crash",
    )
    parser.add_argument(
        "--preset-only",
        action="store_true",
        help="write mix/column knobs without launching ExoPlaSim (crashed stubs)",
    )
    parser.add_argument(
        "--plot-dir",
        default=None,
        help="PNG directory (default: <json stem>_plots, e.g. gpp_diag_plots)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="write JSON only; do not run plot_gpp_diagnostics.py",
    )
    args = parser.parse_args(argv)
    if (args.pco2_mbar is not None or args.po2_mbar is not None) and args.axis != "pressure":
        parser.error("--pco2-mbar / --po2-mbar need --axis pressure")
    return args


def plot_output_dir(json_path, plot_dir=None):
    if plot_dir:
        return plot_dir
    stem, _ = os.path.splitext(os.path.abspath(json_path))
    return stem + "_plots"


def plot_bundle(args):
    """Draw PNGs next to the JSON. JSON is the data; plots are a second step."""
    if args.no_plot:
        return
    import plot_gpp_diagnostics as plotter

    if not os.path.isfile(args.output):
        print(f"skip plots: {args.output} not written")
        return
    outdir = plot_output_dir(args.output, args.plot_dir)
    plotter.main(["--input", args.output, "--outdir", outdir])
    print(f"Plots in {outdir}")


def print_plan(tasks, args):
    if args.preset_only:
        print(f"GPP diagnostic: {len(tasks)} preset-only record(s), no ExoPlaSim")
    else:
        print(f"GPP diagnostic: {len(tasks)} ExoPlaSim run(s), {args.years} year(s) each")
    print(f"  axis={args.axis}  atmos={args.atmos}  physics={args.physics}")
    print("  (atmos, physics, mass, M*, AU, P bar)")
    for atmos, mass, mstar, au, physics, pressure in tasks:
        p_text = "preset" if pressure is None else f"{pressure:g}"
        print(f"    {atmos:16s}  {physics:5s}  {mass:g}  {mstar:g}  {au:g}  {p_text}")
    print(f"  output: {args.output}")
    print("This is a diagnostic grid, not the production sweep.")


def run_tasks(tasks, args):
    # Worker processes re-import model_helpers, so they read these from the
    # environment rather than from attributes set here.
    os.environ["EXOPLASIM_N_YEARS"] = str(args.years)
    os.environ["EXOPLASIM_RUN_TIME_LIMIT_MIN"] = str(args.max_minutes)
    # Imported here so --dry-run does not need ExoPlaSim installed.
    import model_helpers as mh

    mh.N_YEARS = args.years
    mh.RUN_TIME_LIMIT_MIN = args.max_minutes
    records = [] if args.force else load_existing(args.output)
    by_key = index_records(records)
    pending = []
    for atmos, mass, mstar, au, physics, pressure in tasks:
        key = record_key(atmos, mass, mstar, au, physics, pressure)
        existing = by_key.get(key)
        if (
            not args.force
            and existing is not None
            and not existing.get("crashed")
            and existing.get("gpp") is not None
        ):
            continue
        held = gas_overrides(args.pco2_mbar, args.po2_mbar)
        overrides = None if pressure is None else pressure_overrides(atmos, pressure, held)
        pending.append((
            atmos, mass, mstar, au, physics, pressure, overrides,
            workdir_suffix(atmos, mass, mstar, au, physics, pressure, args.x_fe, held),
        ))

    if not pending:
        print("Nothing to run (all points already present).")
        save_bundle(args.output, args, list(by_key.values()))
        return

    x_fe = resolve_x_fe(args.x_fe)

    def store(record, pressure):
        record["x_fe"] = x_fe
        if pressure is not None:
            record["p_target_bar"] = float(pressure)
        key = record_key(
            record["atmos"],
            record["mass_ratio"],
            record["mstar"],
            record["au"],
            record.get("physics") or "earth",
            pressure,
        )
        by_key[key] = record
        save_bundle(args.output, args, list(by_key.values()))
        crashed = record.get("crashed")
        gpp = record.get("gpp")
        frac = record.get("frac_light_limited")
        beta = record.get("beta")
        print(
            f"  {record['atmos']:8s} physics={record.get('physics', 'earth'):5s} "
            f"M={record['mass_ratio']:g} "
            f"M*={record['mstar']:g} AU={record['au']:g} P={record.get('p_total_bar')}  "
            f"{('TIMED OUT' if record.get('timed_out') else 'CRASH') if crashed else f'GPP={gpp}  beta={beta}  light_frac={frac}'}"
        )

    workers = mh.WORKERS
    print(f"Running {len(pending)} point(s) with N_YEARS={mh.N_YEARS}, WORKERS={workers}, "
          f"limit={args.max_minutes:g} min/point")
    # A point that needs a PlaSim compile runs alone first so workers never
    # compile at once; otherwise every point starts in the pool.
    unbuilt = [
        task for task in pending
        if mh.needs_recompile(*mh.build_requirements(
            task[1], mh.RESOLUTION, task[0], task[4], task[6], x_fe=x_fe))
    ]
    rest = list(pending)
    if unbuilt:
        first = unbuilt[0]
        rest.remove(first)
        atmos, mass, mstar, au, physics, pressure, overrides, suffix = first
        store(mh.diag_grid_point(
            mass, mstar, au, mh.RESOLUTION, suffix, atmos,
            physics_mode=physics, atmos_params=overrides, x_fe=x_fe,
        ), pressure)

    if not rest:
        return

    if workers <= 1:
        for atmos, mass, mstar, au, physics, pressure, overrides, suffix in rest:
            store(mh.diag_grid_point(
                mass, mstar, au, mh.RESOLUTION, suffix, atmos,
                physics_mode=physics, atmos_params=overrides, x_fe=x_fe,
            ), pressure)
        return

    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                mh.diag_grid_point, mass, mstar, au, mh.RESOLUTION, suffix, atmos,
                physics, overrides, None, "fixed", "mixing_ratio", x_fe,
            ): (atmos, mass, mstar, au, physics, pressure)
            for atmos, mass, mstar, au, physics, pressure, overrides, suffix in rest
        }
        for fut in as_completed(future_map):
            atmos, mass, mstar, au, physics, pressure = future_map[fut]
            try:
                store(fut.result(), pressure)
            except Exception as exc:
                print(f"Error! ({atmos}, {physics}, {mass}, {mstar}, {au}, P={pressure}): {exc}")


def write_preset_only(tasks, args):
    """JSON records with P / plant CO2 / β / column knobs, no GCM year."""
    from gpp_terms import preset_only_record

    records = []
    for atmos, mass, mstar, au, physics, _pressure in tasks:
        rec = preset_only_record(
            mass_ratio=mass, mstar=mstar, au=au,
            atmos_type=atmos, physics_mode=physics,
        )
        records.append(rec)
        print(
            f"  {atmos:16s} physics={physics:5s} M={mass:g} "
            f"P={rec.get('p_total_bar')} bar  beta={rec.get('beta')}  "
            f"modeltop={rec.get('modeltop')}"
        )
    save_bundle(args.output, args, records)
    print(f"Wrote {len(records)} preset-only record(s) to {args.output}")
    plot_bundle(args)


def main(argv=None):
    args = parse_args(argv)
    tasks = build_tasks(args)
    print_plan(tasks, args)
    if args.dry_run:
        return 0
    if args.preset_only:
        write_preset_only(tasks, args)
        return 0
    run_tasks(tasks, args)
    plot_bundle(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
