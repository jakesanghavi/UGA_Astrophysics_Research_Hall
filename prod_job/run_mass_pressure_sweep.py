#!/usr/bin/env python3
"""Pressure sweep where each surface pressure sets the planet.

`run_gpp_diagnostics.py --axis pressure` holds the planet fixed and changes
only the air. Here each target pressure is inverted through the mass-scaled
relation (`model_helpers.atmosphere_scale_factors`, P ~ M^2 (1 - CMF) / R^4)
to a planet mass, and that planet runs with `pressure_scaling="mass"`, so its
gravity, radius, land area and air all come from the same mass:

    python run_mass_pressure_sweep.py --pressures 0.5,1,3,5,7,9 --years 10 \
        --output pressure_sweep_n2_pmass_co2mix.json

--pco2-mbar / --po2-mbar replace the preset's 1 M_earth partial pressure.
With --co2-scaling partial_pressure both are then held at every mass:

    python run_mass_pressure_sweep.py --co2-scaling partial_pressure --pco2-mbar 0.36

--extend continues every finished point of that JSON from its last restart
file for --years more years, in new folders (`<folder>_y<start year>`), and
writes `<stem>_<total>yr.json`; the original folders and JSON are untouched.
--restart-dir points at a copy of the old folders (each needs its last
MOST_REST and plasim_namelist).

    python run_mass_pressure_sweep.py --co2-scaling partial_pressure --pco2-mbar 4 \
        --years 100 --extend

Records match the fixed-mass sweep (`p_target_bar`, `mass_ratio`,
`radius_rearth`, `gravity`), so `plot_pressure_sweep.py` plots them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from atmos_presets import (
    CO2_SCALINGS,
    gas_overrides,
    gas_tag,
    default_physics_mode,
    iron_tag,
    resolve_atmos_type,
    resolve_co2_scaling,
    scenario_tag,
    total_pressure_bar,
)
from run_gpp_diagnostics import DEFAULT_MAX_MINUTES, parse_float_list

DEFAULT_PRESSURES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 5.0, 7.0, 9.0]
DEFAULT_YEARS = 1
MSTAR = 1.0
AU = 1.0
MASS_BRACKET = (0.01, 100.0)
# Noack & Lasbleis (2020) fit masses; outside this the radius is extrapolated.
NOACK_MASS_RANGE = (0.8, 2.0)
# Above ~1.8 R_earth planets are likely to keep a gas envelope (Fulton et al. 2017).
ROCKY_RADIUS_MAX = 1.8


def surface_pressure_bar(mass, atmos, co2_scaling, x_fe, overrides=None):
    import model_helpers as mh

    params, _preset = mh.base_atmosphere(mass, atmos, overrides, "mass", co2_scaling, x_fe)
    return total_pressure_bar(params)


def mass_for_pressure(p_bar, atmos="n2", co2_scaling="mixing_ratio", x_fe=None,
                      overrides=None):
    """Planet mass [M_earth] whose mass-scaled air has surface pressure p_bar."""
    from scipy.optimize import brentq

    lo, hi = MASS_BRACKET

    def residual(mass):
        return surface_pressure_bar(mass, atmos, co2_scaling, x_fe, overrides) - float(p_bar)

    if residual(lo) > 0.0 or residual(hi) < 0.0:
        msg = f"{p_bar} bar is outside masses {lo}-{hi} M_earth"
        if co2_scaling == "partial_pressure":
            msg += (" (partial_pressure holds pCO2 and pO2, so only the rest of the"
                    " air scales; use mixing_ratio for CO2-dominated mixes)")
        raise ValueError(msg)
    return brentq(residual, lo, hi, xtol=1e-6)


def plan_points(pressures, atmos, co2_scaling, x_fe, overrides=None):
    import model_helpers as mh

    points = []
    for p_bar in pressures:
        mass = round(mass_for_pressure(p_bar, atmos, co2_scaling, x_fe, overrides), 4)
        bulk = mh.planet_bulk(mass, x_fe)
        points.append({
            "p_target_bar": float(p_bar),
            "mass": mass,
            "radius_rearth": bulk["radius"],
            "gravity": bulk["gravity"],
            "p_actual_bar": surface_pressure_bar(mass, atmos, co2_scaling, x_fe, overrides),
        })
    return points


def point_warnings(point):
    notes = []
    lo, hi = NOACK_MASS_RANGE
    if not lo <= point["mass"] <= hi:
        notes.append("radius extrapolated")
    if point["radius_rearth"] > ROCKY_RADIUS_MAX:
        notes.append(f"R > {ROCKY_RADIUS_MAX} R_earth, likely not rocky")
    return notes


def workdir_suffix(atmos, physics, point, co2_scaling, x_fe, overrides=None):
    def safe(value):
        return f"{value:g}".replace(".", "p")
    return (f"_diag_{atmos}_{physics}{scenario_tag('mass', co2_scaling)}{gas_tag(overrides)}"
            f"{iron_tag(x_fe)}_m{safe(point['mass'])}_P{safe(point['p_target_bar'])}")


def load_records(path):
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        return json.load(handle).get("records", [])


def save_records(path, args, records):
    bundle = {
        "axis": "pressure_mass",
        "years": getattr(args, "total_years", args.years),
        "atmos": args.atmos,
        "co2_scaling": args.co2_scaling,
        "gas_overrides": getattr(args, "overrides", None),
        "x_fe": args.x_fe,
        "extended_from": getattr(args, "extend_source", None),
        "records": sorted(records, key=lambda rec: rec["p_target_bar"]),
    }
    with open(path, "w") as handle:
        json.dump(bundle, handle, indent=2)
        handle.write("\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--atmos", default="n2", type=resolve_atmos_type)
    parser.add_argument("--physics", default=None, help="default: the mix's default")
    parser.add_argument("--pressures", type=parse_float_list, default=DEFAULT_PRESSURES,
                        help="comma list of surface pressures [bar]")
    parser.add_argument("--co2-scaling", default="mixing_ratio", type=resolve_co2_scaling,
                        help=f"one of {', '.join(CO2_SCALINGS)}")
    parser.add_argument("--pco2-mbar", type=float, default=None,
                        help="CO2 partial pressure at 1 M_earth [mbar] (default: preset)")
    parser.add_argument("--po2-mbar", type=float, default=None,
                        help="O2 partial pressure at 1 M_earth [mbar] (default: preset)")
    parser.add_argument("--x-fe", type=float, default=None,
                        help="bulk iron fraction (default Earth-like 0.35)")
    parser.add_argument("--years", type=int, default=DEFAULT_YEARS)
    parser.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES,
                        help="per-point wall-clock limit across retries; 0 = none")
    parser.add_argument("--output", default=None,
                        help="default: pressure_sweep_<atmos>_pmass_<co2>[_xfe..].json")
    parser.add_argument("--force", action="store_true", help="rerun finished points")
    parser.add_argument("--extend", action="store_true",
                        help="continue the finished points of --output for --years more years")
    parser.add_argument("--restart-dir", default=".",
                        help="where the old run folders are (with --extend)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the pressure -> mass -> radius table only")
    args = parser.parse_args(argv)
    args.overrides = gas_overrides(args.pco2_mbar, args.po2_mbar)
    if args.output is None:
        args.output = (f"pressure_sweep_{args.atmos}{scenario_tag('mass', args.co2_scaling)}"
                       f"{gas_tag(args.overrides)}{iron_tag(args.x_fe)}.json")
    if args.extend:
        args.extend_source = args.output
        try:
            with open(args.output) as handle:
                args.start_year = int(json.load(handle)["years"])
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"--extend needs a finished run in {args.output}: {exc}")
        args.total_years = args.start_year + args.years
        args.output = f"{os.path.splitext(args.output)[0]}_{args.total_years}yr.json"
    return args


def restart_file(args, base_suffix):
    folder = os.path.join(os.path.abspath(args.restart_dir),
                          f"custom_earthlike_model{base_suffix}")
    return os.path.join(folder, f"MOST_REST.{args.start_year - 1:05d}")


def main(argv=None):
    args = parse_args(argv)
    physics = args.physics or default_physics_mode(args.atmos)
    try:
        points = plan_points(args.pressures, args.atmos, args.co2_scaling, args.x_fe,
                             args.overrides)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"{'P [bar]':>8} {'M [M_E]':>8} {'R [R_E]':>8} {'g [m/s2]':>9}")
    for point in points:
        notes = point_warnings(point)
        print(f"{point['p_target_bar']:8g} {point['mass']:8.3f} {point['radius_rearth']:8.3f} "
              f"{point['gravity']:9.2f}  {'; '.join(notes)}")
    restarts = {}
    if args.extend:
        source = {rec["p_target_bar"]: rec for rec in load_records(args.extend_source)}
        print(f"Extending {args.extend_source} from year {args.start_year} "
              f"to {args.total_years} -> {args.output}")
        for point in points:
            base = workdir_suffix(args.atmos, physics, point, args.co2_scaling, args.x_fe,
                                  args.overrides)
            path = restart_file(args, base)
            if source.get(point["p_target_bar"], {}).get("gpp") is None:
                print(f"  P={point['p_target_bar']:g}: no finished run in the source JSON, skipped")
            elif not os.path.isfile(path):
                print(f"  P={point['p_target_bar']:g}: missing {path}, skipped")
            else:
                restarts[point["p_target_bar"]] = {"file": path, "year": args.start_year,
                                                   "suffix": f"{base}_y{args.start_year}"}
                print(f"  P={point['p_target_bar']:g}: {path}")
        points = [point for point in points if point["p_target_bar"] in restarts]
    if args.dry_run:
        return 0

    os.environ["EXOPLASIM_N_YEARS"] = str(args.years)
    os.environ["EXOPLASIM_RUN_TIME_LIMIT_MIN"] = str(args.max_minutes)
    import model_helpers as mh

    mh.N_YEARS = args.years
    mh.RUN_TIME_LIMIT_MIN = args.max_minutes

    done = {rec["p_target_bar"]: rec for rec in load_records(args.output)}
    pending = [
        point for point in points
        if args.force or done.get(point["p_target_bar"], {}).get("gpp") is None
    ]
    if not pending:
        print("Nothing to run (all points already present).")
        return 0

    def submit_args(point):
        restart = restarts.get(point["p_target_bar"])
        suffix = restart["suffix"] if restart else workdir_suffix(
            args.atmos, physics, point, args.co2_scaling, args.x_fe, args.overrides)
        return (point["mass"], MSTAR, AU, mh.RESOLUTION, suffix,
                args.atmos, physics, args.overrides, None, "mass", args.co2_scaling, args.x_fe,
                restart and {"file": restart["file"], "year": restart["year"]})

    def store(record, point):
        record["p_target_bar"] = point["p_target_bar"]
        record["x_fe"] = args.x_fe
        record["co2_scaling"] = args.co2_scaling
        record["gas_overrides"] = args.overrides
        if args.extend:
            record["start_year"] = args.start_year
        done[point["p_target_bar"]] = record
        save_records(args.output, args, list(done.values()))
        status = ("TIMED OUT" if record.get("timed_out") else "CRASH") if record.get("crashed") \
            else f"GPP/m2={record.get('area_gpp')}  T={record.get('ts_global_C')}"
        print(f"  P={point['p_target_bar']:g} bar  M={point['mass']:g}  {status}")

    print(f"Running {len(pending)} point(s), N_YEARS={args.years}, WORKERS={mh.WORKERS}")
    def needs_build(point):
        return mh.needs_recompile(*mh.build_requirements(
            point["mass"], mh.RESOLUTION, args.atmos, physics, args.overrides,
            "mass", args.co2_scaling, args.x_fe))

    # A point that needs a PlaSim compile runs alone so workers never compile
    # at once; recheck after each, since one build can serve several points.
    while True:
        unbuilt = [point for point in pending if needs_build(point)]
        if not unbuilt:
            break
        store(mh.diag_grid_point(*submit_args(unbuilt[0])), unbuilt[0])
        pending.remove(unbuilt[0])

    if mh.WORKERS <= 1:
        for point in pending:
            store(mh.diag_grid_point(*submit_args(point)), point)
        return 0
    with ProcessPoolExecutor(max_workers=mh.WORKERS) as pool:
        futures = {pool.submit(mh.diag_grid_point, *submit_args(point)): point
                   for point in pending}
        for fut in as_completed(futures):
            point = futures[fut]
            try:
                store(fut.result(), point)
            except Exception as exc:
                print(f"Error! P={point['p_target_bar']:g} M={point['mass']:g}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
