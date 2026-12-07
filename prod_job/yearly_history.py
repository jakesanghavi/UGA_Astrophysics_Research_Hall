#!/usr/bin/env python3
"""Year-by-year GPP, LAI, temperature and TOA balance from a run's raw output.

Runs keep every year's raw `MOST.000NN` file (`clean=False`), but only the
final year is postprocessed. This reads each raw year with pyburn, in memory,
and records annual means:

    gpp_area      land GPP, cos(lat)-weighted [kg C m-2 s-1]
    gpp_pgc_yr    whole-planet land GPP [Pg C yr-1]
    lai           land leaf area index, cos(lat)-weighted (sweep JSON `lai`
                  is an unweighted cell mean, so it reads lower)
    ts_global_C   global mean surface temperature
    ts_land_C     land mean surface temperature
    toa_net       global mean net top-of-atmosphere radiation [W m-2]

    python yearly_history.py custom_earthlike_model_diag_n2_earth_pmass_co2mix_m*_P* \\
        --output history_n2_pmass_co2mix.json

Writes the JSON, <stem>.png (one line per run folder) and prints the drift
over the last --window years. Years already in the JSON are skipped, so an
interrupted job can be resubmitted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from gpp_terms import area_mean, land_gpp_summary, land_mask_from_lsm

RAW_YEAR = re.compile(r"^MOST\.(\d{5})$")
VARIABLES = ["veggpp", "veglai", "ts", "lsm", "ntr"]
# pyburn writes namelist radii as metres over this Earth radius.
PYBURN_EARTH_RADIUS_M = 6371220.0


def raw_years(workdir):
    years = []
    for name in os.listdir(workdir):
        match = RAW_YEAR.match(name)
        if match:
            years.append(int(match.group(1)))
    return sorted(years)


def _namelist_value(path, key):
    if not os.path.exists(path):
        return None
    pattern = re.compile(rf"^\s*{key}\s*=\s*([-+0-9.eE]+)", re.IGNORECASE)
    with open(path) as handle:
        for line in handle:
            match = pattern.match(line)
            if match:
                return float(match.group(1))
    return None


def planet_constants(workdir):
    """Radius [R_earth], gravity and gas constant the run was configured with."""
    radius_m = _namelist_value(os.path.join(workdir, "example.nl"), "radius")
    gravity = _namelist_value(os.path.join(workdir, "example.nl"), "gravity")
    gascon = _namelist_value(os.path.join(workdir, "planet_namelist"), "GASCON")
    if radius_m is None or gravity is None:
        raise RuntimeError(f"{workdir}: no radius/gravity in example.nl")
    return {
        "radius_rearth": radius_m / PYBURN_EARTH_RADIUS_M,
        "gravity": gravity,
        "gascon": gascon if gascon is not None else 287.0,
    }


def run_label(workdir):
    name = os.path.basename(os.path.normpath(workdir))
    pressure = re.search(r"_P(\d+(?:p\d+)?)$", name)
    mass = re.search(r"_m(\d+(?:p\d+)?)", name)
    if pressure:
        label = f"{pressure.group(1).replace('p', '.')} bar"
        if mass:
            label += f" ({float(mass.group(1).replace('p', '.')):.2f} M$_\\oplus$)"
        return label
    return name.replace("custom_earthlike_model", "") or name


def sort_key(workdir):
    match = re.search(r"_P(\d+(?:p\d+)?)$", os.path.normpath(workdir))
    return (0, float(match.group(1).replace("p", "."))) if match else (1, workdir)


def year_record(workdir, year, constants):
    from exoplasim import pyburn

    raw = os.path.join(workdir, f"MOST.{year:05d}")
    data = pyburn.dataset(
        raw, VARIABLES, mode="grid", radius=constants["radius_rearth"],
        gravity=constants["gravity"], gascon=constants["gascon"], logfile=os.devnull,
    )
    field = {key: np.asarray(data[key][0], dtype=float) for key in VARIABLES + ["lat"]}
    lat = field["lat"]
    land = land_mask_from_lsm(field["lsm"])
    _, _, gpp_area, gpp_total = land_gpp_summary(
        field["veggpp"], field["lsm"], lat, constants["radius_rearth"])
    return {
        "year": year,
        "gpp_area": gpp_area,
        "gpp_pgc_yr": gpp_total,
        "lai": area_mean(field["veglai"], lat, land),
        "ts_global_C": area_mean(field["ts"], lat) - 273.15,
        "ts_land_C": area_mean(field["ts"], lat, land) - 273.15,
        "toa_net": area_mean(field["ntr"], lat),
    }


def load_history(path):
    if not os.path.exists(path):
        return {}
    with open(path) as handle:
        return json.load(handle).get("runs", {})


def save_history(path, runs):
    for run in runs.values():
        run["years"] = sorted(run["years"], key=lambda rec: rec["year"])
    with open(path, "w") as handle:
        json.dump({"runs": runs}, handle, indent=1)
        handle.write("\n")


def drift(years, key, window):
    """Change per decade from a linear fit over the last `window` years."""
    recs = years[-window:]
    if len(recs) < 3:
        return None
    x = np.array([rec["year"] for rec in recs], dtype=float)
    y = np.array([rec[key] for rec in recs], dtype=float)
    return float(np.polyfit(x, y, 1)[0] * 10.0)


def print_summary(runs, window):
    print(f"\nLast year and drift per decade over the last {window} years:")
    print(f"{'run':<24} {'yrs':>4} {'GPP Pg/yr':>10} {'/dec':>7} {'LAI':>6} {'/dec':>7} "
          f"{'T glob':>7} {'/dec':>6} {'TOA':>6}")
    for name in sorted(runs, key=lambda n: sort_key(runs[n]["workdir"])):
        years = runs[name]["years"]
        if not years:
            continue
        last = years[-1]
        d_gpp = drift(years, "gpp_pgc_yr", window)
        d_lai = drift(years, "lai", window)
        d_ts = drift(years, "ts_global_C", window)

        def fmt(value, spec):
            return format(value, spec) if value is not None else "-"

        label = run_label(runs[name]["workdir"]).replace("$_\\oplus$", "E")
        print(f"{label:<24} {len(years):>4} {last['gpp_pgc_yr']:>10.1f} {fmt(d_gpp, '>+7.2f')} "
              f"{last['lai']:>6.2f} {fmt(d_lai, '>+7.3f')} {last['ts_global_C']:>7.1f} "
              f"{fmt(d_ts, '>+6.2f')} {last['toa_net']:>+6.1f}")


def plot_history(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("gpp_pgc_yr", "Whole-planet GPP [Pg C yr$^{-1}$]"),
        ("lai", "Land leaf area index"),
        ("ts_global_C", "Global mean surface temperature [$^\\circ$C]"),
        ("toa_net", "Net TOA radiation [W m$^{-2}$]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    names = sorted(runs, key=lambda n: sort_key(runs[n]["workdir"]))
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(names), 1)))
    for ax, (key, ylabel) in zip(axes.flat, panels):
        for color, name in zip(colors, names):
            years = runs[name]["years"]
            ax.plot([rec["year"] + 1 for rec in years], [rec[key] for rec in years],
                    color=color, lw=1.4, marker="o" if len(years) < 3 else None,
                    ms=3, label=run_label(runs[name]["workdir"]))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[1, 1].axhline(0.0, color="0.5", lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel("Model year")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workdirs", nargs="+", help="run folders (globs are expanded)")
    parser.add_argument("--output", default="yearly_history.json")
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("EXOPLASIM_WORKERS", os.cpu_count() or 1)))
    parser.add_argument("--every", type=int, default=1,
                        help="read every Nth year (the last year is always read)")
    parser.add_argument("--window", type=int, default=20,
                        help="years used for the drift estimate")
    parser.add_argument("--force", action="store_true", help="reread years already saved")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    workdirs = []
    for pattern in args.workdirs:
        matches = glob.glob(pattern) or [pattern]
        workdirs.extend(path for path in matches if os.path.isdir(path))
    workdirs = sorted(set(workdirs), key=sort_key)
    if not workdirs:
        print("No run folders found.")
        return 1

    runs = {} if args.force else load_history(args.output)
    tasks = []
    constants = {}
    for workdir in workdirs:
        name = os.path.basename(os.path.normpath(workdir))
        constants[name] = planet_constants(workdir)
        run = runs.setdefault(name, {"workdir": workdir, "years": []})
        run["workdir"] = workdir
        run.update(constants[name])
        have = {rec["year"] for rec in run["years"]}
        years = raw_years(workdir)
        wanted = set(years[::args.every]) | set(years[-1:])
        missing = sorted(wanted - have)
        print(f"{name}: {len(years)} raw years, {len(missing)} to read")
        tasks.extend((workdir, name, year) for year in missing)

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(year_record, workdir, year, constants[name]): (name, year)
                   for workdir, name, year in tasks}
        for fut in as_completed(futures):
            name, year = futures[fut]
            try:
                runs[name]["years"].append(fut.result())
            except Exception as exc:
                print(f"  {name} year {year}: {exc}")
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} years read")
                save_history(args.output, runs)

    save_history(args.output, runs)
    print_summary(runs, args.window)
    plot_history(runs, os.path.splitext(args.output)[0] + ".png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
