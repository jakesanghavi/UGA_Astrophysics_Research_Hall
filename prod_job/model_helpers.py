import exoplasim as exo
import numpy as np
from matplotlib import pyplot as plt
from veg_utils import calc_f_ret_big_rcb, calc_r_c, calc_r_B, calc_rho_rcb, calc_m_atm, calc_r_prime_b, calc_hz_percentiles
from constants import mearth, Gsi, pi, rearth, lsol, rsol, sigma_SB
from atm_mass_frac import evolve_atmosphere
from atmos_presets import (
    GAS_KEYS,
    apply_atmos_preset,
    apply_physics_mode,
    column_setup,
    co2_ppmv_from_params,
    o2_ppmv_from_params,
    default_ozone,
    grid_workdir_suffix,
    resolve_x_fe,
    X_FE_EARTH,
    mass_file_token,
    model_layers,
    model_precision,
    resolve_co2_scaling,
    resolve_pressure_scaling,
    scale_partial_pressures,
    scenario_tag,
    resolve_atmos_type,
    resolve_physics_mode,
    snap_timestep_min,
    sweep_json_name,
    thermo_from_params,
    timestep_pressure_factor,
    total_pressure_bar,
)
from gpp_terms import (
    T_HOT_C, T_KILL_C, plant_co2_ppmv, plant_o2_ppmv, beta_co2_ppmv,
    base_record, land_gpp_summary,
    area_mean,
)
import sys
import json
import hashlib
import shutil
import os
import signal
import time
import subprocess
import base64
import pickle
import uuid
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed

### PLANET CONFIGURATION ###
# Read from the environment so spawned worker processes see the caller's value.
N_YEARS = int(os.environ.get("EXOPLASIM_N_YEARS", "3"))
# Wall-clock budget [min] for one grid point, across all retries. 0 = none.
# When it runs out the ExoPlaSim process group is killed and the point is
# recorded as crashed (timed_out on diagnostic records) without retrying:
# a retry would use a smaller timestep and take longer still.
RUN_TIME_LIMIT_MIN = float(os.environ.get("EXOPLASIM_RUN_TIME_LIMIT_MIN", "0"))
TIMED_OUT = "timed_out"
X_fe = X_FE_EARTH
X_fe_m=0.081
RESOLUTION = 'T21'
# For some reason N=6 crashes everything
# NCPUS (MPI ranks per model) and WORKERS (planets run concurrently) can be set
# from the environment so a batch script can size them to the SLURM allocation.
# Keep WORKERS * NCPUS <= available cores. The defaults suit a local machine.
NCPUS = int(os.environ.get("EXOPLASIM_NCPUS", "4"))
# Each worker launches its own ExoPlaSim process using NCPUS MPI ranks.
# WORKERS = 1 reproduces the original fully sequential behavior.
WORKERS = int(os.environ.get("EXOPLASIM_WORKERS", "2"))
# On a crash, retry the run this many times before recording the point as
# crashed. Each retry uses a fresh seed AND a smaller timestep (see below).
MAX_RETRIES = 2

# Model timestep in minutes. ExoPlaSim's T21 default is 45 min, tuned for
# Earth's gravity and ~1 bar. Low-gravity planets have a larger atmospheric
# scale height, and P far from 1 bar (92 bar / 6 mbar) also needs a finer
# step. calculate_veg scales with g and with P, then halves on each retry,
# floored at MIN_TIMESTEP_MIN and snapped to a 1440-minute-day divisor.
BASE_TIMESTEP_MIN = 45.0
MIN_TIMESTEP_MIN = 3.0
G_EARTH = 9.80665

NLAYERS = 10
PRECISION = 4
OUTPUT_TYPE = '.nc'
PLANET_NAME = 'EARTH'
# MPs = [0.1, 0.15, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.00]

# Vegetation settings
VEGETATION = 2
VEGACCEL = 1
INIT_GROWTH = 0.5
WET_SOIL = True
BASE_FLUX = 1367

# Planet Comparison to Earth
PRESSURE_FRACTION = 1
MASS_RATIO=3
#MSTARS = [0.1, 0.5, 1, 1.25, 1.5, 2, 5, 9]
# MSTARS = [0.7, 0.8, 0.9, 1.0, 1.1]
MSTARS = [0.8, 1.0, 1.2]
#MSTARS = [0.1, 0.5, 1, 1.25, 1.5, 2]

# Gas settings
F_INIT = 0.01
# Composition mix. Routed from run_model.py (see ATMOSPHERES.md).
#   evolved / n2 / co2 / mars, plus venus_surface and mars_surface.
#   aliases: earth→n2, venus→co2. co2/mars are ~1 bar mixes, not 92 bar / 6 mbar.
ATMOS_TYPE = os.environ.get("EXOPLASIM_ATMOS", "n2")
# PlaSim R and κ. earth / mars / other — see ATMOSPHERES.md.
PHYSICS_MODE = os.environ.get("EXOPLASIM_PHYSICS", "earth")

_SIMBA_PATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plasim_patches", "simba.f90")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plasim_dir():
    return os.path.join(os.path.dirname(exo.__file__), "plasim")


def ensure_simba_patch():
    """Copy plasim_patches/simba.f90 into the ExoPlaSim src tree; return its sha256."""
    if not os.path.isfile(_SIMBA_PATCH):
        raise FileNotFoundError("SIMBA patch missing: %s" % _SIMBA_PATCH)
    dest = os.path.join(_plasim_dir(), "src", "simba.f90")
    digest = _sha256_file(_SIMBA_PATCH)
    if not (os.path.isfile(dest) and _sha256_file(dest) == digest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(_SIMBA_PATCH, dest)
    return digest


# ExoPlaSim names binaries most_plasim_t<res>_l<layers>_p<ncpus>.x, ignoring
# precision and mars=True, and reuses whatever binary has that name. Record
# what each binary was built with so a precision/mars/SIMBA change rebuilds it.
def _build_stamps_path():
    return os.path.join(_plasim_dir(), ".build_stamps.json")


def _read_build_stamps():
    try:
        with open(_build_stamps_path()) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def build_key(resolution, layers, ncpus):
    return f"{resolution.lower()}_l{int(layers)}_p{int(ncpus)}"


def build_signature(simba_sha, precision, mars):
    return f"simba={simba_sha} precision={int(precision)} mars={bool(mars)}"


def needs_recompile(key, signature):
    return _read_build_stamps().get(key) != signature


def mark_compiled(key, signature):
    stamps = _read_build_stamps()
    stamps[key] = signature
    with open(_build_stamps_path(), "w") as handle:
        json.dump(stamps, handle, indent=2)


os.environ["GFORTRAN_ERROR_BACKTRACE"] = "1"
os.environ["GFORTRAN_UNBUFFERED_ALL"] = "1"
os.environ["FORTRAN_STDOUT_UNIT"] = "6"
os.environ["PYTHONFAULTHANDLER"] = "1"

# Homebrew gfortran/mpif90 cannot find libSystem on macOS unless SDKROOT is set
# ("ld: library 'System' not found"), and ExoPlaSim ignores the failed compile.
if sys.platform == "darwin" and "SDKROOT" not in os.environ:
    try:
        os.environ["SDKROOT"] = subprocess.run(
            ["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass

def get_lxuv0_from_bolometric(L_bol_present):
    L_bol_watts = L_bol_present

    f_sat = 10**(-3.02)
    Lxuv0_watts = L_bol_watts * f_sat
    
    return Lxuv0_watts

# Estimate radius of the planet based on its mass
# This is based on "The mass–radius relation of exoplanets revisited" by Müller et al. 2024
def piecewise_radius_estimate(mass_ratio):
    # Small/rocky planets, like Earth
    if mass_ratio < 4.37:
        return 1.02 * (mass_ratio**0.27)
    # Intermediate-mass planets
    # H/He envelopes no longer neglible, so radius grows faster with mass than before
    if mass_ratio < 127:
        return 0.56 * (mass_ratio**0.67)
    # Massive planets, mass dominated by light gas.
    # Radius becomes almost constant and independent of mass
    # This gas is semi-degenerate, leading to the constant relation
    return 18.6 * (mass_ratio ** (-0.06))

def radius_noack(m_p, x_fe=None):
    """Noack & Lasbleis (2020) Eq. 5 radius [R_earth]; x_fe is bulk iron fraction."""
    return 1000*((7030 - 1840 * resolve_x_fe(x_fe))*(m_p)**0.282)/rearth


def planet_bulk(mass_ratio, x_fe=None):
    """Gravity and radius for one planet mass (Noack mass-radius)."""
    radius = radius_noack(mass_ratio, x_fe)
    gravity = G_EARTH * mass_ratio / (radius ** 2)
    return {"radius": radius, "gravity": gravity}


def atmosphere_scale_factors(mass_ratio, pressure_scaling="fixed", x_fe=None):
    """(pressure_factor, gravity_factor) relative to the Earth-like 1 M_earth planet.

    mass scaling ties the atmosphere to the rocky mantle,
    M_atm ∝ M_p (1 - CMF) (Steinmeyer et al. 2026), so
    P = M_atm g / (4 pi R^2) goes as M^2 (1 - CMF) / R^4. Normalizing to the
    Earth-like 1 M_earth planet (R = 1.001, g = 9.78) keeps it at the preset
    pressure. With Earth-like iron this is the M^2 / R^4 scaling.
    """
    bulk = planet_bulk(mass_ratio, x_fe)
    ref = planet_bulk(1.0, X_FE_EARTH)
    gravity_factor = bulk["gravity"] / ref["gravity"]
    if resolve_pressure_scaling(pressure_scaling) == "fixed":
        return 1.0, gravity_factor
    mantle = (1.0 - cmf_noack(x_fe)) / (1.0 - cmf_noack(X_FE_EARTH))
    pressure_factor = mass_ratio ** 2 * (ref["radius"] / bulk["radius"]) ** 4 * mantle
    return pressure_factor, gravity_factor


def base_atmosphere(mass_ratio, atmos_type, atmos_params=None,
                    pressure_scaling="fixed", co2_scaling="mixing_ratio", x_fe=None):
    """(params, preset): planet_params with the preset gases, PRESSURE_FRACTION
    and the mass scaling applied. No H/He envelope.

    Returns a fresh copy so concurrent grid points never clobber each other.
    """
    params = dict(planet_params)
    preset = apply_atmos_preset(params, atmos_type, overrides=atmos_params)
    if PRESSURE_FRACTION != 1:
        for gas_key in GAS_KEYS:
            if gas_key in params:
                params[gas_key] *= PRESSURE_FRACTION
    pressure_factor, gravity_factor = atmosphere_scale_factors(
        mass_ratio, pressure_scaling, x_fe)
    scale_partial_pressures(params, pressure_factor, gravity_factor,
                            co2_scaling=resolve_co2_scaling(co2_scaling))
    return params, preset


def build_requirements(mass_ratio, resolution="T21", atmos_type=None, physics_mode=None,
                       atmos_params=None, pressure_scaling="fixed", co2_scaling="mixing_ratio",
                       x_fe=None):
    """(build_key, signature) calculate_veg will compile for this planet.

    Lets run_model.py tell whether a sweep needs a compile before starting
    concurrent workers. The H/He envelope is left out; it never moves the
    surface pressure across a precision or layer threshold.
    """
    atmos_type = resolve_atmos_type(atmos_type or ATMOS_TYPE)
    physics_mode = resolve_physics_mode(physics_mode or PHYSICS_MODE)
    params, _ = base_atmosphere(mass_ratio, atmos_type, atmos_params,
                                pressure_scaling, co2_scaling, x_fe)
    p_surf = total_pressure_bar(params)
    key = build_key(resolution, model_layers(p_surf, default=NLAYERS), NCPUS)
    signature = build_signature(
        _sha256_file(_SIMBA_PATCH),
        model_precision(p_surf, default=PRECISION),
        physics_mode == "mars",
    )
    return key, signature


def planet_timestep(gravity, attempt=0, p_surf_bar=1.0):
    """PlaSim timestep [min], scaled by the stricter of g and P, halved on each retry.

    The smaller factor is used rather than the product: low-mass planets with
    mass-scaled pressure (0.1-0.5 bar) already run stably at their g-scaled
    step. The floor is MIN_TIMESTEP_MIN unless the pressure factor alone asks
    for less (thick columns start at THICK_TIMESTEP_MIN).
    """
    g_factor = min(1.0, gravity / G_EARTH)
    p_factor = timestep_pressure_factor(p_surf_bar)
    dt = BASE_TIMESTEP_MIN * min(g_factor, p_factor) / (2 ** attempt)
    floor = min(MIN_TIMESTEP_MIN, BASE_TIMESTEP_MIN * p_factor)
    return snap_timestep_min(dt, floor=floor)


def planet_starlight(mstar, au):
    """Stellar Teff and TOA flux for this (M*, AU)."""
    startemp, flux = stellar_mass_to_temp_flux(mstar, au)
    return {"startemp": startemp, "flux": flux}


def planet_configure_extras(atmos_type, configure_kwargs=None):
    """Earth-day defaults plus ozone for the mix; config may override."""
    extras = dict(configure_kwargs or {})
    extras.setdefault("ozone", default_ozone(atmos_type))
    extras.setdefault("rotationperiod", 1.0)
    extras.setdefault("synchronous", False)
    return extras

def cmf_noack(x_fe=None):
    """Noack & Lasbleis (2020) Eq. 8: pure-iron core mass fraction."""
    return (resolve_x_fe(x_fe) - X_fe_m)/(1-X_fe_m)

def core_radius_noack(m_p, cmf):
    return 1000*(4850*(cmf**0.328)*(m_p)**0.266)

def core_density_noack(m_p, cmf, r_c):
    return (cmf*m_p*mearth)/(4/3 * np.pi * ((r_c)**3))

def core_mass_noack(r_c, rho_c):
    return (4/3)*np.pi*(r_c**3)*rho_c

def try_run_planet(planet, years, time_limit_s=None):
    # Serialize planet into base64 string for passing via stdin
    data = pickle.dumps(planet)
    b64 = base64.b64encode(data).decode()

    # Run all requested years inside a single isolated subprocess instead of
    # spawning one interpreter per year. Postprocessing is skipped for every
    # year except the last: the caller only inspects the final year, so this
    # avoids redundant pyburn passes while producing bit-identical physics and
    # final-year output.
    code = f"""
import pickle, base64, exoplasim

planet = pickle.loads(base64.b64decode(input()))

n = {int(years)}
if n > 1:
    planet.run(years=n - 1, postprocess=False, clean=False)
planet.run(years=1, postprocess=True, clean=False)

print(base64.b64encode(pickle.dumps(planet)).decode())
"""

    # Own session, so a timeout can kill mpiexec and every MPI rank with it.
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(b64.encode(), timeout=time_limit_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        print(f"[try_run_planet] killed after {time_limit_s / 60:.1f} min time limit")
        return TIMED_OUT

    # Crash case (SIGILL, segfault, etc)
    if proc.returncode != 0:
        print(f"[try_run_planet] subprocess exited with code {proc.returncode}")
        if stderr:
            print("STDERR (tail):\n", stderr.decode()[-2000:])
        return 0

    out_b64 = stdout.decode().strip()
    return pickle.loads(base64.b64decode(out_b64))


planet_params = {
        'vegetation': VEGETATION,
        'vegaccel': VEGACCEL,
        'initgrowth': INIT_GROWTH,
        'wetsoil': WET_SOIL,
        'pH2': 0.0,
        'pHe': 5.24e-6,
        'pN2': 0.78084,
        'pO2': 0.20946,
        'pCO2': 400.0e-6,
        'pAr': 9.34e-3,
        'pNe': 18.18e-6,
        'pKr': 1.14e-6,
        'pH2O': 0.01,
        'pCH4': 0.0
    }

# calculate_veg overwrites gases from atmos_type / atmos_params, then PRESSURE_FRACTION.

mass_grid = np.array([
    0.010, 0.015, 0.020, 0.030, 0.040, 0.050, 0.060,
    0.070, 0.072, 0.075, 0.080, 0.090, 0.100, 0.110,
    0.130, 0.150, 0.170, 0.200, 0.300, 0.400, 0.500,
    0.600, 0.700, 0.800, 0.900, 1.000, 1.100, 1.200,
    1.300, 1.400
])

teff_grid = np.array([
    2142., 2406., 2545., 2706., 2784., 2831., 2870.,
    2906., 2911., 2919., 2931., 2956., 2998., 3016.,
    3052., 3088., 3127., 3196., 3404., 3582., 3731.,
    3868., 3998., 4120., 4232., 4330., 4421., 4505.,
    4588., 4671.
])

log_L_grid = np.array([
    -3.13, -2.79, -2.57, -2.17, -1.92, -1.74, -1.61,
    -1.51, -1.49, -1.46, -1.42, -1.36, -1.44, -1.39,
    -1.32, -1.25, -1.18, -1.10, -0.86, -0.68, -0.54,
    -0.42, -0.31, -0.21, -0.13, -0.05,  0.02,  0.09,
     0.15,  0.22
])

get_teff = interp1d(
    mass_grid, teff_grid,
    kind='linear',
    bounds_error=False,
    fill_value='extrapolate'
)

get_logL = interp1d(
    mass_grid, log_L_grid,
    kind='linear',
    bounds_error=False,
    fill_value='extrapolate'
)

mass_grid_2_gyr = np.array([
    0.070, 0.072, 0.075, 0.080, 0.090, 0.100, 0.110, 0.130, 0.150, 0.170,
    0.200, 0.300, 0.400, 0.500, 0.600, 0.700, 0.800, 0.900, 1.000, 1.100, 1.200
])

teff_grid_2_gyr = np.array([
    1631., 1790., 2041., 2343., 2644., 2811., 2916., 3046., 3131., 3192.,
    3262., 3416., 3520., 3680., 3979., 4418., 4878., 5297., 5697., 5996., 6053.
])

# Logarithmic luminosities log(L/L_sun) at 2 Gyr
log_l_grid_2gyr = np.array([
    -4.22, -4.05, -3.81, -3.52, -3.21, -3.02, -2.88, -2.69, -2.54, -2.42,
    -2.28, -1.94, -1.68, -1.42, -1.13, -0.83, -0.54, -0.27, -0.01,  0.25,  0.45
])

teff_grid_4_gyr = np.array([
    1631., 1790., 2041., 2343., 2644., 2811., 2916., 3046., 3131., 3192.,
    3262., 3416., 3520., 3680., 3979., 4418., 4878., 5297., 5697., 5996., 6053.
])

# Logarithmic luminosities log(L/L_sun) at 4 Gyr

log_l_grid_4gyr = np.array([
    -4.29, -4.12, -3.88, -3.58, -3.25, -3.06, -2.92, -2.73, -2.58, -2.46,
    -2.32, -1.97, -1.71, -1.45, -1.15, -0.85, -0.56, -0.29, -0.03,  0.23,  0.43
])

get_2gyr_logL = interp1d(mass_grid_2_gyr, log_l_grid_4gyr, kind='linear', bounds_error=False, fill_value="extrapolate")
get_2gyr_teff = interp1d(mass_grid_2_gyr, teff_grid_4_gyr, kind='linear', bounds_error=False, fill_value="extrapolate")

# A 1 M_sun star is the present-day Sun. The 4 Gyr table's 1 M_sun star has
# 0.93 L_sun (1270 W/m2 at 1 AU) and left the 1 bar Earth near 0 C.
SUN_TEFF_K = 5772.0


def stellar_mass_to_temp_flux(M_star, a):
    if np.isclose(M_star, 1.0):
        startemp, L_star = SUN_TEFF_K, lsol
    else:
        startemp = float(get_2gyr_teff(M_star))
        L_star = (10**float(get_2gyr_logL(M_star))) * lsol

    a_m = a * 1.496e11

    flux = L_star / (4 * np.pi * a_m**2)

    return startemp, flux

def _inspect_first(planet, names, tavg=False):
    """Return the first inspect() name that exists; try tavg=True as fallback."""
    for use_tavg in (tavg, True):
        for name in names:
            try:
                return planet.inspect(name, tavg=use_tavg)
            except Exception:
                continue
    return None


def extract_gpp_diagnostics(
    planet,
    local_params,
    mass_ratio,
    mstar,
    au,
    atmos_type,
    avg_gpp,
    tot_gpp,
    gravity,
    radius,
    toa_flux,
    startemp,
    physics_mode="earth",
):
    """Land-mean SIMBA GPP factors from a finished planet's postprocessed output."""
    from gpp_terms import land_mask_from_lsm, summarize_from_fields

    lsm = _inspect_first(planet, ["lsm"])
    if lsm is None:
        raise RuntimeError("could not inspect land mask (lsm)")

    fields = {
        "gpp": _inspect_first(planet, ["veggpp"]),
        "gppl": _inspect_first(planet, ["vegppl"]),
        "gppw": _inspect_first(planet, ["vegppw"]),
        "lai": _inspect_first(planet, ["veglai"]),
        "ts": _inspect_first(planet, ["ts", "tsa"]),
        "rss": _inspect_first(planet, ["rss"]),
        "ssru": _inspect_first(planet, ["ssru"]),
        "mrso": _inspect_first(planet, ["mrso"]),
        "evap": _inspect_first(planet, ["evap"]),
    }
    missing = [k for k in ("gpp", "gppl", "gppw", "lai", "ts", "rss") if fields[k] is None]
    if missing:
        raise RuntimeError(f"missing inspect fields for GPP diagnostics: {missing}")

    record = summarize_from_fields(
        gpp=fields["gpp"],
        gppl=fields["gppl"],
        gppw=fields["gppw"],
        lai=fields["lai"],
        ts=fields["ts"],
        rss=fields["rss"],
        ssru=fields["ssru"],
        mrso=fields["mrso"],
        evap=fields["evap"],
        land_mask=land_mask_from_lsm(lsm),
        params=local_params,
        mass_ratio=mass_ratio,
        mstar=mstar,
        au=au,
        atmos_type=atmos_type,
        gravity=gravity,
        radius=radius,
        toa_flux=toa_flux,
        startemp=startemp,
        avg_gpp=avg_gpp,
        tot_gpp=tot_gpp,
        physics_mode=physics_mode,
    )
    lat = _inspect_first(planet, ["lat"])
    if lat is not None:
        land = land_mask_from_lsm(lsm)
        _, _, area_gpp, planet_gpp = land_gpp_summary(fields["gpp"], lsm, lat, radius)
        record["area_gpp"] = area_gpp
        record["planet_gpp_pgc_yr"] = planet_gpp
        record["ts_global_C"] = area_mean(fields["ts"], lat) - 273.15
        record["ts_land_area_C"] = area_mean(fields["ts"], lat, land) - 273.15
    return record


def restart_timestep(restart_file):
    """MPSTEP [min] from the plasim_namelist next to a restart file."""
    path = os.path.join(os.path.dirname(os.path.abspath(restart_file)), "plasim_namelist")
    with open(path) as handle:
        for line in handle:
            key, _, value = line.partition("=")
            if key.strip().upper() == "MPSTEP":
                return float(value.strip().rstrip(","))
    raise RuntimeError(f"no MPSTEP in {path}")


def calculate_veg(
    mass_ratio,
    mstar,
    au,
    resolution,
    to_append,
    atmos_type=None,
    physics_mode=None,
    atmos_params=None,
    diagnostics=False,
    configure_kwargs=None,
    pressure_scaling="fixed",
    co2_scaling="mixing_ratio",
    x_fe=None,
    restart=None,
):
    """restart: {"file": MOST_REST path, "year": first year number} continues an
    earlier run from its restart file with that run's timestep."""
    bulk = planet_bulk(mass_ratio, x_fe)
    r_new = bulk["radius"]
    g_new = bulk["gravity"]
    light = planet_starlight(mstar, au)
    startemp, flux = light["startemp"], light["flux"]
    atmos_type = resolve_atmos_type(atmos_type or ATMOS_TYPE)
    physics_mode = resolve_physics_mode(physics_mode or PHYSICS_MODE)

    # Cap flux as it crashes model at low AU
    # flux = min(flux, 2000)

    local_params, preset = base_atmosphere(
        mass_ratio, atmos_type, atmos_params, pressure_scaling, co2_scaling, x_fe,
    )

    local_params['gravity'] = g_new
    local_params['radius'] = r_new
    local_params['startemp'] = startemp
    local_params['flux'] = flux
    local_params.update(planet_configure_extras(atmos_type, configure_kwargs))
    
    if preset["apply_hhe"]:
        CMF = cmf_noack(x_fe)
        r_c = core_radius_noack(mass_ratio, CMF)
        rhoc = core_density_noack(mass_ratio, CMF, r_c)
        m_c = core_mass_noack(r_c, rhoc)/mass_ratio
        r_rcb = 2 * r_c
        t_eq = 255
        r_b = calc_r_B(m_c, t_eq)
        rho_rcb = calc_rho_rcb(r_b, r_rcb)
        r_prime_b = calc_r_prime_b(r_b)
        log_L = float(get_logL(mstar))
        L_star = (10**log_L) * lsol
        Lxuv0 = get_lxuv0_from_bolometric(L_star)

        retained_frac = np.clip(calc_f_ret_big_rcb(m_c, t_eq, r_c, r_rcb), 0, 0.5)
        times, GCRs, xuvs = evolve_atmosphere(
                    M_p=mass_ratio,
                    a_AU=au,
                    t_disk_Myr=3.0,
                    t_end_Gyr=5.0,
                    init=F_INIT,
                    dusty=True,
                    eta=0.1,
                    Lnow=L_star,
                    t_sat_Myr=100,
                    decay_index=1.1,
                    M_star = mstar
                )

        # Targeting a time of 4.5 Gyr
        target_time = 4.5 * 10**9
        mask = times > target_time
        target_index = np.argmax(mask)
        F = GCRs[target_index]
        
        # If time is greater than max time, that means there has been no gas retained
        # as the simulation stops when M_atm == 0
        if target_index <= 0:
            F = 0
        local_params['pHe'] = 0.25 * Gsi * F * retained_frac * (mass_ratio * mearth) ** 2 * 10 ** (-10)  / (4 * pi * (r_new * rearth) ** 4)
        local_params['pH2'] = 0.75 * Gsi * F * retained_frac * (mass_ratio * mearth) ** 2 *  10 ** (-10) / (4 * pi * (r_new * rearth) ** 4)

    model_kwargs = apply_physics_mode(local_params, physics_mode)
    p_surf = total_pressure_bar(local_params)
    p_h2o = float(local_params.get("pH2O", 0.0) or 0.0)
    for key, value in column_setup(p_surf, p_h2o_bar=p_h2o).items():
        if key == "otherargs":
            merged = dict(value)
            merged.update(local_params.get("otherargs") or {})
            local_params["otherargs"] = merged
        else:
            local_params.setdefault(key, value)
    run_precision = model_precision(p_surf, default=PRECISION)
    run_layers = model_layers(p_surf, default=NLAYERS)
    thermo = thermo_from_params(local_params)
    print(
        f"[calculate_veg] atmos={atmos_type} physics={physics_mode} "
        f"pressure_scaling={pressure_scaling} co2_scaling={co2_scaling} "
        f"pCO2={local_params.get('pCO2', 0.0) * 1e6:.1f} ubar "
        f"P={p_surf:.5g} bar modeltop={local_params.get('modeltop', 'default')} "
        f"vtype={local_params.get('vtype', 'default')} "
        f"drycore={local_params.get('drycore', False)} "
        f"precision={run_precision} layers={run_layers} "
        f"mmw={thermo['mmw']:.4f} g/mol gascon={thermo['gascon']:.3f} "
        f"akap={thermo['akap']:.4f} (earth mode leaves akap=0.286; "
        f"other writes this akap; mars uses p_mars.f90)"
    )

    # When running grid points concurrently, each planet launches its own
    # mpiexec. Without this, every mpiexec binds its ranks starting at core 0,
    # so concurrent runs fight over the same cores. "--bind-to none" lets the OS
    # scheduler spread them across all cores. Single-run behavior is unchanged.
    mpi_opts = "--bind-to none" if WORKERS > 1 else None

    # Low-gravity planets (especially at high insolation) can still hit an
    # intermittent, weather- (and therefore seed-) dependent numerical
    # instability in PlaSim's surface-flux scheme ("negative z/z0"). Retry a
    # crashed run up to MAX_RETRIES times, each time with a fresh random seed AND
    # a smaller timestep. If every attempt crashes, the GPP entries are None so the
    # caller can tell a genuine crash apart from a real zero-vegetation result.
    planet = None
    timed_out = False
    deadline = time.monotonic() + RUN_TIME_LIMIT_MIN * 60 if RUN_TIME_LIMIT_MIN > 0 else None
    for attempt in range(MAX_RETRIES + 1):
        # Halve the timestep on each retry (down to the floor); a finer step is a
        # more deterministic stability fix than reseeding alone.
        if restart is None:
            local_params['timestep'] = planet_timestep(
                g_new, attempt=attempt, p_surf_bar=p_surf
            )
        else:
            dt0 = restart_timestep(restart["file"])
            local_params['timestep'] = snap_timestep_min(
                dt0 / (2 ** attempt), floor=min(MIN_TIMESTEP_MIN, dt0))
            local_params['restartfile'] = os.path.abspath(restart["file"])
        try:
            shutil.rmtree(f"custom_earthlike_model{to_append}")
            shutil.rmtree(f"custom_earthlike_model_crashed{to_append}")
        except:
            pass

        key = build_key(resolution, run_layers, NCPUS)
        signature = build_signature(
            ensure_simba_patch(), run_precision, model_kwargs["mars"]
        )
        need_recompile = needs_recompile(key, signature)
        planet = exo.Model(
            workdir=f"custom_earthlike_model{to_append}",
            modelname=f"custom_earthlike_model{to_append}",
            resolution=resolution,
            ncpus=NCPUS,
            layers=run_layers,
            precision=run_precision,
            outputtype=OUTPUT_TYPE,
            mpi_opts=mpi_opts,
            mars=model_kwargs["mars"],
            recompile=need_recompile,
        )
        # exo.Model does not check the compile; a failed build leaves no binary.
        if not os.path.isfile(os.path.join(planet.workdir, planet.executable)):
            raise RuntimeError(
                f"PlaSim build failed: {planet.executable} missing from {planet.workdir}"
            )
        if need_recompile:
            mark_compiled(key, signature)

        planet.debug = True
        planet.verbose = True
        if restart is not None:
            planet.currentyear = int(restart["year"])

        planet.configure(**local_params)
        air_ppmv = co2_ppmv_from_params(local_params)
        p_bar = total_pressure_bar(local_params)
        plant_ppmv = plant_co2_ppmv(air_ppmv, p_bar)
        plant_o2 = plant_o2_ppmv(o2_ppmv_from_params(local_params), p_bar)
        planet._edit_namelist("vegmod_namelist", "CO2VEG", str(plant_ppmv))
        planet._edit_namelist("vegmod_namelist", "CO2BETA",
                              str(beta_co2_ppmv(plant_ppmv, plant_o2)))
        planet._edit_namelist("vegmod_namelist", "T_HOT", str(T_HOT_C))
        planet._edit_namelist("vegmod_namelist", "T_KILL", str(T_KILL_C))
        # Distinct nonzero seed per attempt, from OS entropy so it is independent
        # across worker processes. PlaSim seeds its initial white-noise
        # perturbation from this instead of the wall clock.
        seed = int.from_bytes(os.urandom(4), "little") % (2 ** 31 - 1) or 1
        planet._edit_namelist("plasim_namelist", "SEED", str(seed))
        planet.exportcfg()

        remaining = None if deadline is None else max(deadline - time.monotonic(), 1.0)
        planet = try_run_planet(planet, N_YEARS, remaining)
        if planet is TIMED_OUT:
            timed_out = True
            planet = None
            print(f"[calculate_veg] time limit ({RUN_TIME_LIMIT_MIN:g} min) reached "
                  f"(mass={mass_ratio}, P={p_surf:.3g} bar); recording as crashed, no retry")
            break

        if planet != 0 and planet is not None:
            break  # success

        if attempt < MAX_RETRIES:
            print(f"[calculate_veg] run crashed (mass={mass_ratio}, mstar={mstar}, "
                  f"au={au}); retrying with a new seed and half the timestep "
                  f"({attempt + 1}/{MAX_RETRIES})")

    if planet == 0 or planet is None:
        # Every attempt crashed: distinct from a genuine zero-vegetation result.
        # Mix / column knobs still go on the record so diagnostic plots can
        # compare P, plant CO2, β, and the vertical-grid settings.
        if diagnostics:
            record = base_record(
                mass_ratio=mass_ratio,
                mstar=mstar,
                au=au,
                atmos_type=atmos_type,
                physics_mode=physics_mode,
                crashed=True,
                gravity=g_new,
                radius=r_new,
                toa_flux=flux,
                startemp=startemp,
                params=local_params,
            )
            record["timed_out"] = timed_out
            return record
        return [None, None, None, None]

    veg = planet.inspect("veggpp", tavg=True)
    lsm = planet.inspect("lsm")
    lat = planet.inspect("lat")
    average_veg, tot_veg, area_veg, planet_veg = land_gpp_summary(veg, lsm, lat, r_new)

    if diagnostics:
        return extract_gpp_diagnostics(
            planet,
            local_params,
            mass_ratio,
            mstar,
            au,
            atmos_type,
            average_veg,
            tot_veg,
            g_new,
            r_new,
            flux,
            startemp,
            physics_mode=physics_mode,
        )
        
    return [average_veg, tot_veg, area_veg, planet_veg]


def diag_grid_point(mass_ratio, mstar, au, resolution, workdir_suffix, atmos_type,
                    physics_mode=None, atmos_params=None, configure_kwargs=None,
                    pressure_scaling="fixed", co2_scaling="mixing_ratio", x_fe=None,
                    restart=None):
    """Worker entry for the GPP-term diagnostic (isolated process, like `_grid_point`)."""
    return calculate_veg(
        mass_ratio,
        mstar,
        au,
        resolution,
        workdir_suffix,
        atmos_type=atmos_type,
        physics_mode=physics_mode,
        atmos_params=atmos_params,
        diagnostics=True,
        configure_kwargs=configure_kwargs,
        pressure_scaling=pressure_scaling,
        co2_scaling=co2_scaling,
        x_fe=x_fe,
        restart=restart,
    )


def _grid_point(mass_ratio, mstar, au, resolution, workdir_suffix,
                atmos_type, physics_mode, atmos_params, configure_kwargs=None,
                pressure_scaling="fixed", co2_scaling="mixing_ratio", x_fe=None):
    """Compute a single grid point. Runs inside a worker process for isolation
    (ExoPlaSim uses process-wide os.chdir, so concurrency must be process-based)."""
    veg_amt = calculate_veg(
        mass_ratio, mstar, au, resolution, workdir_suffix,
        atmos_type=atmos_type, physics_mode=physics_mode, atmos_params=atmos_params,
        configure_kwargs=configure_kwargs,
        pressure_scaling=pressure_scaling, co2_scaling=co2_scaling, x_fe=x_fe,
    )
    flux = stellar_mass_to_temp_flux(mstar, au)
    # [avg, tot, startemp, flux, area_avg, planet_total]: the area metrics go
    # last so readers of the original four entries are unaffected.
    veg_amt = veg_amt[:2] + [flux[0], flux[1]] + veg_amt[2:]
    # A crashed run yields None for the vegetation entries (kept as JSON null),
    # which is distinct from a genuine 0.0 vegetation result.
    return [float(v) if v is not None else None for v in veg_amt]


def model_fun(mass_ratio, resolution="T21", points=None, file_tag="", output_file=None,
              atmos_type=None, physics_mode=None, atmos_params=None,
              configure_kwargs=None, pressure_scaling="fixed", co2_scaling="mixing_ratio",
              workdir_tag="", x_fe=None):
    """Evaluate one planet mass over a set of (stellar mass, semi-major axis) points.

    points        : explicit list of (mstar, au) tuples to evaluate. If None
                    (default), sweep every star in MSTARS across its habitable-zone
                    percentiles (the original behavior).
    file_tag      : inserted into the default output filename (e.g. "_massonly_n2")
                    so alternate configurations are easy to tell apart.
    output_file   : full override of the output filename (takes precedence over
                    file_tag), used e.g. for the Earth reference baseline.
    atmos_type    : composition preset (see ATMOSPHERES.md).
    physics_mode  : earth / mars / other.
    atmos_params  : optional partial-pressure overrides on the preset.
    configure_kwargs : extra exo.Model.configure() kwargs (ozone, rotationperiod, …).
    pressure_scaling, co2_scaling : see atmos_presets.PRESSURE_SCALINGS / CO2_SCALINGS.
    x_fe          : bulk iron weight fraction (None = Earth-like X_FE_EARTH).
    workdir_tag   : prefix on the ExoPlaSim workdir, so a run that shares a
                    sweep point's settings (the Earth reference) keeps its own output.

    Each saved entry is [avg, tot, startemp, flux, area_avg, planet_total];
    see gpp_terms.land_gpp_summary.
    """
    atmos_type = resolve_atmos_type(atmos_type or ATMOS_TYPE)
    physics_mode = resolve_physics_mode(physics_mode or PHYSICS_MODE)

    if output_file is None:
        output_file = sweep_json_name(mass_ratio, file_tag=file_tag, resolution=resolution)

    if os.path.exists(output_file):
        with open(output_file, "r") as f:
            output_dict = json.load(f)
    else:
        output_dict = {}

    # Which (stellar mass, semi-major axis) points to evaluate for this mass.
    if points is None:
        points = [(mstar, au) for mstar in MSTARS for au in calc_hz_percentiles(mstar)]

    # Collect the grid points that still need to be computed.
    tasks = []
    for mstar, au in points:
        ms = str(mstar)
        au_key = str(au)
        existing = output_dict.get(ms, {}).get(au_key)
        # Skip points already computed successfully; re-attempt ones that
        # previously crashed (vegetation stored as null).
        if existing is not None and existing[0] is not None:
            continue
        workdir_suffix = grid_workdir_suffix(
            mass_ratio, ms, au_key, atmos_type, physics_mode, resolution,
            pressure_scaling, co2_scaling, tag=workdir_tag, x_fe=x_fe,
        )
        tasks.append((ms, au_key, mstar, au, workdir_suffix))

    if not tasks:
        return

    def _save(ms, au_key, result):
        output_dict.setdefault(ms, {})[au_key] = result
        with open(output_file, "w") as f:
            json.dump(output_dict, f, indent=4)

    # Run the first task on its own first: this compiles the ExoPlaSim binary
    # (a shared, one-time step) before any concurrent workers start, avoiding a
    # compilation race. It is also the whole job when WORKERS == 1.
    ms, au_key, mstar, au, workdir_suffix = tasks[0]
    try:
        _save(ms, au_key, _grid_point(
            mass_ratio, mstar, au, resolution, workdir_suffix,
            atmos_type, physics_mode, atmos_params, configure_kwargs,
            pressure_scaling, co2_scaling, x_fe,
        ))
    except Exception as e:
        print(f"Error! ({ms}, {au_key}): {e}")

    remaining = tasks[1:]
    if not remaining:
        return

    if WORKERS <= 1:
        for ms, au_key, mstar, au, workdir_suffix in remaining:
            try:
                _save(ms, au_key, _grid_point(
                    mass_ratio, mstar, au, resolution, workdir_suffix,
                    atmos_type, physics_mode, atmos_params, configure_kwargs,
                    pressure_scaling, co2_scaling, x_fe,
                ))
            except Exception as e:
                print(f"Error! ({ms}, {au_key}): {e}")
        return

    # Independent grid points run concurrently in isolated worker processes.
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        future_map = {
            pool.submit(
                _grid_point, mass_ratio, mstar, au, resolution, workdir_suffix,
                atmos_type, physics_mode, atmos_params, configure_kwargs,
                pressure_scaling, co2_scaling, x_fe,
            ): (ms, au_key)
            for ms, au_key, mstar, au, workdir_suffix in remaining
        }
        for fut in as_completed(future_map):
            ms, au_key = future_map[fut]
            try:
                _save(ms, au_key, fut.result())
            except Exception as e:
                print(f"Error! ({ms}, {au_key}): {e}")
