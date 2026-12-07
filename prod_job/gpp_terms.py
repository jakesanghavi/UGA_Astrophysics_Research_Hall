"""SIMBA GPP-term reconstruction and attribution.

Matches patched `plasim_patches/simba.f90` vegstep:

    zco2p = air ppmv * P / 1.011                 # plant CO2 (CO2VEG); radiation uses air CO2
    zco2b = Rubisco-equivalent of (zco2p, plant O2)  # CO2BETA
    zbeta = A(min(zco2b, 900)) / A(360)          # C3 curve, Allen & Prasad (2004)
    zft   = clip((T_sfc_C) / 5, 0, 1)            # thaw 0–5 C
            * clip((45 - T_sfc_C) / 10, 0, 1)    # if T > 35 C; 0 at 45 C
    zveg  = 1 - exp(-0.5 * LAI)
    zgppl = 3.4e-10 * zbeta * zft * zveg * SW_down
    zgppw = co2conv * P_earth * zveg * ET * (0.3 * zco2p) / VPD
    zgpp  = min(zgppl, zgppw)

Annual-mean of a product is not the product of annual means.

Water-limited attribution does not rebuild zgppw from time-averaged ET/VPD.
It splits Δln(vegppw) into prescribed P and plant CO2 plus a climate residual.
"""

import math

import numpy as np

from atmos_presets import (
    PRESETS,
    column_setup,
    co2_ppmv_from_params,
    o2_ppmv_from_params,
    thermo_from_params,
    timestep_pressure_factor,
    total_pressure_bar,
)

# Plot-time stubs for columns that crash before vegppw exists.
SURFACE_STUB_ATMOS = ("venus_surface", "mars_surface")
# Earth (n2) plus the two surface-P extremes, for the knobs comparison.
COMPARISON_PRESET_ATMOS = ("n2",) + SURFACE_STUB_ATMOS
COLUMN_RECORD_KEYS = (
    "modeltop", "vtype", "drycore", "pressurebroaden", "physicsfilter",
)

# SIMBA / landmod constants (mks). Keep in sync with plasim_patches/simba.f90.
RLUE = 3.4e-10          # kg C / J  (epsilon_luemax)
CO2_REF = 360.0         # ppmv
# C3 net photosynthesis vs CO2 (non-rectangular hyperbola fit to Allen &
# Prasad 2004 Fig. 1); β is its ratio to the 360 ppm value.
CO2_COMP = 46.5         # ppmv, C3 compensation point
CO2_SAT = 900.0         # ppmv, β held constant above (end of the measured curve)
C3_ALPHA = 0.1796
C3_AMAX = 71.94
C3_THETA = 0.6463
# Rubisco kinetics at 25 C (Bernacchi et al. 2001), as Earth-equivalent ppmv.
# The C3 curve was measured in Earth air, so β takes the Earth-air CO2 that
# gives the same Rubisco-limited rate: O2 competes with CO2 (photorespiration),
# and with O2 scaled with pressure much of the extra CO2 is cancelled.
RUBISCO_KC = 404.9          # ppmv CO2
RUBISCO_KO = 278.4e3        # ppmv O2
RUBISCO_GAMMA_STAR = 42.75  # ppmv CO2, at O2_EARTH
O2_EARTH = 209460.0         # ppmv, EARTHLIKE_GASES pO2
T_CRIT_C = 5.0          # deg C, thaw ramp
T_HOT_C = 35.0          # deg C, start of high-T decline
T_KILL_C = 45.0         # deg C, GPP = 0
P_EARTH_BAR = 1.011     # PlaSim's Earth surface pressure (psurf_earth in simba.f90)
TMELT = 273.15          # K
K_VEG = 0.5             # Beer's-law extinction

LIGHT_FACTORS = ("beta", "fT", "fPAR", "SWdn")
# Prescribed 6.11 lever (from the run config) plus leftover in vegppw. Plant
# CO2 already carries surface pressure, so P is not a separate factor.
WATER_PRESET_FACTORS = ("co2veg_ppmv",)
WATER_CLIMATE_TERM = "gppw_climate"
WATER_BUDGET_TERMS = WATER_PRESET_FACTORS + (WATER_CLIMATE_TERM,)
RATE_FIELDS = ("gppl", "gppw", "gpp")


def plant_co2_ppmv(co2_ppmv, p_surf_bar=P_EARTH_BAR):
    """CO2 seen by SIMBA photosynthesis, as an Earth-equivalent mixing ratio.

    Leaves respond to CO2 partial pressure, but SIMBA's constants (360 ppm
    reference, C3 curve) are in ppm at ~1 bar. ppmv * P / P_earth is the
    mixing ratio Earth would need for the same partial pressure.
    """
    return max(float(co2_ppmv), 0.0) * float(p_surf_bar) / P_EARTH_BAR


def plant_o2_ppmv(o2_ppmv, p_surf_bar=P_EARTH_BAR):
    """O2 seen by photosynthesis, as an Earth-equivalent mixing ratio."""
    return plant_co2_ppmv(o2_ppmv, p_surf_bar)


def _rubisco_rate(co2, o2):
    """Rubisco-limited rate up to a constant: (C - Γ*) / (C + Kc (1 + O/Ko))."""
    gamma = RUBISCO_GAMMA_STAR * o2 / O2_EARTH
    return (co2 - gamma) / (co2 + RUBISCO_KC * (1.0 + o2 / RUBISCO_KO))


def beta_co2_ppmv(plant_co2, plant_o2=O2_EARTH):
    """Earth-air CO2 with the same Rubisco-limited rate as (plant_co2, plant_o2).

    Identity at Earth O2. Feeds β (CO2BETA in simba.f90); the water-limited
    term keeps plant_co2.
    """
    co2 = max(float(plant_co2), 0.0)
    o2 = max(float(plant_o2), 0.0)
    rate = _rubisco_rate(co2, o2)
    if rate <= 0.0:
        return 0.0
    k_earth = RUBISCO_KC * (1.0 + O2_EARTH / RUBISCO_KO)
    return (rate * k_earth + RUBISCO_GAMMA_STAR) / (1.0 - rate)


def c3_rate(co2_ppmv):
    """C3 net leaf photosynthesis in Allen & Prasad's units (c3_rate in simba.f90)."""
    x = max(0.0, float(co2_ppmv) - CO2_COMP)
    b = C3_ALPHA * x + C3_AMAX
    disc = max(0.0, b * b - 4.0 * C3_THETA * C3_ALPHA * x * C3_AMAX)
    return (b - math.sqrt(disc)) / (2.0 * C3_THETA)


def beta_co2(plant_ppmv, plant_o2=O2_EARTH):
    """β from Earth-equivalent plant CO2 and O2: 0 below CO2_COMP, 1 at 360 ppm
    in Earth air, flat above CO2_SAT."""
    co2b = beta_co2_ppmv(plant_ppmv, plant_o2)
    return float(c3_rate(min(co2b, CO2_SAT)) / c3_rate(CO2_REF))


def f_temperature(ts_k, t_hot=T_HOT_C, t_kill=T_KILL_C):
    """Thaw 0–5 C, then linear decline from t_hot to 0 at t_kill. `ts_k` in K."""
    ts_c = np.asarray(ts_k, dtype=float) - TMELT
    zft = np.clip(ts_c / T_CRIT_C, 0.0, 1.0)
    denom = float(t_kill) - float(t_hot)
    if denom > 0.0:
        hot_fac = np.clip((float(t_kill) - ts_c) / denom, 0.0, 1.0)
        zft = np.where(ts_c > t_hot, zft * hot_fac, zft)
    return zft


def f_par(lai):
    """Vegetation cover / fPAR from output LAI: 1 - exp(-k LAI)."""
    lai = np.asarray(lai, dtype=float)
    lai = np.clip(lai, 0.0, None)
    return 1.0 - np.exp(-K_VEG * lai)


def sw_down(rss, ssru=None):
    """Downward surface shortwave.

    SIMBA multiplies by `dfd` (downward SW). Pyburn gives net SW (`rss`) and
    upward SW (`ssru`). If upward is available and same-signed-positive,
    down = net + up. Otherwise fall back to net (a lower bound).
    """
    rss = np.asarray(rss, dtype=float)
    if ssru is None:
        return rss
    ssru = np.asarray(ssru, dtype=float)
    if ssru.shape != rss.shape:
        return rss
    return rss + ssru


def gpp_light(beta, fT, fPAR, SWdn, rlue=RLUE):
    """Reconstructed light-limited GPP (same broadcasting as the inputs)."""
    return rlue * beta * np.asarray(fT) * np.asarray(fPAR) * np.asarray(SWdn)


def land_mask_from_lsm(lsm):
    """True on land. Matches `calculate_veg`: sum any time axis, then > 0."""
    lsm = np.asarray(lsm)
    if lsm.ndim >= 3:
        return np.sum(lsm, axis=0) > 0
    return np.asarray(lsm) > 0


EARTH_RADIUS_M = 6.371e6
SECONDS_PER_YEAR = 3.15576e7
GPP_METRIC_INDEX = {"cells": 1, "per_area": 4, "planet_total": 5}


def area_mean(field, lat, mask=None):
    """cos(latitude)-weighted mean of a (lat, lon) or (time, lat, lon) field."""
    field = np.asarray(field, dtype=float)
    if field.ndim == 3:
        field = field.mean(axis=0)
    weights = np.broadcast_to(
        np.cos(np.radians(np.asarray(lat, dtype=float)))[:, None], field.shape,
    )
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        field, weights = field[mask], weights[mask]
    return float(np.sum(field * weights) / np.sum(weights))


def land_gpp_summary(gpp, lsm, lat, radius_earth):
    """[cell mean, cell sum, area mean, planet total] of land GPP.

    The first two are the original sweep entries: every grid cell counts the
    same, so the sum is the mean times the land-cell count and ignores planet
    size. The area mean (kg C m-2 s-1) weights cells by cos(latitude). The
    planet total (Pg C yr-1) is the area mean times land area, 4 pi R^2 times
    the area-weighted land fraction. `radius_earth` is in Earth radii.
    """
    gpp = np.asarray(gpp, dtype=float)
    if gpp.ndim == 3:
        gpp = gpp.mean(axis=0)
    land = land_mask_from_lsm(lsm)
    weights = np.broadcast_to(
        np.cos(np.radians(np.asarray(lat, dtype=float)))[:, None], gpp.shape,
    )
    cells = gpp[land]
    area_mean = float(np.sum(cells * weights[land]) / np.sum(weights[land]))
    land_frac = float(np.sum(weights[land]) / np.sum(weights))
    radius_m = radius_earth * EARTH_RADIUS_M
    total = area_mean * land_frac * 4.0 * np.pi * radius_m ** 2 * SECONDS_PER_YEAR / 1e12
    return [float(np.mean(cells)), float(np.sum(cells)), area_mean, total]


def _as_array(field):
    field = np.asarray(field, dtype=float)
    while field.ndim > 3:
        field = np.squeeze(field)
    return field


def _align_fields(fields):
    """Broadcast-safe: keep a shared 3D shape, otherwise time-mean every 3D field."""
    arrays = {name: _as_array(value) for name, value in fields.items() if value is not None}
    shapes = {arr.shape for arr in arrays.values()}
    if len(shapes) <= 1:
        return arrays
    aligned = {}
    for name, arr in arrays.items():
        if arr.ndim == 3:
            aligned[name] = np.nanmean(arr, axis=0)
        else:
            aligned[name] = arr
    return aligned


def _spatial_mask_mean(field, land_mask):
    """Mean of `field` on land. Accepts (y, x) or (t, y, x)."""
    field = np.asarray(field, dtype=float)
    mask = np.asarray(land_mask, dtype=bool)
    if field.ndim == 3:
        if mask.shape != field.shape[1:]:
            raise ValueError(
                f"land mask {mask.shape} does not match field {field.shape}"
            )
        values = field[:, mask]
    elif field.ndim == 2:
        if mask.shape != field.shape:
            raise ValueError(
                f"land mask {mask.shape} does not match field {field.shape}"
            )
        values = field[mask]
    else:
        raise ValueError(f"expected 2D or 3D field, got {field.shape}")
    if values.size == 0:
        return None
    return float(np.nanmean(values))


def _finite(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def dln(value, reference):
    """ln(value / reference); None if either side is missing or non-positive."""
    value = _finite(value)
    reference = _finite(reference)
    if value is None or reference is None or value <= 0.0 or reference <= 0.0:
        return None
    return float(math.log(value / reference))


def dominant_term(dln_terms):
    """Name of the largest-|dln| entry; None if nothing is comparable."""
    ranked = [
        (abs(delta), name)
        for name, delta in dln_terms.items()
        if delta is not None
    ]
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][1]


def fill_preset_fields(record, params):
    """Mix and column knobs that do not need a finished GCM year.

    Used for live summaries, crash records, and plot-time surface stubs.
    Prefer values already on `params` (what configure() actually got).
    """
    if not params:
        return record
    p_tot = total_pressure_bar(params)
    co2_ppmv = co2_ppmv_from_params(params)
    co2veg = plant_co2_ppmv(co2_ppmv, p_tot)
    o2veg = plant_o2_ppmv(o2_ppmv_from_params(params), p_tot)
    record["p_total_bar"] = _finite(p_tot)
    record["pCO2_bar"] = _finite(params.get("pCO2"))
    record["pH2_bar"] = _finite(params.get("pH2"))
    record["pHe_bar"] = _finite(params.get("pHe"))
    record["co2_ppmv"] = _finite(co2_ppmv)
    record["co2veg_ppmv"] = _finite(co2veg)
    record["o2veg_ppmv"] = _finite(o2veg)
    record["co2beta_ppmv"] = _finite(beta_co2_ppmv(co2veg, o2veg))
    record["beta"] = _finite(beta_co2(co2veg, o2veg))
    try:
        thermo = thermo_from_params(params)
        record["mmw"] = _finite(thermo["mmw"])
        record["gascon"] = _finite(thermo["gascon"])
        record["akap_mix"] = _finite(thermo["akap"])
    except ValueError:
        pass
    p_h2o = float(params.get("pH2O", 0.0) or 0.0)
    col = {}
    if p_tot > 0.0:
        col = column_setup(p_tot, p_h2o_bar=p_h2o)
        record["timestep_p_factor"] = _finite(timestep_pressure_factor(p_tot))
    for key in COLUMN_RECORD_KEYS:
        if key in params:
            value = params[key]
        elif key in col:
            value = col[key]
        else:
            continue
        record[key] = _finite(value) if not isinstance(value, (bool, str)) else value
    if "timestep" in params:
        record["timestep_min"] = _finite(params.get("timestep"))
    return record


def gases_for_preset(atmos_type):
    """Static mix for a preset. None for evolved (H/He is run-dependent)."""
    if atmos_type not in PRESETS or atmos_type == "evolved":
        return None
    return dict(PRESETS[atmos_type]["gases"])


def backfill_preset_fields(record):
    """Fill mix/column knobs from the named preset when those fields are empty.

    Does not overwrite values already on the record (live GPP / β stay).
    Skips evolved: H/He is run-dependent.
    """
    gases = gases_for_preset(record.get("atmos"))
    if gases is None:
        return record
    filled = {}
    fill_preset_fields(filled, gases)
    for key, value in filled.items():
        if record.get(key) is None and value is not None:
            record[key] = value
    return record


def preset_only_record(
    *,
    mass_ratio,
    mstar,
    au,
    atmos_type,
    physics_mode="earth",
):
    """Crash-shaped record with only prescribed knobs (no ExoPlaSim year)."""
    record = base_record(
        mass_ratio=mass_ratio,
        mstar=mstar,
        au=au,
        atmos_type=atmos_type,
        physics_mode=physics_mode,
        crashed=True,
    )
    record["preset_only"] = True
    gases = gases_for_preset(atmos_type)
    if gases is not None:
        fill_preset_fields(record, gases)
    return record


def attach_surface_preset_records(records, atmos=COMPARISON_PRESET_ATMOS):
    """Add Earth (n2) and venus_surface / mars_surface stubs on the same grid.

    GPP charts skip crashed points. Knob and water-budget charts use P / plant
    CO2 / β / column fields, which do not need a year. n2 is skipped when a
    live Earth point already exists at that (mass, M*, AU).
    """
    from atmos_presets import default_physics_mode

    if not records:
        return list(records)
    existing = {
        (rec.get("atmos"), rec.get("mass_ratio"), rec.get("mstar"), rec.get("au"))
        for rec in records
    }
    coords = sorted({
        (rec.get("mass_ratio"), rec.get("mstar"), rec.get("au"))
        for rec in records
        if rec.get("mass_ratio") is not None
        and rec.get("mstar") is not None
        and rec.get("au") is not None
    })
    extra = []
    for atmos_type in atmos:
        physics = default_physics_mode(atmos_type)
        for mass, mstar, au in coords:
            if (atmos_type, mass, mstar, au) in existing:
                continue
            extra.append(preset_only_record(
                mass_ratio=mass, mstar=mstar, au=au,
                atmos_type=atmos_type, physics_mode=physics,
            ))
    return list(records) + extra


def base_record(
    *,
    mass_ratio,
    mstar,
    au,
    atmos_type,
    physics_mode="earth",
    crashed=False,
    gravity=None,
    radius=None,
    toa_flux=None,
    startemp=None,
    avg_gpp=None,
    tot_gpp=None,
    params=None,
):
    """JSON-safe skeleton for one diagnostic grid point (including crashes)."""
    record = {
        "atmos": atmos_type,
        "physics": physics_mode,
        "mass_ratio": _finite(mass_ratio),
        "mstar": _finite(mstar),
        "au": _finite(au),
        "crashed": bool(crashed),
        "preset_only": False,
        "gravity": _finite(gravity),
        "radius_rearth": _finite(radius),
        "toa_flux": _finite(toa_flux),
        "startemp": _finite(startemp),
        "avg_gpp": _finite(avg_gpp),
        "tot_gpp": _finite(tot_gpp),
        "p_total_bar": None,
        "pCO2_bar": None,
        "pH2_bar": None,
        "pHe_bar": None,
        "co2_ppmv": None,
        "co2veg_ppmv": None,
        "o2veg_ppmv": None,
        "co2beta_ppmv": None,
        "mmw": None,
        "gascon": None,
        "akap_mix": None,
        "epsilon": RLUE,
        "beta": None,
        "modeltop": None,
        "vtype": None,
        "drycore": None,
        "pressurebroaden": None,
        "physicsfilter": None,
        "timestep_p_factor": None,
        "timestep_min": None,
        "gpp": None,
        "gppl": None,
        "gppw": None,
        "frac_light_limited": None,
        "fT": None,
        "fPAR": None,
        "lai": None,
        "SWdn": None,
        "ts_C": None,
        "mrso": None,
        "evap": None,
        "gppl_reconstructed": None,
        "gppl_recon_relerr": None,
    }
    if params:
        fill_preset_fields(record, params)
    return record


def summarize_from_fields(
    *,
    gpp,
    gppl,
    gppw,
    lai,
    ts,
    rss,
    land_mask,
    params,
    mass_ratio,
    mstar,
    au,
    atmos_type,
    physics_mode="earth",
    ssru=None,
    mrso=None,
    evap=None,
    gravity=None,
    radius=None,
    toa_flux=None,
    startemp=None,
    avg_gpp=None,
    tot_gpp=None,
    crashed=False,
):
    """Collapse one run's inspect fields into JSON-safe land-mean diagnostics."""
    record = base_record(
        mass_ratio=mass_ratio,
        mstar=mstar,
        au=au,
        atmos_type=atmos_type,
        physics_mode=physics_mode,
        crashed=crashed,
        gravity=gravity,
        radius=radius,
        toa_flux=toa_flux,
        startemp=startemp,
        avg_gpp=avg_gpp,
        tot_gpp=tot_gpp,
        params=params,
    )
    if crashed:
        return record

    beta = record["beta"] if record["beta"] is not None else 0.0

    aligned = _align_fields({
        "gpp": gpp, "gppl": gppl, "gppw": gppw, "lai": lai, "ts": ts,
        "rss": rss, "ssru": ssru, "mrso": mrso, "evap": evap,
    })
    gpp = aligned["gpp"]
    gppl = aligned["gppl"]
    gppw = aligned["gppw"]
    lai = aligned["lai"]
    ts = aligned["ts"]
    rss = aligned["rss"]
    ssru = aligned.get("ssru")
    mrso = aligned.get("mrso")
    evap = aligned.get("evap")

    fT = f_temperature(ts)
    fPAR = f_par(lai)
    SWdn = sw_down(rss, ssru)
    rec_gppl = gpp_light(beta, fT, fPAR, SWdn)

    gppl_a = np.asarray(gppl, dtype=float)
    gppw_a = np.asarray(gppw, dtype=float)
    light_wins = gppl_a < gppw_a

    record["gpp"] = _spatial_mask_mean(gpp, land_mask)
    record["gppl"] = _spatial_mask_mean(gppl_a, land_mask)
    record["gppw"] = _spatial_mask_mean(gppw_a, land_mask)
    record["frac_light_limited"] = _spatial_mask_mean(
        light_wins.astype(float), land_mask
    )
    record["fT"] = _spatial_mask_mean(fT, land_mask)
    record["fPAR"] = _spatial_mask_mean(fPAR, land_mask)
    record["lai"] = _spatial_mask_mean(lai, land_mask)
    record["SWdn"] = _spatial_mask_mean(SWdn, land_mask)
    record["ts_C"] = _spatial_mask_mean(np.asarray(ts, dtype=float) - TMELT, land_mask)
    if mrso is not None:
        record["mrso"] = _spatial_mask_mean(mrso, land_mask)
    if evap is not None:
        record["evap"] = _spatial_mask_mean(evap, land_mask)

    rec_mean = _spatial_mask_mean(rec_gppl, land_mask)
    record["gppl_reconstructed"] = rec_mean
    if rec_mean is not None and record["gppl"] not in (None, 0.0):
        record["gppl_recon_relerr"] = abs(rec_mean - record["gppl"]) / abs(record["gppl"])

    if avg_gpp is None:
        record["avg_gpp"] = record["gpp"]
    return record


def water_budget_vs_reference(record, reference):
    """Split Δln(GPP_water) into plant CO2 and leftover climate.

    Plant CO2 (Earth-equivalent ppmv, so it already carries P) is exact from
    the config, including crashed / preset-only records. The residual
    Δln(vegppw) − Δln(co2veg) needs a finished vegppw (ET, VPD, cover,
    averaging) and stays None without one.
    """
    empty = {name: None for name in WATER_BUDGET_TERMS + ("gppw",)}
    if reference is None or reference.get("crashed"):
        return {"dln": empty, "dominant_water_term": None}
    dln_co2 = dln(record.get("co2veg_ppmv"), reference.get("co2veg_ppmv"))
    dln_gppw = dln(record.get("gppw"), reference.get("gppw"))
    residual = None
    if dln_gppw is not None and dln_co2 is not None:
        residual = dln_gppw - dln_co2
    terms = {
        "co2veg_ppmv": dln_co2,
        WATER_CLIMATE_TERM: residual,
        "gppw": dln_gppw,
    }
    return {
        "dln": terms,
        "dominant_water_term": dominant_term({
            "co2veg_ppmv": dln_co2,
            WATER_CLIMATE_TERM: residual,
        }),
    }


def attribution_vs_reference(record, reference):
    """Fractional (log) contributions of light factors and the water budget."""
    water = water_budget_vs_reference(record, reference)
    if record.get("crashed") or reference is None or reference.get("crashed"):
        dln_all = {name: None for name in LIGHT_FACTORS + RATE_FIELDS}
        dln_all.update(water["dln"])
        return {
            "dln": dln_all,
            "dominant_light_term": None,
            "dominant_water_term": water["dominant_water_term"],
        }
    dln_factors = {
        name: dln(record.get(name), reference.get(name)) for name in LIGHT_FACTORS
    }
    dln_all = dict(dln_factors)
    for name in RATE_FIELDS:
        dln_all[name] = dln(record.get(name), reference.get(name))
    dln_all.update(water["dln"])
    return {
        "dln": dln_all,
        "dominant_light_term": dominant_term(dln_factors),
        "dominant_water_term": water["dominant_water_term"],
    }
