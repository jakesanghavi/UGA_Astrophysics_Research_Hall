"""Atmosphere composition and PlaSim gas-constant knobs.

Composition (`atmos_type`) and thermodynamics (`physics_mode`) are separate.
See ATMOSPHERES.md.
"""

import math
import os
import re

GAS_KEYS = (
    "pH2", "pHe", "pN2", "pO2", "pCO2", "pAr", "pNe", "pKr", "pH2O", "pCH4",
)

# Same universal gas constant ExoPlaSim uses: gascon [J K^-1 kg^-1] = R_UNIV / mmw.
R_UNIV = 8314.46261815324
R_MOLAR = 8.31446261815324  # J mol^-1 K^-1

# Molecular weights [g mol^-1], matching exoplasim.constants.smws (plus CH4).
SMWS = {
    "H2": 2.01588,
    "He": 4.002602,
    "N2": 28.0134,
    "O2": 31.9988,
    "CO2": 44.01,
    "Ar": 39.948,
    "Ne": 20.1797,
    "Kr": 83.798,
    "H2O": 18.01528,
    "CH4": 16.04246,
}

# Molar heat capacity at constant pressure [J mol^-1 K^-1].
# Diatomic = 7/2 R, monatomic = 5/2 R. CO2 is set so pure CO2 reproduces
# PlaSim's Mars kappa (akap = 0.2273 in p_mars.f90).
CP_MOLAR = {
    "H2": 3.5 * R_MOLAR,
    "He": 2.5 * R_MOLAR,
    "N2": 3.5 * R_MOLAR,
    "O2": 3.5 * R_MOLAR,
    "CO2": R_MOLAR / 0.2273,
    "Ar": 2.5 * R_MOLAR,
    "Ne": 2.5 * R_MOLAR,
    "Kr": 2.5 * R_MOLAR,
    "H2O": 33.6,
    "CH4": 35.7,
}

# Earth-like mix (former model_helpers.py / model_helpers_n2.py).
EARTHLIKE_GASES = {
    "pH2": 0.0,
    "pHe": 5.24e-6,
    "pN2": 0.78084,
    "pO2": 0.20946,
    "pCO2": 400.0e-6,
    "pAr": 9.34e-3,
    "pNe": 18.18e-6,
    "pKr": 1.14e-6,
    "pH2O": 0.01,
    "pCH4": 0.0,
}

# Venus-like mix (former model_helpers_co2.py): Venus mole fractions at ~1 bar.
VENUSLIKE_GASES = {
    "pH2": 0.0,
    "pHe": 0.0,
    "pN2": 0.0341,
    "pO2": 69.3e-6,
    "pCO2": 0.964,
    "pAr": 18.6e-6,
    "pNe": 4.31e-6,
    "pKr": 0.0,
    "pH2O": 0.0,
    "pCH4": 0.0,
}

# Mars dry-air mix (Curiosity / Mahaffy et al. 2013) at ~1 bar, same
# normalization as VENUSLIKE_GASES. Surface-pressure versions are separate presets.
MARSLIKE_GASES = {
    "pH2": 0.0,
    "pHe": 0.0,
    "pN2": 0.0259,
    "pO2": 0.00161,
    "pCO2": 0.951,
    "pAr": 0.0194,
    "pNe": 0.0,
    "pKr": 0.0,
    "pH2O": 0.0,
    "pCH4": 0.0,
}

# Observed surface pressures. Used only by the *_surface presets, not by
# co2 / mars / venus (those stay ~1 bar mole-fraction mixes).
VENUS_SURFACE_BAR = 92.0
MARS_SURFACE_BAR = 6.36e-3


def gases_at_pressure(gases, p_total_bar):
    """Scale a mix so partial pressures sum to p_total_bar. Mole fractions unchanged."""
    current = sum(float(gases.get(k, 0.0) or 0.0) for k in GAS_KEYS)
    if current <= 0.0:
        raise ValueError("empty mix")
    factor = float(p_total_bar) / current
    return {k: float(gases.get(k, 0.0) or 0.0) * factor for k in GAS_KEYS}


VENUS_SURFACE_GASES = gases_at_pressure(VENUSLIKE_GASES, VENUS_SURFACE_BAR)
MARS_SURFACE_GASES = gases_at_pressure(MARSLIKE_GASES, MARS_SURFACE_BAR)

PRESETS = {
    "evolved": {
        "gases": EARTHLIKE_GASES,
        "apply_hhe": True,
        "label": "H/He evolution",
    },
    "n2": {
        "gases": EARTHLIKE_GASES,
        "apply_hhe": False,
        "label": "Earthlike N2/O2",
    },
    "co2": {
        "gases": VENUSLIKE_GASES,
        "apply_hhe": False,
        "label": "Venuslike CO2 (~1 bar)",
    },
    "mars": {
        "gases": MARSLIKE_GASES,
        "apply_hhe": False,
        "label": "Marslike CO2 (~1 bar)",
    },
    "venus_surface": {
        "gases": VENUS_SURFACE_GASES,
        "apply_hhe": False,
        "label": "Venus 92 bar",
    },
    "mars_surface": {
        "gases": MARS_SURFACE_GASES,
        "apply_hhe": False,
        "label": "Mars 6.36 mbar",
    },
}

# GPP-diagnostic default grid: Earth air only. Other mixes via --atmos.
ATMOS_TYPES = ("n2",)
PRESET_ALIASES = {"earth": "n2", "venus": "co2"}
PHYSICS_MODES = ("earth", "mars", "other")

# How surface pressure and CO2 change with planet mass (RUN_CONFIGS keys
# pressure_scaling / co2_scaling). See ATMOSPHERES.md "Surface pressure".
#   fixed: every mass keeps the preset's partial pressures.
#   mass:  atmospheric mass is a fixed fraction of planet mass (Kopparapu et
#          al. 2014), so P scales as M^2 / R^4, normalized to 1 M_earth.
PRESSURE_SCALINGS = ("fixed", "mass")
#   mixing_ratio:     CO2 scales with the other gases (constant ppmv).
#   partial_pressure: CO2 and O2 keep the preset's partial pressures (CO2 set
#                     by the carbonate-silicate cycle, O2 by life). A separate
#                     O2 switch may follow if O2 and CO2 need to vary apart.
#   surface_area:     CO2 mass scales with R^2, so pCO2 scales with g.
CO2_SCALINGS = ("mixing_ratio", "partial_pressure", "surface_area")
_PRESSURE_TOKENS = {"fixed": "pfix", "mass": "pmass"}
_CO2_TOKENS = {"mixing_ratio": "co2mix", "partial_pressure": "co2pp", "surface_area": "co2area"}
DEFAULT_SCENARIO = ("fixed", "mixing_ratio")


def resolve_atmos_type(atmos_type):
    """Map aliases (earth, venus) onto canonical PRESETS keys."""
    key = PRESET_ALIASES.get(atmos_type, atmos_type)
    if key not in PRESETS:
        known = list(PRESETS) + list(PRESET_ALIASES)
        raise ValueError(f"Unknown atmos_type {atmos_type!r}; expected one of {known}")
    return key


def resolve_pressure_scaling(name):
    if name not in PRESSURE_SCALINGS:
        raise ValueError(f"Unknown pressure_scaling {name!r}; expected one of {PRESSURE_SCALINGS}")
    return name


def resolve_co2_scaling(name):
    if name not in CO2_SCALINGS:
        raise ValueError(f"Unknown co2_scaling {name!r}; expected one of {CO2_SCALINGS}")
    return name


def scale_partial_pressures(params, pressure_factor, gravity_factor, co2_scaling="mixing_ratio"):
    """Scale every partial pressure by pressure_factor, then set pCO2 per co2_scaling.

    partial_pressure also keeps the preset pO2.
    gravity_factor is g / g(1 M_earth); surface_area scaling uses it because
    p = M_CO2 g / (4 pi R^2) and M_CO2 is proportional to R^2.
    """
    co2_scaling = resolve_co2_scaling(co2_scaling)
    p_co2 = float(params.get("pCO2", 0.0) or 0.0)
    p_o2 = float(params.get("pO2", 0.0) or 0.0)
    for key in GAS_KEYS:
        if key in params:
            params[key] = float(params[key] or 0.0) * pressure_factor
    if co2_scaling == "partial_pressure":
        params["pCO2"] = p_co2
        if "pO2" in params:
            params["pO2"] = p_o2
    elif co2_scaling == "surface_area":
        params["pCO2"] = p_co2 * gravity_factor
    return params


def resolve_physics_mode(physics_mode):
    if physics_mode not in PHYSICS_MODES:
        raise ValueError(
            f"Unknown physics_mode {physics_mode!r}; expected one of {PHYSICS_MODES}"
        )
    return physics_mode


# n2 / evolved keep Earth ozone and earth physics unless a config overrides.
EARTHLIKE_ATMOS = ("n2", "evolved")

# Extra ExoPlaSim configure() keys a RUN_CONFIGS entry may set.
# Not orography: ExoPlaSim 3.4.2 writes OROSCALE into landmod_namelist, which
# PlaSim does not declare, so the run dies reading the namelist.
CONFIGURE_OPTIONAL_KEYS = (
    "rotationperiod",
    "synchronous",
    "obliquity",
    "eccentricity",
    "fixedorbit",
    "year",
    "desertplanet",
    "aquaplanet",
    "vegetation",
    "wetsoil",
    "drycore",
    "ozone",
    "modeltop",
    "vtype",
    "pressurebroaden",
    "physicsfilter",
)


def default_physics_mode(atmos_type):
    """earth for N2/O2 mixes; other for CO2-dominated air (not p_mars.f90)."""
    atmos = resolve_atmos_type(atmos_type)
    if atmos in EARTHLIKE_ATMOS:
        return "earth"
    return "other"


def default_ozone(atmos_type):
    """Earth ozone only for O2-bearing mixes."""
    return resolve_atmos_type(atmos_type) in EARTHLIKE_ATMOS


def resolve_run_config(raw, default_run_mode="normal"):
    """Fill physics, ozone, and Earth-day extras for one sweep.

    `raw` is an atmos name or a dict with at least `atmos_type`. Optional keys:
    `run_mode`, `physics_mode`, `atmos_params`, `ozone`, `pressure_scaling`,
    `co2_scaling`, `x_fe` (bulk iron fraction, default Earth-like), plus
    CONFIGURE_OPTIONAL_KEYS, or `extras` for any other configure() kwargs.
    """
    if isinstance(raw, str):
        raw = {"atmos_type": raw}
    if not isinstance(raw, dict) or "atmos_type" not in raw:
        raise ValueError(f"run config needs atmos_type; got {raw!r}")
    atmos = resolve_atmos_type(raw["atmos_type"])
    physics = raw.get("physics_mode")
    physics = (
        resolve_physics_mode(physics) if physics else default_physics_mode(atmos)
    )
    ozone = raw["ozone"] if "ozone" in raw else default_ozone(atmos)
    extras = dict(raw.get("extras") or {})
    for key in CONFIGURE_OPTIONAL_KEYS:
        if key in raw:
            extras[key] = raw[key]
    extras.setdefault("ozone", ozone)
    extras.setdefault("rotationperiod", 1.0)
    extras.setdefault("synchronous", False)
    return {
        "atmos_type": atmos,
        "physics_mode": physics,
        "atmos_params": raw.get("atmos_params"),
        "run_mode": raw.get("run_mode", default_run_mode),
        "ozone": bool(ozone),
        "pressure_scaling": resolve_pressure_scaling(raw.get("pressure_scaling", "mass")),
        "co2_scaling": resolve_co2_scaling(raw.get("co2_scaling", "mixing_ratio")),
        "x_fe": resolve_x_fe(raw.get("x_fe")),
        "extras": extras,
    }


def resolve_run_configs(raw_list, default_run_mode="normal"):
    if not raw_list:
        raise ValueError("RUN_CONFIGS is empty")
    return [
        resolve_run_config(item, default_run_mode=default_run_mode)
        for item in raw_list
    ]


def apply_atmos_preset(params, atmos_type, overrides=None):
    """Write the preset's partial pressures onto params. Optional overrides on top."""
    key = resolve_atmos_type(atmos_type)
    preset = PRESETS[key]
    params.update(preset["gases"])
    if overrides:
        for gas_key, value in overrides.items():
            if value is None:
                continue
            params[gas_key] = value
    return preset


def total_pressure_bar(params):
    """Surface pressure [bar] as the sum of configured partial pressures."""
    return float(sum(float(params.get(k, 0.0) or 0.0) for k in GAS_KEYS))


# exo.Earthlike pins the top at 50 mbar for a ~1000 mbar surface (5%).
# exo.Model, which we use, defaults to vtype=0: sigma levels whose top
# interface is ~7.7% of the surface pressure at any pressure.
EARTH_SURFACE_MBAR = 1000.0
EARTH_MODELTOP_MBAR = 50.0
# Between these, keep Model defaults (vtype=0, no pinned top). The low end is
# 0.1 bar so mass-scaled Earth air (0.14 bar at 0.1 M_earth) keeps the same
# grid as 1 bar.
COLUMN_NEAR_EARTH_BAR = (0.1, 2.0)
# ExoPlaSim guidance: P < 0.1 bar or P > 10 bar often needs ~5 min steps.
TIMESTEP_P_THIN_BAR = 0.1
# Outside this range: no pressure broadening, extra filtering, 8-byte
# precision. Paradise et al. (2020) run PlaSim to 10 bar of N2 with
# broadening on, so the upper end matches theirs.
EXTREME_P_BAR = (0.05, 10.0)
# Pressures that keep the gravity-scaled step unchanged.
# Above the upper end the factor is (3 / P)^2: N2 air at 1 M_earth crashed
# in mkstress at 45 min for 5 bar and at 10 min for 7 and 9 bar; 15 min
# (5 bar) and 5 min (7, 9 bar) ran a full year. 3 bar runs at 45 min.
TIMESTEP_P_NEAR_EARTH_BAR = (0.5, 3.0)
TIMESTEP_P_THICK_BAR = 10.0
# Values that divide a 1440-minute day.
TIMESTEP_NICE_MIN = (45.0, 30.0, 15.0, 10.0, 5.0, 3.0, 1.5)
# Snap up to a nice value up to 10% above the target, so 1 M_earth
# (g = 9.78 from the Noack radius) keeps 45 min instead of dropping to 30.
TIMESTEP_SNAP_TOL = 1.1

# Thick columns (> TIMESTEP_P_THICK_BAR) follow the LMD Venus GCM
# (Lebonnois et al. 2010, 2016): finer vertical grid, ~1.5 min step, and a
# VIRA-like start (735 K surface, ~7.8 K/km to ~265 K at 60 km) instead of
# PlaSim's 288 K / 6.5 K/km / 12 km reference profile. ALR is only used for
# that profile.
# DZTOP: PlaSim steps land surface temperature explicitly in the atmospheric
# heat flux. At 92 bar the air is ~55x denser than Earth's, and against the
# default 0.2 m top soil layer one step of sensible heat (up to ~1.8 MW/m2)
# overshoots the air temperature, then oscillates to negative kelvin and
# crashes in mkstress after ~3 days. A 2 m layer keeps the step stable; a
# thick CO2 atmosphere has almost no diurnal surface cycle anyway.
THICK_COLUMN_LAYERS = 20
THICK_TIMESTEP_MIN = 1.5
THICK_COLUMN_NAMELIST = {
    "TGR@plasim_namelist": "735.0",
    "DTROP@plasim_namelist": "60000.0",
    "ALR@planet_namelist": "0.0078",
    "DZTOP@landmod_namelist": "2.0",
}


def column_setup(p_surf_bar, p_h2o_bar=None):
    """Vertical grid and stability knobs for this surface pressure.

    Empty between 0.1 and 2 bar, so those runs keep Model defaults.

    Thin (Mars 6.36 mbar): pin the top to 5% of P (vtype=4; the default
    grid would put it at ~7.7%) and turn off evaporation if the mix has no
    water. Earth orography stays (see
    CONFIGURE_OPTIONAL_KEYS for why it cannot be flattened).

    Thick (Venus 92 bar): keep the lid near Earth's 50 mbar so the CO2
    photosphere (~1 bar) stays in the domain. A 5% top would sit at
    4.6 bar and cut that off. Use vtype=3 (pseudolog) so 10 layers can
    span 92 bar → 50 mbar without dumping all the resolution at the
    ground. Dry mix → drycore. Above TIMESTEP_P_THICK_BAR, also start
    from THICK_COLUMN_NAMELIST (returned as `otherargs`).
    """
    p_bar = float(p_surf_bar)
    if p_bar <= 0.0:
        raise ValueError("surface pressure must be positive")
    lo, hi = COLUMN_NEAR_EARTH_BAR
    if lo <= p_bar <= hi:
        return {}
    p_mbar = p_bar * 1000.0
    extreme = p_bar < EXTREME_P_BAR[0] or p_bar > EXTREME_P_BAR[1]
    thin = p_bar < lo
    if thin:
        modeltop = min(p_mbar * (EARTH_MODELTOP_MBAR / EARTH_SURFACE_MBAR), 0.5 * p_mbar)
        vtype = 4
    else:
        modeltop = min(EARTH_MODELTOP_MBAR, 0.5 * p_mbar)
        vtype = 3
    cfg = {
        "vtype": vtype,
        "modeltop": modeltop,
        "pressurebroaden": not extreme,
    }
    if extreme:
        cfg["physicsfilter"] = "gp|exp|sp"
    # Dry surface columns (Venus / Mars surface) drop the water cycle. A dry
    # mix between 0.05 and 10 bar keeps it, so a pressure sweep of one mix
    # does not switch hydrology on and off partway through.
    if extreme and p_h2o_bar is not None and float(p_h2o_bar) <= 0.0:
        cfg["drycore"] = True
    if p_bar > TIMESTEP_P_THICK_BAR:
        cfg["otherargs"] = dict(THICK_COLUMN_NAMELIST)
    return cfg


def model_layers(p_surf_bar, default=10):
    """Vertical levels: THICK_COLUMN_LAYERS above TIMESTEP_P_THICK_BAR."""
    if float(p_surf_bar) > TIMESTEP_P_THICK_BAR:
        return max(THICK_COLUMN_LAYERS, int(default))
    return int(default)


def timestep_pressure_factor(p_surf_bar):
    """Scale Earth 45 min steps down away from ~1 bar.

    Identity between 0.5 and 3 bar. Below 0.5 bar it is sqrt(P / 0.5):
    30 min at 0.25 bar, where Earth gravity crashed at 45 min. At 6.36 mbar
    it is 5/45 (a 5 min first attempt before retries). From 3 to 10 bar it
    is (3 / P)^2, floored at 5/45: 15 min at 5 bar, 5 min at 7 and 9 bar.
    Above TIMESTEP_P_THICK_BAR it is THICK_TIMESTEP_MIN / 45.
    """
    p_bar = float(p_surf_bar)
    if p_bar <= 0.0:
        raise ValueError("surface pressure must be positive")
    lo, hi = TIMESTEP_P_NEAR_EARTH_BAR
    if lo <= p_bar <= hi:
        return 1.0
    if p_bar > TIMESTEP_P_THICK_BAR:
        return THICK_TIMESTEP_MIN / 45.0
    if p_bar > hi:
        raw = (hi / p_bar) ** 2
    else:
        raw = min(1.0, math.sqrt(p_bar / lo), p_bar / TIMESTEP_P_THIN_BAR)
    if raw >= 1.0:
        return 1.0
    return max(5.0 / 45.0, raw)


def snap_timestep_min(minutes, floor=3.0, tol=TIMESTEP_SNAP_TOL):
    """Largest nice timestep that is <= minutes * tol and >= floor."""
    target = max(float(floor), float(minutes) * float(tol))
    for dt in TIMESTEP_NICE_MIN:
        if dt <= target + 1e-12:
            return dt
    return float(floor)


def model_precision(p_surf_bar, default=4):
    """4-byte is the usual default; 8-byte for very thick/thin columns."""
    p_bar = float(p_surf_bar)
    if p_bar < EXTREME_P_BAR[0] or p_bar > EXTREME_P_BAR[1]:
        return max(8, int(default))
    return int(default)


def co2_ppmv_from_params(params):
    """CO2 mixing ratio in ppmv, matching ExoPlaSim's pCO2 / P_total conversion."""
    p_co2 = float(params.get("pCO2", 0.0) or 0.0)
    p_tot = total_pressure_bar(params)
    if p_tot <= 0.0:
        return 0.0
    return (p_co2 / p_tot) * 1.0e6


def o2_ppmv_from_params(params):
    """O2 mixing ratio in ppmv."""
    p_o2 = float(params.get("pO2", 0.0) or 0.0)
    p_tot = total_pressure_bar(params)
    if p_tot <= 0.0:
        return 0.0
    return (p_o2 / p_tot) * 1.0e6


def mole_fractions(params):
    """Dry-air mole fractions from positive partial pressures."""
    amounts = {}
    for key in GAS_KEYS:
        gas = key[1:]
        pressure = float(params.get(key, 0.0) or 0.0)
        if pressure > 0.0 and gas in SMWS:
            amounts[gas] = pressure
    total = sum(amounts.values())
    if total <= 0.0:
        raise ValueError("no gases with positive partial pressure")
    return {gas: pressure / total for gas, pressure in amounts.items()}


def mmw_from_params(params):
    """Mean molecular weight [g mol^-1] from partial pressures."""
    fractions = mole_fractions(params)
    return sum(fractions[gas] * SMWS[gas] for gas in fractions)


def thermo_from_params(params):
    """gascon = R_UNIV/mmw and akap = R/Cp for the current mix."""
    fractions = mole_fractions(params)
    mmw = sum(fractions[gas] * SMWS[gas] for gas in fractions)
    cp_molar = sum(fractions[gas] * CP_MOLAR[gas] for gas in fractions)
    return {
        "mmw": mmw,
        "gascon": R_UNIV / mmw,
        "akap": R_MOLAR / cp_molar,
    }


def apply_physics_mode(local_params, physics_mode):
    """Set gascon/akap on local_params; return exo.Model kwargs (mars flag).

    earth: leave gascon/akap to ExoPlaSim (akap stays 0.286).
    mars: Model(mars=True) → p_mars.f90 (calendar/ozone/soil/orbit too).
    other: write gascon and akap from the mix.
    """
    mode = resolve_physics_mode(physics_mode)
    local_params.pop("gascon", None)
    otherargs = dict(local_params.get("otherargs") or {})
    otherargs.pop("AKAP@planet_namelist", None)

    if mode == "earth":
        if otherargs:
            local_params["otherargs"] = otherargs
        else:
            local_params.pop("otherargs", None)
        return {"mars": False}

    if mode == "mars":
        if otherargs:
            local_params["otherargs"] = otherargs
        else:
            local_params.pop("otherargs", None)
        return {"mars": True}

    thermo = thermo_from_params(local_params)
    local_params["gascon"] = thermo["gascon"]
    otherargs["AKAP@planet_namelist"] = str(thermo["akap"])
    local_params["otherargs"] = otherargs
    return {"mars": False}


def scenario_tag(pressure_scaling="fixed", co2_scaling="mixing_ratio"):
    """`_pmass_co2pp` etc.; empty for the default fixed / mixing_ratio scenario."""
    scenario = (resolve_pressure_scaling(pressure_scaling), resolve_co2_scaling(co2_scaling))
    if scenario == DEFAULT_SCENARIO:
        return ""
    return f"_{_PRESSURE_TOKENS[scenario[0]]}_{_CO2_TOKENS[scenario[1]]}"


def gas_overrides(pco2_mbar=None, po2_mbar=None):
    """atmos_params overrides [bar] from the CLI values [mbar]; None if unset."""
    overrides = {}
    if pco2_mbar is not None:
        overrides["pCO2"] = pco2_mbar * 1.0e-3
    if po2_mbar is not None:
        overrides["pO2"] = po2_mbar * 1.0e-3
    return overrides or None


def gas_tag(overrides=None):
    """`_pco2_0p36mbar` etc.; empty without overrides."""
    tag = ""
    for key in ("pCO2", "pO2"):
        if overrides and overrides.get(key) is not None:
            mbar = f"{overrides[key] * 1.0e3:g}".replace(".", "p")
            tag += f"_{key.lower()}_{mbar}mbar"
    return tag


WORKDIR_PREFIX = "custom_earthlike_model"


def grid_workdir_suffix(mass, mstar, au, atmos_type, physics_mode, resolution="T21",
                        pressure_scaling="fixed", co2_scaling="mixing_ratio", tag="",
                        x_fe=None):
    """Per-grid-point suffix of the ExoPlaSim workdir (`WORKDIR_PREFIX + suffix`).

    Unique per mass and scaling scenario because mass_only masses run
    concurrently. `tag` keeps the Earth reference out of the sweep's 1 M_earth
    folder. `mass` may be the token from a sweep JSON name, since the mass was
    written as given (2 -> "2", 2.0 -> "20").
    """
    safe = f"{mstar}_{au}".replace(".", "p").replace("-", "m")
    res_tag = "" if resolution == "T21" else f"{resolution}_"
    return (f"{tag}{res_tag}{atmos_type}_{physics_mode}"
            f"{scenario_tag(pressure_scaling, co2_scaling)}{iron_tag(x_fe)}_"
            f"m{mass_file_token(mass)}_{safe}")


# Noack & Lasbleis (2020) Earth-like bulk iron fraction (pure-iron core,
# mantle iron number 0.1). Radius and mass-scaled pressure take x_fe.
X_FE_EARTH = 0.35


def resolve_x_fe(x_fe):
    """Bulk iron weight fraction; None means Earth-like. Noack fit range 0.15-0.8."""
    if x_fe is None:
        return X_FE_EARTH
    x_fe = float(x_fe)
    if not 0.15 <= x_fe <= 0.8:
        raise ValueError(f"x_fe {x_fe} outside Noack & Lasbleis range 0.15-0.8")
    return x_fe


def iron_tag(x_fe=None):
    """`_xfe025` etc.; empty for the Earth-like default."""
    x_fe = resolve_x_fe(x_fe)
    if abs(x_fe - X_FE_EARTH) < 1e-9:
        return ""
    return "_xfe" + f"{x_fe:g}".replace(".", "")


def regime_file_tag(run_mode, atmos_type, physics_mode,
                    pressure_scaling="fixed", co2_scaling="mixing_ratio", x_fe=None):
    """Filename tag so composition/physics/scaling combos do not overwrite each other.

    `_<mode>_<atmos>`, plus `_<physics>` when physics is not earth, plus
    scenario_tag() when the scaling is not fixed / mixing_ratio, plus
    iron_tag() when x_fe is not Earth-like. `_massonly2` is a legacy alias the
    parser still accepts.
    """
    atmos = resolve_atmos_type(atmos_type)
    physics = resolve_physics_mode(physics_mode)
    mode_tag = "_massonly" if run_mode == "mass_only" else "_normal"
    extra = f"_{atmos}" if physics == "earth" else f"_{atmos}_{physics}"
    return mode_tag + extra + scenario_tag(pressure_scaling, co2_scaling) + iron_tag(x_fe)


SWEEP_JSON_PREFIX = "16cpus_test_"
EARTH_REFERENCE_JSON = "earth_reference.json"
# Tokens come from str(mass).replace(".", ""), so 1.0 → "10" and 2 → "2".
SWEEP_MASSES = (0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2, 3, 4, 5)
_LEGACY_TAGS = {
    "_massonly2": ("mass_only", "n2", "earth"),
    "_massonly": ("mass_only", "n2", "earth"),
}
_RES_AT_END = re.compile(r"_?(T\d+)$")


def mass_file_token(mass):
    """Mass fragment in sweep JSON names. Same formula as run_model.py."""
    return str(mass).replace(".", "")


def _mass_token_map(extra_masses=()):
    mapping = {}
    for mass in SWEEP_MASSES + tuple(extra_masses):
        mapping[mass_file_token(mass)] = float(mass)
    return mapping


def _mass_from_unknown_token(token):
    if token.startswith("0") and len(token) > 1:
        return float(token[0] + "." + token[1:])
    if len(token) >= 2:
        return float(token[0] + "." + token[1:])
    return float(token)


def parse_regime_tag(tag):
    """Split `_normal_n2` / `_massonly_co2_other` / `_massonly_n2_pmass_co2pp` (and legacy `_massonly2`)."""
    if not tag:
        return None
    if tag in _LEGACY_TAGS:
        run_mode, atmos, physics = _LEGACY_TAGS[tag]
        return {"run_mode": run_mode, "atmos": atmos, "physics": physics,
                "pressure_scaling": DEFAULT_SCENARIO[0], "co2_scaling": DEFAULT_SCENARIO[1],
                "x_fe": X_FE_EARTH}
    x_fe = X_FE_EARTH
    iron = re.search(r"_xfe(\d+)$", tag)
    if iron:
        digits = iron.group(1)
        x_fe = float(digits[0] + "." + digits[1:]) if len(digits) > 1 else float(digits)
        tag = tag[:iron.start()]
    pressure_scaling, co2_scaling = DEFAULT_SCENARIO
    scen = re.search(r"_(pfix|pmass)_(co2mix|co2pp|co2area)$", tag)
    if scen:
        pressure_scaling = {v: k for k, v in _PRESSURE_TOKENS.items()}[scen.group(1)]
        co2_scaling = {v: k for k, v in _CO2_TOKENS.items()}[scen.group(2)]
        tag = tag[:scen.start()]
    if tag.startswith("_massonly"):
        run_mode = "mass_only"
        rest = tag[len("_massonly"):]
    elif tag.startswith("_normal"):
        run_mode = "normal"
        rest = tag[len("_normal"):]
    else:
        return None
    if not rest.startswith("_"):
        return None
    body = rest[1:]
    physics = "earth"
    atmos_body = body
    for mode in PHYSICS_MODES:
        suffix = "_" + mode
        if body.endswith(suffix):
            leftover = body[:-len(suffix)]
            try:
                resolve_atmos_type(leftover)
            except ValueError:
                continue
            atmos_body = leftover
            physics = mode
            break
    try:
        atmos = resolve_atmos_type(atmos_body)
    except ValueError:
        return None
    return {"run_mode": run_mode, "atmos": atmos, "physics": physics,
            "pressure_scaling": pressure_scaling, "co2_scaling": co2_scaling,
            "x_fe": x_fe}


def resolution_suffix(resolution):
    if not resolution or resolution == "T21":
        return ""
    return f"_{resolution}"


def sweep_json_name(mass, file_tag=None, resolution="T21",
                    run_mode=None, atmos_type=None, physics_mode=None):
    """`16cpus_test_<mass><tag>[_Txx].json`. T21 omits the resolution piece."""
    if file_tag is None:
        file_tag = regime_file_tag(run_mode, atmos_type, physics_mode)
    return (
        f"{SWEEP_JSON_PREFIX}{mass_file_token(mass)}"
        f"{file_tag}{resolution_suffix(resolution)}.json"
    )


def parse_sweep_json_name(name, extra_masses=()):
    """Parse a sweep JSON basename. None if it is not one."""
    base = os.path.basename(name)
    if not base.startswith(SWEEP_JSON_PREFIX) or not base.endswith(".json"):
        return None
    stem = base[len(SWEEP_JSON_PREFIX):-len(".json")]
    token_map = _mass_token_map(extra_masses)
    mass = None
    rest = None
    mass_token = None
    for token in sorted(token_map, key=len, reverse=True):
        if stem.startswith(token) and stem[len(token):].startswith("_"):
            mass = token_map[token]
            mass_token = token
            rest = stem[len(token):]
            break
    if rest is None:
        matched = re.match(r"(\d+)(_massonly2|_massonly|_normal)(.*)$", stem)
        if not matched:
            return None
        token, mode_part, leftover = matched.group(1), matched.group(2), matched.group(3)
        mass = token_map.get(token, _mass_from_unknown_token(token))
        mass_token = token
        rest = mode_part + leftover
    resolution = "T21"
    res_match = _RES_AT_END.search(rest)
    if res_match:
        resolution = res_match.group(1)
        rest = rest[:res_match.start()]
    parsed = parse_regime_tag(rest)
    if parsed is None:
        return None
    parsed.update({
        "mass": mass,
        "mass_token": mass_token,
        "resolution": resolution,
        "file_tag": rest,
        "name": base,
    })
    return parsed


def iter_sweep_json(directory, extra_masses=()):
    """Yield parse dicts (with `path`) for sweep JSON files in directory."""
    try:
        names = os.listdir(directory)
    except OSError:
        return
    for name in sorted(names):
        parsed = parse_sweep_json_name(name, extra_masses=extra_masses)
        if parsed is None:
            continue
        parsed = dict(parsed)
        parsed["path"] = os.path.join(directory, name)
        yield parsed

