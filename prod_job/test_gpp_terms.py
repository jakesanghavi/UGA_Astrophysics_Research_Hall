#!/usr/bin/env python3
"""Unit tests for SIMBA GPP-term reconstruction and the tiny diagnostic grid.

Run from prod_job/:

    python test_gpp_terms.py
"""

from __future__ import annotations

import ast
import json
import math
import os
import tempfile
import unittest

import numpy as np

import atmos_presets as ap
import gpp_terms as gt
import plot_gpp_diagnostics as plotter
import plot_veg_by_params as vegplot
import run_gpp_diagnostics as runner


class TestBetaOxygen(unittest.TestCase):
    def test_identity_in_earth_air(self):
        for co2 in (100.0, 360.0, 700.0, 2000.0):
            self.assertAlmostEqual(gt.beta_co2_ppmv(co2), co2, places=9)
        self.assertEqual(gt.beta_co2(700.0), gt.beta_co2(700.0, gt.O2_EARTH))

    def test_zero_at_rubisco_compensation_point(self):
        self.assertEqual(gt.beta_co2_ppmv(gt.RUBISCO_GAMMA_STAR), 0.0)
        self.assertEqual(gt.beta_co2(0.0, 0.0), 0.0)

    def test_more_o2_lowers_beta(self):
        self.assertLess(gt.beta_co2(500.0, 2 * gt.O2_EARTH), gt.beta_co2(500.0))
        self.assertGreater(gt.beta_co2(300.0, 0.5 * gt.O2_EARTH), gt.beta_co2(300.0))

    def test_scaled_earth_air_at_9_bar(self):
        # Same mixing ratios at 9x Earth's pressure: O2 cancels most of the
        # extra CO2, so β is below the 900 ppm cap.
        air = ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES)
        o2 = ap.o2_ppmv_from_params(ap.EARTHLIKE_GASES)
        p = 9.0 * gt.P_EARTH_BAR
        co2b = gt.beta_co2_ppmv(gt.plant_co2_ppmv(air, p), gt.plant_o2_ppmv(o2, p))
        self.assertGreater(co2b, 600.0)
        self.assertLess(co2b, 800.0)
        self.assertLess(gt.beta_co2(gt.plant_co2_ppmv(air, p), gt.plant_o2_ppmv(o2, p)),
                        gt.beta_co2(gt.CO2_SAT))

    def test_record_carries_o2_fields(self):
        rec = gt.preset_only_record(
            mass_ratio=1.0, mstar=1.0, au=1.0, atmos_type="n2", physics_mode="earth")
        # The preset is ~1.00 bar, PlaSim's Earth 1.011 bar: about 1% less O2.
        self.assertAlmostEqual(rec["o2veg_ppmv"] / gt.O2_EARTH, 1.0, delta=0.02)
        self.assertAlmostEqual(rec["co2beta_ppmv"] / rec["co2veg_ppmv"], 1.0, delta=0.01)
        self.assertAlmostEqual(rec["beta"], gt.beta_co2(rec["co2veg_ppmv"], rec["o2veg_ppmv"]))


class TestBeta(unittest.TestCase):
    def test_reference_is_one(self):
        self.assertAlmostEqual(gt.beta_co2(360.0), 1.0, places=12)

    def test_zero_at_and_below_compensation_point(self):
        self.assertEqual(gt.beta_co2(0.0), 0.0)
        self.assertEqual(gt.beta_co2(gt.CO2_COMP), 0.0)
        self.assertGreater(gt.beta_co2(gt.CO2_COMP + 10.0), 0.0)

    def test_matches_allen_prasad_c3_curve(self):
        # Allen & Prasad (2004) Fig. 1, ratio to ~360 ppm.
        self.assertAlmostEqual(gt.beta_co2(700.0), 1.39, places=2)
        self.assertAlmostEqual(gt.beta_co2(900.0), 1.50, places=2)
        self.assertAlmostEqual(gt.beta_co2(200.0), 0.60, places=2)

    def test_flat_above_saturation(self):
        top = gt.beta_co2(gt.CO2_SAT)
        self.assertEqual(gt.beta_co2(5000.0), top)
        self.assertEqual(gt.beta_co2(1.0e6), top)

    def test_plant_co2_is_not_clamped(self):
        ppmv = ap.co2_ppmv_from_params(ap.VENUSLIKE_GASES)
        self.assertGreater(ppmv, 9.0e5)
        self.assertAlmostEqual(gt.plant_co2_ppmv(ppmv), ppmv)
        earth = ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES)
        self.assertAlmostEqual(gt.plant_co2_ppmv(earth), earth)


class TestLimitationFunctions(unittest.TestCase):
    def test_temperature_switch(self):
        self.assertEqual(float(gt.f_temperature(272.15)), 0.0)
        self.assertAlmostEqual(float(gt.f_temperature(273.15 + 2.5)), 0.5, places=12)
        self.assertEqual(float(gt.f_temperature(273.15 + 10.0)), 1.0)
        self.assertEqual(float(gt.f_temperature(273.15 + 35.0)), 1.0)
        self.assertAlmostEqual(float(gt.f_temperature(273.15 + 40.0)), 0.5, places=12)
        self.assertEqual(float(gt.f_temperature(273.15 + 45.0)), 0.0)
        self.assertEqual(float(gt.f_temperature(273.15 + 50.0)), 0.0)

    def test_fpar_beer(self):
        self.assertAlmostEqual(float(gt.f_par(0.0)), 0.0, places=12)
        self.assertAlmostEqual(float(gt.f_par(math.log(2.0) / 0.5)), 0.5, places=12)

    def test_reconstruction_identity(self):
        ts = np.array([[273.15 + 10.0, 273.15 - 1.0]])
        lai = np.array([[2.0, 0.0]])
        rss = np.array([[200.0, 200.0]])
        ssru = np.array([[50.0, 50.0]])
        beta = 1.1
        rec = gt.gpp_light(beta, gt.f_temperature(ts), gt.f_par(lai), gt.sw_down(rss, ssru))
        expected_live = 3.4e-10 * 1.1 * 1.0 * (1.0 - math.exp(-0.5 * 2.0)) * 250.0
        self.assertAlmostEqual(float(rec[0, 0]), expected_live, places=16)
        self.assertEqual(float(rec[0, 1]), 0.0)  # frozen


class TestSummarize(unittest.TestCase):
    def _toy_fields(self):
        land = np.array([[1.0, 1.0], [0.0, 1.0]])
        ts = np.array([[283.15, 263.15], [283.15, 283.15]])
        lai = np.array([[1.0, 1.0], [1.0, 0.0]])
        rss = np.array([[100.0, 100.0], [100.0, 100.0]])
        ssru = np.array([[20.0, 20.0], [20.0, 20.0]])
        fT = gt.f_temperature(ts)
        fPAR = gt.f_par(lai)
        sw = gt.sw_down(rss, ssru)
        p_bar = ap.total_pressure_bar(ap.EARTHLIKE_GASES)
        beta = gt.beta_co2(
            gt.plant_co2_ppmv(ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES), p_bar),
            gt.plant_o2_ppmv(ap.o2_ppmv_from_params(ap.EARTHLIKE_GASES), p_bar))
        gppl = gt.gpp_light(beta, fT, fPAR, sw)
        gppw = np.maximum(gppl * 2.0, 1.0e-20)  # light-limited wherever cover/T allow
        gpp = np.minimum(gppl, gppw)
        return dict(
            gpp=gpp, gppl=gppl, gppw=gppw, lai=lai, ts=ts, rss=rss, ssru=ssru,
            land_mask=gt.land_mask_from_lsm(land),
            params=dict(ap.EARTHLIKE_GASES),
            mass_ratio=1.0, mstar=1.0, au=1.0, atmos_type="n2",
        )

    def test_land_mask_ignores_ocean(self):
        rec = gt.summarize_from_fields(**self._toy_fields())
        self.assertFalse(rec["crashed"])
        self.assertAlmostEqual(rec["gppl_recon_relerr"] or 0.0, 0.0, places=12)
        # Frozen land cell is in the mask; fT land-mean is 2/3.
        self.assertAlmostEqual(rec["fT"], 2.0 / 3.0, places=12)
        self.assertGreater(rec["frac_light_limited"], 0.9)
        self.assertEqual(rec["atmos"], "n2")
        self.assertAlmostEqual(
            rec["co2veg_ppmv"], gt.plant_co2_ppmv(rec["co2_ppmv"], rec["p_total_bar"]))

    def test_water_limitation_fraction(self):
        fields = self._toy_fields()
        fields["gppw"] = fields["gppl"] * 0.1
        rec = gt.summarize_from_fields(**fields)
        self.assertLess(rec["frac_light_limited"], 0.1)

    def test_crashed_record(self):
        rec = gt.base_record(
            mass_ratio=0.25, mstar=1.0, au=1.0, atmos_type="co2", crashed=True
        )
        self.assertTrue(rec["crashed"])
        self.assertIsNone(rec["gpp"])
        self.assertIsNone(rec["beta"])

    def test_crashed_with_params_fills_presets(self):
        rec = gt.summarize_from_fields(
            gpp=None, gppl=None, gppw=None, lai=None, ts=None, rss=None,
            land_mask=np.array([[1.0]]),
            params=dict(ap.PRESETS["venus_surface"]["gases"]),
            mass_ratio=1.0, mstar=1.0, au=1.0, atmos_type="venus_surface",
            crashed=True,
        )
        self.assertTrue(rec["crashed"])
        self.assertIsNone(rec["gpp"])
        self.assertIsNone(rec["gppw"])
        self.assertAlmostEqual(rec["p_total_bar"], ap.VENUS_SURFACE_BAR, places=6)
        self.assertGreater(rec["co2veg_ppmv"], 1.0e7)
        self.assertAlmostEqual(rec["beta"], gt.beta_co2(gt.CO2_SAT))
        self.assertEqual(rec["vtype"], 3)
        self.assertAlmostEqual(rec["modeltop"], 50.0, places=5)
        self.assertTrue(rec["drycore"])
        self.assertAlmostEqual(
            rec["timestep_p_factor"], ap.THICK_TIMESTEP_MIN / 45.0, places=5
        )

    def test_venus_air_co2_saturates_beta_in_summary(self):
        fields = self._toy_fields()
        fields["params"] = dict(ap.VENUSLIKE_GASES)
        fields["atmos_type"] = "co2"
        rec = gt.summarize_from_fields(**fields)
        self.assertGreater(rec["co2_ppmv"], 9.0e5)
        self.assertAlmostEqual(rec["beta"], gt.beta_co2(gt.CO2_SAT))


class TestAttribution(unittest.TestCase):
    def test_sw_dominates_when_only_sw_changes(self):
        ref = {"beta": 1.0, "fT": 1.0, "fPAR": 0.5, "SWdn": 100.0, "gpp": 1.0, "crashed": False}
        rec = dict(ref)
        rec["SWdn"] = 200.0
        rec["gpp"] = 2.0
        attr = gt.attribution_vs_reference(rec, ref)
        self.assertEqual(attr["dominant_light_term"], "SWdn")
        self.assertAlmostEqual(attr["dln"]["SWdn"], math.log(2.0), places=12)
        self.assertEqual(attr["dln"]["beta"], 0.0)

    def test_beta_dominates_n2_vs_co2_if_climate_fixed(self):
        # 280 ppm keeps beta below its cap of 1; the 400 ppm Earth mix is
        # already capped, so it would not differ from the CO2 mix.
        n2 = {
            "beta": gt.beta_co2(280.0),
            "fT": 1.0, "fPAR": 0.5, "SWdn": 200.0, "gpp": 1.0, "crashed": False,
        }
        co2 = dict(n2)
        co2["beta"] = gt.beta_co2(ap.co2_ppmv_from_params(ap.VENUSLIKE_GASES))
        attr = gt.attribution_vs_reference(co2, n2)
        self.assertEqual(attr["dominant_light_term"], "beta")
        self.assertGreater(attr["dln"]["beta"], 0.0)
        self.assertLess(attr["dln"]["beta"], math.log(2.0))
        self.assertIsNone(attr["dominant_water_term"])

    def test_plant_co2_follows_partial_pressure(self):
        earth_ppmv = ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES)
        self.assertAlmostEqual(gt.plant_co2_ppmv(400.0, gt.P_EARTH_BAR), 400.0)
        # Same 400 ubar of CO2 in 2 bar of air: 200 ppmv, but plants see 400.
        self.assertAlmostEqual(gt.plant_co2_ppmv(200.0, 2 * gt.P_EARTH_BAR), 400.0)
        # Same mixing ratio in thinner air: less CO2 for plants.
        self.assertAlmostEqual(
            gt.plant_co2_ppmv(earth_ppmv, 0.1 * gt.P_EARTH_BAR), 0.1 * earth_ppmv)
        self.assertAlmostEqual(gt.plant_co2_ppmv(800.0, 2 * gt.P_EARTH_BAR), 1600.0)

    def test_water_budget_plant_co2_and_climate(self):
        n2_co2 = gt.plant_co2_ppmv(
            ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES),
            ap.total_pressure_bar(ap.EARTHLIKE_GASES))
        vs_co2 = gt.plant_co2_ppmv(
            ap.co2_ppmv_from_params(ap.VENUS_SURFACE_GASES),
            ap.total_pressure_bar(ap.VENUS_SURFACE_GASES))
        climate = 1.5
        ref = {"co2veg_ppmv": n2_co2, "gppw": 1.0, "crashed": False}
        rec = {"co2veg_ppmv": vs_co2, "gppw": (vs_co2 / n2_co2) * climate, "crashed": False}
        budget = gt.water_budget_vs_reference(rec, ref)
        self.assertNotIn("p_total_bar", budget["dln"])
        self.assertAlmostEqual(
            budget["dln"]["co2veg_ppmv"], math.log(vs_co2 / n2_co2), places=12)
        self.assertAlmostEqual(budget["dln"]["gppw_climate"], math.log(climate), places=12)
        self.assertEqual(budget["dominant_water_term"], "co2veg_ppmv")

    def test_water_budget_crashed_still_has_plant_co2(self):
        n2_co2 = gt.plant_co2_ppmv(
            ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES),
            ap.total_pressure_bar(ap.EARTHLIKE_GASES))
        ref = {"co2veg_ppmv": n2_co2, "gppw": 1.0, "crashed": False}
        vs = gt.preset_only_record(
            mass_ratio=1.0, mstar=1.0, au=1.0,
            atmos_type="venus_surface", physics_mode="other",
        )
        budget = gt.water_budget_vs_reference(vs, ref)
        self.assertTrue(vs["crashed"])
        self.assertAlmostEqual(
            budget["dln"]["co2veg_ppmv"], math.log(vs["co2veg_ppmv"] / n2_co2), places=6)
        self.assertIsNone(budget["dln"]["gppw_climate"])

    def test_mars_surface_plant_co2_is_saturated(self):
        # ~6 mbar of CO2 is ~15x Earth's partial pressure despite the thin air.
        ms = gt.preset_only_record(
            mass_ratio=1.0, mstar=1.0, au=1.0,
            atmos_type="mars_surface", physics_mode="other",
        )
        self.assertGreater(ms["pCO2_bar"], 10 * ap.EARTHLIKE_GASES["pCO2"])
        self.assertGreater(ms["co2veg_ppmv"], gt.CO2_SAT)
        self.assertEqual(ms["beta"], gt.beta_co2(gt.CO2_SAT))
        self.assertEqual(ms["vtype"], 4)

    def test_attach_surface_stubs_on_existing_grid(self):
        live = gt.base_record(
            mass_ratio=1.0, mstar=1.0, au=1.0, atmos_type="n2",
            params=dict(ap.EARTHLIKE_GASES),
        )
        live["crashed"] = False
        live["gpp"] = 1.0
        attached = gt.attach_surface_preset_records([live])
        names = {rec["atmos"] for rec in attached}
        self.assertEqual(names, {"n2", "venus_surface", "mars_surface"})
        again = gt.attach_surface_preset_records(attached)
        self.assertEqual(len(again), len(attached))

    def test_attach_adds_earth_when_only_co2(self):
        live = gt.base_record(
            mass_ratio=1.0, mstar=1.0, au=1.0, atmos_type="co2",
            params=dict(ap.VENUSLIKE_GASES),
        )
        live["crashed"] = False
        live["gpp"] = 1.0
        attached = gt.attach_surface_preset_records([live])
        names = {rec["atmos"] for rec in attached}
        self.assertEqual(names, {"n2", "co2", "venus_surface", "mars_surface"})
        earth = [rec for rec in attached if rec["atmos"] == "n2"][0]
        self.assertTrue(earth["preset_only"])
        self.assertAlmostEqual(
            earth["p_total_bar"], ap.total_pressure_bar(ap.EARTHLIKE_GASES),
            places=6,
        )

    def test_backfill_crashed_surface_record(self):
        rec = gt.base_record(
            mass_ratio=1.0, mstar=1.0, au=1.0,
            atmos_type="mars_surface", crashed=True,
        )
        self.assertIsNone(rec["p_total_bar"])
        filled = gt.backfill_preset_fields(rec)
        self.assertAlmostEqual(filled["p_total_bar"], ap.MARS_SURFACE_BAR, places=6)
        self.assertAlmostEqual(filled["modeltop"], ap.MARS_SURFACE_BAR * 1000.0 * 0.05, places=5)


class TestPresets(unittest.TestCase):
    def test_knobs_match_helper_files(self):
        self.assertTrue(ap.PRESETS["evolved"]["apply_hhe"])
        self.assertFalse(ap.PRESETS["n2"]["apply_hhe"])
        self.assertFalse(ap.PRESETS["co2"]["apply_hhe"])
        params = dict(ap.VENUSLIKE_GASES)
        params["pN2"] = 99.0
        ap.apply_atmos_preset(params, "n2")
        self.assertAlmostEqual(params["pN2"], ap.EARTHLIKE_GASES["pN2"])
        self.assertAlmostEqual(params["pCO2"], 400.0e-6)

    def test_aliases_and_mars_preset(self):
        self.assertEqual(ap.resolve_atmos_type("earth"), "n2")
        self.assertEqual(ap.resolve_atmos_type("venus"), "co2")
        self.assertEqual(ap.resolve_atmos_type("mars"), "mars")
        params = {}
        ap.apply_atmos_preset(params, "mars")
        self.assertAlmostEqual(params["pCO2"], ap.MARSLIKE_GASES["pCO2"])
        self.assertGreater(params["pCO2"], params["pN2"])

    def test_overrides_tweak_co2_mix(self):
        params = {}
        ap.apply_atmos_preset(params, "venus", overrides={"pCO2": 0.90, "pN2": 0.10})
        self.assertAlmostEqual(params["pCO2"], 0.90)
        self.assertAlmostEqual(params["pN2"], 0.10)

    def test_surface_presets_are_not_the_defaults(self):
        self.assertAlmostEqual(ap.total_pressure_bar(ap.VENUSLIKE_GASES), 1.0, delta=0.02)
        self.assertAlmostEqual(ap.total_pressure_bar(ap.MARSLIKE_GASES), 1.0, delta=0.02)
        self.assertAlmostEqual(
            ap.total_pressure_bar(ap.PRESETS["venus_surface"]["gases"]),
            ap.VENUS_SURFACE_BAR, places=12,
        )
        self.assertAlmostEqual(
            ap.total_pressure_bar(ap.PRESETS["mars_surface"]["gases"]),
            ap.MARS_SURFACE_BAR, places=12,
        )
        params = {}
        ap.apply_atmos_preset(params, "co2")
        self.assertAlmostEqual(
            ap.total_pressure_bar(params), ap.total_pressure_bar(ap.VENUSLIKE_GASES)
        )
        params = {}
        ap.apply_atmos_preset(params, "mars")
        self.assertAlmostEqual(
            ap.total_pressure_bar(params), ap.total_pressure_bar(ap.MARSLIKE_GASES)
        )

    def test_surface_presets_keep_mole_fractions(self):
        v1 = ap.mole_fractions(ap.VENUSLIKE_GASES)
        vs = ap.mole_fractions(ap.PRESETS["venus_surface"]["gases"])
        for gas in v1:
            self.assertAlmostEqual(v1[gas], vs[gas], places=12)
        m1 = ap.mole_fractions(ap.MARSLIKE_GASES)
        ms = ap.mole_fractions(ap.PRESETS["mars_surface"]["gases"])
        for gas in m1:
            self.assertAlmostEqual(m1[gas], ms[gas], places=12)

    def test_surface_aliases_are_opt_in(self):
        self.assertEqual(ap.resolve_atmos_type("venus"), "co2")
        self.assertEqual(ap.resolve_atmos_type("venus_surface"), "venus_surface")
        self.assertEqual(ap.resolve_atmos_type("mars_surface"), "mars_surface")

    def test_evolved_hhe_dilutes_co2_ppmv(self):
        params = dict(ap.EARTHLIKE_GASES)
        params["pH2"] = 1.0
        params["pHe"] = 0.5
        diluted = ap.co2_ppmv_from_params(params)
        earth = ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES)
        self.assertLess(diluted, earth)


class TestThermoAndPhysics(unittest.TestCase):
    def test_pure_co2_matches_plasim_mars_kappa(self):
        thermo = ap.thermo_from_params({"pCO2": 1.0})
        self.assertAlmostEqual(thermo["mmw"], 44.01, places=6)
        self.assertAlmostEqual(thermo["gascon"], ap.R_UNIV / 44.01, places=6)
        self.assertAlmostEqual(thermo["akap"], 0.2273, places=4)

    def test_earthlike_akap_is_near_diatomic(self):
        thermo = ap.thermo_from_params(ap.EARTHLIKE_GASES)
        self.assertAlmostEqual(thermo["akap"], 0.286, places=2)
        self.assertAlmostEqual(thermo["gascon"], 287.0, delta=8.0)

    def test_venus_and_mars_are_both_co2_but_differ(self):
        venus = ap.thermo_from_params(ap.VENUSLIKE_GASES)
        mars = ap.thermo_from_params(ap.MARSLIKE_GASES)
        self.assertAlmostEqual(venus["akap"], 0.2273, places=2)
        self.assertAlmostEqual(mars["akap"], 0.2273, places=2)
        self.assertNotAlmostEqual(venus["mmw"], mars["mmw"], places=2)

    def test_earth_physics_does_not_write_gascon_or_akap(self):
        params = dict(ap.VENUSLIKE_GASES)
        kwargs = ap.apply_physics_mode(params, "earth")
        self.assertFalse(kwargs["mars"])
        self.assertNotIn("gascon", params)
        self.assertNotIn("AKAP@planet_namelist", params.get("otherargs", {}))

    def test_other_physics_writes_gascon_and_akap(self):
        params = dict(ap.VENUSLIKE_GASES)
        kwargs = ap.apply_physics_mode(params, "other")
        thermo = ap.thermo_from_params(ap.VENUSLIKE_GASES)
        self.assertFalse(kwargs["mars"])
        self.assertAlmostEqual(params["gascon"], thermo["gascon"])
        self.assertEqual(params["otherargs"]["AKAP@planet_namelist"], str(thermo["akap"]))

    def test_mars_physics_sets_model_flag(self):
        params = dict(ap.MARSLIKE_GASES)
        kwargs = ap.apply_physics_mode(params, "mars")
        self.assertTrue(kwargs["mars"])
        self.assertNotIn("gascon", params)

    def test_file_tags_are_uniform(self):
        self.assertEqual(ap.regime_file_tag("normal", "n2", "earth"), "_normal_n2")
        self.assertEqual(ap.regime_file_tag("mass_only", "earth", "earth"), "_massonly_n2")
        self.assertEqual(ap.regime_file_tag("mass_only", "venus", "other"), "_massonly_co2_other")
        self.assertEqual(ap.regime_file_tag("mass_only", "mars", "other"), "_massonly_mars_other")
        self.assertEqual(
            ap.regime_file_tag("mass_only", "venus_surface", "other"),
            "_massonly_venus_surface_other",
        )
        self.assertEqual(
            ap.regime_file_tag("normal", "mars_surface", "other"),
            "_normal_mars_surface_other",
        )


class TestRunConfigs(unittest.TestCase):
    def test_surface_defaults_other_and_no_ozone(self):
        vs = ap.resolve_run_config("venus_surface")
        self.assertEqual(vs["atmos_type"], "venus_surface")
        self.assertEqual(vs["physics_mode"], "other")
        self.assertFalse(vs["ozone"])
        self.assertEqual(vs["extras"]["rotationperiod"], 1.0)
        self.assertFalse(vs["extras"]["synchronous"])
        ms = ap.resolve_run_config({"atmos_type": "mars_surface"})
        self.assertEqual(ms["physics_mode"], "other")
        self.assertFalse(ms["ozone"])

    def test_run_config_pressure_defaults_to_mass(self):
        self.assertEqual(ap.resolve_run_config({"atmos_type": "n2"})["pressure_scaling"], "mass")

    def test_n2_keeps_earth_physics_and_ozone(self):
        cfg = ap.resolve_run_config({"atmos_type": "n2"})
        self.assertEqual(cfg["physics_mode"], "earth")
        self.assertTrue(cfg["ozone"])
        self.assertTrue(cfg["extras"]["ozone"])

    def test_overnight_sequence_order(self):
        cfgs = ap.resolve_run_configs(["venus_surface", "mars_surface"])
        self.assertEqual(
            [c["atmos_type"] for c in cfgs],
            ["venus_surface", "mars_surface"],
        )
        self.assertEqual(cfgs[0]["run_mode"], "normal")

    def test_empty_list_rejected(self):
        with self.assertRaises(ValueError):
            ap.resolve_run_configs([])

    def test_overrides(self):
        cfg = ap.resolve_run_config({
            "atmos_type": "co2",
            "physics_mode": "earth",
            "ozone": True,
            "run_mode": "mass_only",
            "rotationperiod": 243.0,
        })
        self.assertEqual(cfg["physics_mode"], "earth")
        self.assertTrue(cfg["ozone"])
        self.assertEqual(cfg["run_mode"], "mass_only")
        self.assertEqual(cfg["extras"]["rotationperiod"], 243.0)

    def test_column_overrides_pass_through(self):
        cfg = ap.resolve_run_config({
            "atmos_type": "mars_surface",
            "vtype": 0,
            "drycore": False,
        })
        self.assertEqual(cfg["extras"]["vtype"], 0)
        self.assertFalse(cfg["extras"]["drycore"])

    def test_run_model_default_is_n2_scaling_sequence(self):
        path = os.path.join(os.path.dirname(__file__), "run_model.py")
        with open(path) as handle:
            tree = ast.parse(handle.read(), filename=path)
        raw = None
        mode = None
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "RUN_CONFIGS" in names:
                raw = ast.literal_eval(node.value)
            if "RUN_MODE" in names:
                mode = ast.literal_eval(node.value)
        cfgs = ap.resolve_run_configs(raw, default_run_mode=mode)
        self.assertEqual(mode, "mass_only")
        self.assertTrue(all(c["atmos_type"] == "n2" for c in cfgs))
        self.assertTrue(all(c["physics_mode"] == "earth" and c["ozone"] for c in cfgs))
        self.assertEqual(
            [(c["pressure_scaling"], c["co2_scaling"]) for c in cfgs],
            [("mass", "mixing_ratio"), ("mass", "partial_pressure"),
             ("mass", "surface_area"), ("fixed", "mixing_ratio")],
        )
        tags = {ap.regime_file_tag(mode, c["atmos_type"], c["physics_mode"],
                                   c["pressure_scaling"], c["co2_scaling"]) for c in cfgs}
        self.assertEqual(len(tags), len(cfgs))


class TestAtmosphereScaling(unittest.TestCase):
    def _scaled(self, pressure_factor, gravity_factor, co2_scaling):
        params = dict(ap.EARTHLIKE_GASES)
        ap.scale_partial_pressures(params, pressure_factor, gravity_factor, co2_scaling)
        return params

    def test_mixing_ratio_scales_everything(self):
        params = self._scaled(0.5, 0.7, "mixing_ratio")
        self.assertAlmostEqual(ap.total_pressure_bar(params),
                               0.5 * ap.total_pressure_bar(ap.EARTHLIKE_GASES), places=12)
        self.assertAlmostEqual(ap.co2_ppmv_from_params(params),
                               ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES), places=9)

    def test_partial_pressure_keeps_co2_and_o2(self):
        params = self._scaled(0.5, 0.7, "partial_pressure")
        self.assertAlmostEqual(params["pCO2"], ap.EARTHLIKE_GASES["pCO2"], places=15)
        self.assertAlmostEqual(params["pO2"], ap.EARTHLIKE_GASES["pO2"], places=15)
        self.assertAlmostEqual(params["pN2"], 0.5 * ap.EARTHLIKE_GASES["pN2"], places=15)

    def test_partial_pressure_keeps_override_o2(self):
        params = dict(ap.EARTHLIKE_GASES, pO2=0.02)
        ap.scale_partial_pressures(params, 3.0, 1.5, "partial_pressure")
        self.assertAlmostEqual(params["pO2"], 0.02, places=15)

    def test_other_scalings_scale_o2(self):
        for co2_scaling in ("mixing_ratio", "surface_area"):
            params = self._scaled(0.5, 0.7, co2_scaling)
            self.assertAlmostEqual(params["pO2"], 0.5 * ap.EARTHLIKE_GASES["pO2"], places=15)

    def test_surface_area_scales_co2_with_gravity(self):
        params = self._scaled(0.5, 0.7, "surface_area")
        self.assertAlmostEqual(params["pCO2"], 0.7 * ap.EARTHLIKE_GASES["pCO2"], places=15)

    def test_unknown_names_rejected(self):
        with self.assertRaises(ValueError):
            ap.resolve_pressure_scaling("radius")
        with self.assertRaises(ValueError):
            ap.resolve_co2_scaling("volume")

    def test_tags_round_trip_and_default_has_no_suffix(self):
        self.assertEqual(ap.regime_file_tag("mass_only", "n2", "earth"), "_massonly_n2")
        for p in ap.PRESSURE_SCALINGS:
            for c in ap.CO2_SCALINGS:
                tag = ap.regime_file_tag("mass_only", "n2", "earth", p, c)
                parsed = ap.parse_regime_tag(tag)
                self.assertEqual((parsed["pressure_scaling"], parsed["co2_scaling"]), (p, c))
                self.assertEqual(parsed["atmos"], "n2")
        parsed = ap.parse_sweep_json_name("16cpus_test_15_massonly_co2_other_pmass_co2pp.json")
        self.assertEqual((parsed["atmos"], parsed["physics"], parsed["mass"]), ("co2", "other", 1.5))

    def test_mass_scaled_pressure_stays_on_default_grid(self):
        p = 1.01 * 0.1 ** (2 - 4 * 0.282)
        self.assertGreater(p, 0.1)
        self.assertEqual(ap.column_setup(p, p_h2o_bar=0.01 * p), {})
        # Thin air shortens the step, but 0.1 M_earth is already g-limited.
        self.assertLess(ap.timestep_pressure_factor(p), 1.0)
        if mh is not None:
            g = mh.planet_bulk(0.1)["gravity"]
            self.assertEqual(mh.planet_timestep(g, p_surf_bar=p), mh.planet_timestep(g))

    def test_thin_air_at_earth_gravity_gets_30_min(self):
        self.assertAlmostEqual(ap.timestep_pressure_factor(0.25), 0.5 ** 0.5)
        self.assertEqual(ap.timestep_pressure_factor(0.5), 1.0)
        if mh is not None:
            g = mh.planet_bulk(1.0)["gravity"]
            self.assertEqual(mh.planet_timestep(g, p_surf_bar=0.25), 30.0)


    def test_dense_air_steps(self):
        self.assertEqual(ap.timestep_pressure_factor(3.0), 1.0)
        if mh is not None:
            g = mh.planet_bulk(1.0)["gravity"]
            steps = [mh.planet_timestep(g, p_surf_bar=p) for p in (3, 5, 7, 9)]
            self.assertEqual(steps, [45.0, 15.0, 5.0, 5.0])


class TestColumnSetup(unittest.TestCase):
    def test_one_bar_keeps_model_defaults(self):
        self.assertEqual(ap.column_setup(1.0), {})
        self.assertEqual(ap.column_setup(ap.total_pressure_bar(ap.VENUSLIKE_GASES)), {})
        self.assertEqual(ap.model_precision(1.0), 4)
        self.assertEqual(ap.timestep_pressure_factor(1.0), 1.0)

    def test_mars_surface_top_below_surface(self):
        p = ap.total_pressure_bar(ap.PRESETS["mars_surface"]["gases"])
        cfg = ap.column_setup(p, p_h2o_bar=0.0)
        self.assertLess(p * 1000.0, 50.0)
        self.assertEqual(cfg["vtype"], 4)
        self.assertLess(cfg["modeltop"], p * 1000.0)
        self.assertAlmostEqual(cfg["modeltop"], p * 1000.0 * 0.05, places=5)
        self.assertNotIn("orography", cfg)
        self.assertTrue(cfg["drycore"])
        self.assertFalse(cfg["pressurebroaden"])
        self.assertEqual(cfg["physicsfilter"], "gp|exp|sp")
        self.assertEqual(ap.model_precision(p), 8)
        self.assertAlmostEqual(ap.timestep_pressure_factor(p), 5.0 / 45.0, places=5)

    def test_venus_surface_keeps_earth_lid(self):
        p = ap.total_pressure_bar(ap.PRESETS["venus_surface"]["gases"])
        cfg = ap.column_setup(p, p_h2o_bar=0.0)
        self.assertEqual(cfg["vtype"], 3)
        self.assertAlmostEqual(cfg["modeltop"], 50.0, places=5)
        self.assertLess(cfg["modeltop"], p * 1000.0)
        self.assertNotIn("orography", cfg)
        self.assertTrue(cfg["drycore"])
        self.assertFalse(cfg["pressurebroaden"])
        self.assertEqual(cfg["physicsfilter"], "gp|exp|sp")
        self.assertEqual(ap.model_precision(p), 8)
        self.assertAlmostEqual(
            ap.timestep_pressure_factor(p), ap.THICK_TIMESTEP_MIN / 45.0, places=5
        )
        self.assertEqual(ap.model_layers(p), ap.THICK_COLUMN_LAYERS)
        self.assertEqual(cfg["otherargs"], ap.THICK_COLUMN_NAMELIST)
        self.assertEqual(cfg["otherargs"]["DZTOP@landmod_namelist"], "2.0")

    def test_thin_and_one_bar_keep_default_layers_and_start(self):
        p_mars = ap.total_pressure_bar(ap.PRESETS["mars_surface"]["gases"])
        self.assertEqual(ap.model_layers(p_mars), 10)
        self.assertEqual(ap.model_layers(1.0), 10)
        self.assertNotIn("otherargs", ap.column_setup(p_mars, p_h2o_bar=0.0))

    def test_wet_thick_column_does_not_force_drycore(self):
        cfg = ap.column_setup(92.0, p_h2o_bar=0.01)
        self.assertNotIn("drycore", cfg)
        self.assertEqual(cfg["vtype"], 3)
        self.assertAlmostEqual(cfg["modeltop"], 50.0, places=5)

    def test_snap_timestep(self):
        self.assertEqual(ap.snap_timestep_min(45.0), 45.0)
        self.assertEqual(ap.snap_timestep_min(11.0), 10.0)
        self.assertEqual(ap.snap_timestep_min(4.9), 5.0)
        self.assertEqual(ap.snap_timestep_min(4.4), 3.0)
        self.assertEqual(ap.snap_timestep_min(44.0), 45.0)
        self.assertEqual(ap.snap_timestep_min(4.9, tol=1.0), 3.0)
        self.assertEqual(ap.snap_timestep_min(5.0), 5.0)
        self.assertEqual(ap.snap_timestep_min(2.0, floor=3.0), 3.0)
        self.assertEqual(ap.snap_timestep_min(1.5, floor=1.5), 1.5)


try:
    import model_helpers as mh
except Exception:  # exoplasim not installed
    mh = None


@unittest.skipIf(mh is None, "model_helpers needs exoplasim")
class TestPlanetTimestepAndBuild(unittest.TestCase):
    def test_mass_scaling_factors(self):
        pf, gf = mh.atmosphere_scale_factors(1.0, "mass")
        self.assertAlmostEqual(pf, 1.0, places=12)
        self.assertAlmostEqual(gf, 1.0, places=12)
        pf, gf = mh.atmosphere_scale_factors(0.1, "mass")
        self.assertAlmostEqual(pf, 0.1 ** (2 - 4 * 0.282), places=6)
        self.assertAlmostEqual(gf, 0.1 ** (1 - 2 * 0.282), places=6)
        self.assertEqual(mh.atmosphere_scale_factors(0.1, "fixed")[0], 1.0)

    def test_earth_mass_keeps_45_min(self):
        g = mh.planet_bulk(1.0)["gravity"]
        self.assertLess(g, mh.G_EARTH)
        self.assertEqual(mh.planet_timestep(g), 45.0)
        self.assertEqual(mh.planet_timestep(g, p_surf_bar=ap.MARS_SURFACE_BAR), 5.0)

    def test_venus_surface_starts_at_thick_step(self):
        g = mh.planet_bulk(1.0)["gravity"]
        self.assertEqual(
            mh.planet_timestep(g, p_surf_bar=ap.VENUS_SURFACE_BAR),
            ap.THICK_TIMESTEP_MIN,
        )
        low_g = mh.planet_bulk(0.1)["gravity"]
        self.assertEqual(
            mh.planet_timestep(low_g, attempt=2, p_surf_bar=ap.VENUS_SURFACE_BAR),
            ap.THICK_TIMESTEP_MIN,
        )

    def test_low_g_one_bar_floor_unchanged(self):
        low_g = mh.planet_bulk(0.1)["gravity"]
        self.assertEqual(mh.planet_timestep(low_g, attempt=2), mh.MIN_TIMESTEP_MIN)

    def test_build_requirements_match_column_choices(self):
        n2_fixed = mh.build_requirements(1.0, atmos_type="n2", physics_mode="earth")
        n2_mass = mh.build_requirements(0.1, atmos_type="n2", physics_mode="earth",
                                        pressure_scaling="mass")
        self.assertEqual(n2_fixed, n2_mass)
        self.assertIn("precision=4", n2_fixed[1])
        mars = mh.build_requirements(1.0, atmos_type="mars_surface", physics_mode="other")
        self.assertEqual(mars[0], n2_fixed[0])
        self.assertIn("precision=8", mars[1])
        venus = mh.build_requirements(1.0, atmos_type="venus_surface", physics_mode="other")
        self.assertEqual(venus[0], mh.build_key("T21", ap.THICK_COLUMN_LAYERS, mh.NCPUS))

    def test_build_signature_tracks_precision_and_mars(self):
        key = mh.build_key("T21", 20, 4)
        self.assertEqual(key, "t21_l20_p4")
        base = mh.build_signature("abc", 4, False)
        self.assertNotEqual(base, mh.build_signature("abc", 8, False))
        self.assertNotEqual(base, mh.build_signature("abc", 4, True))
        self.assertNotEqual(base, mh.build_signature("abd", 4, False))


class TestDiagnosticCli(unittest.TestCase):
    def test_default_grid_is_tiny(self):
        args = runner.parse_args([])
        tasks = runner.build_tasks(args)
        # 1 atmos × 3 masses × 1 (M*, AU)
        self.assertEqual(len(tasks), 3)
        self.assertEqual(args.years, 1)
        self.assertEqual({t[0] for t in tasks}, {"n2"})

    def test_pressure_axis_holds_mass_and_scales_all_gases(self):
        args = runner.parse_args([
            "--axis", "pressure", "--atmos", "n2", "--masses", "1,2", "--pressures", "0.5,3",
        ])
        tasks = runner.build_tasks(args)
        self.assertEqual([(t[1], t[5]) for t in tasks], [(1.0, 0.5), (1.0, 3.0)])
        base = ap.PRESETS["n2"]["gases"]
        overrides = runner.pressure_overrides("n2", 3.0)
        self.assertAlmostEqual(ap.total_pressure_bar(overrides), 3.0)
        self.assertAlmostEqual(
            ap.co2_ppmv_from_params(overrides), ap.co2_ppmv_from_params(dict(base)))

    def test_time_limit_defaults_to_20_minutes(self):
        self.assertEqual(runner.parse_args([]).max_minutes, 20.0)
        self.assertEqual(runner.parse_args(["--max-minutes", "0"]).max_minutes, 0.0)

    def test_pressure_points_get_their_own_key_and_workdir(self):
        keys = {runner.record_key("n2", 1.0, 1.0, 1.0, "earth", p) for p in (None, 0.5, 3.0)}
        self.assertEqual(len(keys), 3)
        self.assertEqual(runner.record_key("n2", 1.0, 1.0, 1.0), "n2|1.0|1.0|1.0|earth")
        dirs = {runner.workdir_suffix("n2", 1.0, 1.0, 1.0, "earth", p) for p in (None, 0.5, 3.0)}
        self.assertEqual(len(dirs), 3)

    def test_pressure_plots_skip_crashes_and_use_1_bar_reference(self):
        import plot_pressure_sweep as pplot
        records = [
            {"p_target_bar": p, "crashed": crashed, "area_gpp": g, "mass_ratio": 1.0,
             "planet_gpp_pgc_yr": None if g is None else 10.0 * g,
             "ts_global_C": 15.0, "ts_land_area_C": 8.0}
            for p, crashed, g in ((3.0, False, 1.0), (0.5, False, 3.0),
                                  (1.0, False, 2.0), (5.0, True, None))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sweep.json")
            with open(path, "w") as handle:
                json.dump({"records": records}, handle)
            loaded = pplot.load_pressure_records(path)
            self.assertEqual([rec["p_target_bar"] for rec in loaded], [0.5, 1.0, 3.0])
            self.assertEqual(pplot.reference_record(loaded)["area_gpp"], 2.0)
            self.assertEqual(pplot.main([path]), 0)
            for name in ("sweep_gpp.png", "sweep_total.png", "sweep_temp.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, name)))

    def test_aliases_and_mars_are_accepted(self):
        args = runner.parse_args(["--dry-run", "--atmos", "earth,venus,mars", "--masses", "1"])
        self.assertEqual(args.atmos, ["n2", "co2", "mars"])

    def test_surface_presets_are_accepted(self):
        args = runner.parse_args([
            "--dry-run", "--atmos", "venus_surface,mars_surface", "--masses", "1",
        ])
        self.assertEqual(args.atmos, ["venus_surface", "mars_surface"])

    def test_preset_only_writes_json_without_exoplasim(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "gpp_diag.json")
            rc = runner.main([
                "--preset-only", "--atmos", "venus_surface,mars_surface",
                "--masses", "1", "--output", out,
            ])
            self.assertEqual(rc, 0)
            with open(out) as handle:
                bundle = json.load(handle)
            atmos = {rec["atmos"] for rec in bundle["records"]}
            self.assertEqual(atmos, {"venus_surface", "mars_surface"})
            for rec in bundle["records"]:
                self.assertTrue(rec["crashed"])
                self.assertTrue(rec["preset_only"])
                self.assertIsNone(rec["gpp"])
                self.assertIsNotNone(rec["p_total_bar"])
                self.assertIsNotNone(rec["beta"])
            knobs = os.path.join(tmp, "gpp_diag_plots", "gpp_preset_knobs.png")
            self.assertTrue(os.path.isfile(knobs), knobs)
            self.assertGreater(os.path.getsize(knobs), 1000)

    def test_physics_mapping_matches_demo(self):
        args = runner.parse_args([
            "--dry-run", "--atmos", "n2,co2,mars", "--masses", "1,1.5",
            "--physics", "n2=earth,co2=other,mars=other",
        ])
        tasks = runner.build_tasks(args)
        self.assertEqual(len(tasks), 6)
        by_atmos = {t[0]: t[4] for t in tasks}
        self.assertEqual(by_atmos["n2"], "earth")
        self.assertEqual(by_atmos["co2"], "other")
        self.assertEqual(by_atmos["mars"], "other")

    def test_default_physics_follows_the_mix(self):
        args = runner.parse_args(["--dry-run", "--atmos", "n2,mars", "--masses", "1"])
        physics = {t[0]: t[4] for t in runner.build_tasks(args)}
        self.assertEqual(physics, {"n2": "earth", "mars": "other"})

    def test_dry_mix_keeps_water_cycle_below_10_bar(self):
        for p in (0.5, 3.0, 9.0):
            self.assertNotIn("drycore", ap.column_setup(p, p_h2o_bar=0.0))
        self.assertTrue(ap.column_setup(20.0, p_h2o_bar=0.0)["drycore"])

    def test_dry_run_does_not_import_exoplasim(self):
        args = runner.parse_args(["--dry-run", "--atmos", "n2", "--masses", "1"])
        tasks = runner.build_tasks(args)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(runner.main(["--dry-run", "--atmos", "n2", "--masses", "1"]), 0)

    def test_axis_au_with_fixed_mass(self):
        args = runner.parse_args(["--axis", "au", "--atmos", "n2", "--masses", "1,2,3"])
        tasks = runner.build_tasks(args)
        # masses collapsed to 1.0 when more than one mass given on au axis
        self.assertTrue(all(t[1] == 1.0 for t in tasks))
        self.assertGreaterEqual(len(tasks), 3)


class TestPlotter(unittest.TestCase):
    def test_plotter_writes_pngs_from_schema(self):
        records = []
        gases = {
            "n2": ap.EARTHLIKE_GASES,
            "co2": ap.VENUSLIKE_GASES,
            "evolved": ap.EARTHLIKE_GASES,
        }
        for atmos, beta_scale in (("n2", 1.0), ("co2", 3.2), ("evolved", 0.9)):
            p_tot = ap.total_pressure_bar(gases[atmos])
            co2veg = gt.plant_co2_ppmv(ap.co2_ppmv_from_params(gases[atmos]))
            for mass, sw in ((0.25, 180.0), (1.0, 150.0), (2.0, 120.0)):
                fT = 1.0
                fPAR = 0.4 + 0.1 * mass
                gppl = 3.4e-10 * beta_scale * fT * fPAR * sw
                water_scale = 0.4 if atmos == "co2" else 2.0
                gppw = gppl * water_scale
                records.append({
                    "atmos": atmos,
                    "mass_ratio": mass,
                    "mstar": 1.0,
                    "au": 1.0,
                    "crashed": False,
                    "gpp": min(gppl, gppw),
                    "gppl": gppl,
                    "gppw": gppw,
                    "beta": beta_scale,
                    "fT": fT,
                    "fPAR": fPAR,
                    "SWdn": sw,
                    "frac_light_limited": 1.0 if water_scale > 1.0 else 0.0,
                    "lai": 1.2,
                    "ts_C": 12.0,
                    "p_total_bar": p_tot,
                    "co2veg_ppmv": co2veg,
                })
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "gpp_diag.json")
            outdir = os.path.join(tmp, "plots")
            with open(json_path, "w") as handle:
                json.dump({"axis": "mass", "records": records}, handle)
            plotter.main(["--input", json_path, "--outdir", outdir])
            self.assertNotIn("venus_surface", {
                rec["atmos"] for rec in plotter.prepare_records(records)
            })
            prepared = plotter.prepare_records(records, attach_stubs=True)
            by_atmos = plotter.grouped(prepared)
            self.assertIn("venus_surface", by_atmos)
            self.assertIn("mars_surface", by_atmos)
            self.assertEqual(plotter.knob_label("n2"), "Earth")
            self.assertEqual(plotter.PRESET_COMPARE_STYLES["n2"]["color"], "green")
            self.assertEqual(plotter.PRESET_COMPARE_STYLES["n2"]["marker"], "x")
            earth_only = plotter.prepare_records(
                [rec for rec in records if rec["atmos"] == "co2"],
                attach_stubs=False,
            )
            self.assertIn("n2", {rec["atmos"] for rec in earth_only})
            self.assertNotIn("venus_surface", {rec["atmos"] for rec in earth_only})
            self.assertEqual(
                plotter.atmos_with_gpp(by_atmos),
                ["n2", "co2", "evolved"],
            )
            for name in (
                "gpp_terms_by_atmos.png",
                "gpp_terms_overlay.png",
                "gpp_rates_by_atmos.png",
                "gpp_rate_regime_bars.png",
                "gpp_ratio_vs_earth.png",
                "gpp_regime_bars.png",
                "gpp_dln_attribution.png",
                "gpp_water_dln_attribution.png",
                "gpp_preset_knobs.png",
            ):
                path = os.path.join(outdir, name)
                self.assertTrue(os.path.isfile(path), name)
                self.assertGreater(os.path.getsize(path), 1000)


class TestLandGppSummary(unittest.TestCase):
    lat = np.array([60.0, 0.0, -60.0])

    def test_uniform_field(self):
        gpp = np.full((3, 4), 2e-9)
        lsm = np.zeros((3, 4))
        lsm[:, :2] = 1.0
        avg, tot, area, total = gt.land_gpp_summary(gpp, lsm, self.lat, 1.0)
        self.assertAlmostEqual(avg, 2e-9)
        self.assertAlmostEqual(tot, 6 * 2e-9)
        self.assertAlmostEqual(area, 2e-9)
        land_m2 = 0.5 * 4 * math.pi * gt.EARTH_RADIUS_M ** 2
        self.assertAlmostEqual(total, 2e-9 * land_m2 * gt.SECONDS_PER_YEAR / 1e12)

    def test_cos_latitude_weighting(self):
        gpp = np.array([[1.0], [0.0], [1.0]])
        lsm = np.ones((3, 1))
        avg, _tot, area, _total = gt.land_gpp_summary(gpp, lsm, self.lat, 1.0)
        self.assertAlmostEqual(avg, 2 / 3)
        self.assertAlmostEqual(area, 0.5)   # cos 60 = 0.5 per polar row, 1 at equator

    def test_total_scales_with_radius_squared_and_time_axis(self):
        gpp = np.ones((12, 3, 2))
        lsm = np.ones((12, 3, 2))
        small = gt.land_gpp_summary(gpp, lsm, self.lat, 0.5)
        big = gt.land_gpp_summary(gpp, lsm, self.lat, 1.0)
        self.assertAlmostEqual(small[2], big[2])
        self.assertAlmostEqual(big[3] / small[3], 4.0)

    def test_area_mean_weights_by_latitude_and_mask(self):
        field = np.array([[1.0], [0.0], [1.0]])
        self.assertAlmostEqual(gt.area_mean(field, self.lat), 0.5)
        mask = np.array([[True], [True], [False]])
        self.assertAlmostEqual(gt.area_mean(field, self.lat, mask), 1 / 3)
        self.assertAlmostEqual(gt.area_mean(np.stack([field, field]), self.lat), 0.5)

    def test_metric_indices_match_entry_layout(self):
        entry = ["avg", "tot", "startemp", "flux", "area", "total"]
        self.assertEqual([entry[i] for i in gt.GPP_METRIC_INDEX.values()],
                         ["tot", "area", "total"])


class TestWorkdirNames(unittest.TestCase):
    def test_matches_sweep_folder_names(self):
        self.assertEqual(
            ap.grid_workdir_suffix(0.25, "1.0", "1.0", "n2", "earth"),
            "n2_earth_m025_1p0_1p0",
        )
        self.assertEqual(
            ap.grid_workdir_suffix(2, "1.0", "1.0", "n2", "earth",
                                   pressure_scaling="mass", co2_scaling="partial_pressure"),
            "n2_earth_pmass_co2pp_m2_1p0_1p0",
        )
        self.assertEqual(
            ap.grid_workdir_suffix(1.0, 1.0, 1.0, "n2", "earth", tag="ref_"),
            "ref_n2_earth_m10_1p0_1p0",
        )

    def test_parsed_mass_token_rebuilds_folder(self):
        name = ap.sweep_json_name(2, run_mode="mass_only", atmos_type="n2",
                                  physics_mode="earth")
        parsed = ap.parse_sweep_json_name(name)
        self.assertEqual(parsed["mass"], 2.0)
        self.assertEqual(parsed["mass_token"], "2")
        self.assertIn("_m2_", ap.grid_workdir_suffix(
            parsed["mass_token"], "1.0", "1.0", "n2", "earth"))


@unittest.skipIf(mh is None, "model_helpers needs exoplasim")
class TestBackfill(unittest.TestCase):
    def _netcdf(self, path, value):
        import netCDF4
        with netCDF4.Dataset(path, "w") as data:
            data.createDimension("time", 2)
            data.createDimension("lat", 3)
            data.createDimension("lon", 2)
            data.createVariable("lat", "f8", ("lat",))[:] = [60.0, 0.0, -60.0]
            data.createVariable("veggpp", "f8", ("time", "lat", "lon"))[:] = value
            data.createVariable("lsm", "f8", ("time", "lat", "lon"))[:] = 1.0

    def test_appends_area_metrics_and_skips_other_runs(self):
        import backfill_area_gpp as backfill
        with tempfile.TemporaryDirectory() as tmp:
            good, stale = os.path.join(tmp, "good"), os.path.join(tmp, "stale")
            os.makedirs(good)
            os.makedirs(stale)
            self._netcdf(os.path.join(good, "MOST.00002.nc"), 2e-9)
            self._netcdf(os.path.join(stale, "MOST.00002.nc"), 3e-9)
            path = os.path.join(tmp, "sweep.json")
            payload = {"1.0": {"1.0": [2e-9, 12e-9, 5697.0, 1270.0],
                               "2.0": [2e-9, 12e-9, 5697.0, 1270.0]}}
            with open(path, "w") as handle:
                json.dump(payload, handle)
            updated, skipped = backfill.backfill_file(
                path, lambda ms, au: good if au == "1.0" else stale, 1.0)
            self.assertEqual(len(updated), 1)
            self.assertEqual(len(skipped), 1)
            with open(path) as handle:
                result = json.load(handle)
            self.assertEqual(len(result["1.0"]["1.0"]), 6)
            self.assertAlmostEqual(result["1.0"]["1.0"][4], 2e-9)
            self.assertEqual(len(result["1.0"]["2.0"]), 4)


class TestSweepFilenames(unittest.TestCase):
    def test_roundtrip_current_tags(self):
        for run_mode in ("normal", "mass_only"):
            for atmos in ap.PRESETS:
                for physics in ap.PHYSICS_MODES:
                    name = ap.sweep_json_name(
                        1.0, run_mode=run_mode, atmos_type=atmos, physics_mode=physics,
                    )
                    parsed = ap.parse_sweep_json_name(name)
                    self.assertEqual(parsed["mass"], 1.0, name)
                    self.assertEqual(parsed["run_mode"], run_mode, name)
                    self.assertEqual(parsed["atmos"], atmos, name)
                    self.assertEqual(parsed["physics"], physics, name)
                    self.assertEqual(parsed["resolution"], "T21", name)

    def test_mass_tokens(self):
        self.assertEqual(ap.mass_file_token(0.1), "01")
        self.assertEqual(ap.mass_file_token(0.25), "025")
        self.assertEqual(ap.mass_file_token(1.0), "10")
        self.assertEqual(ap.mass_file_token(2), "2")
        self.assertEqual(ap.parse_sweep_json_name("16cpus_test_01_normal_n2.json")["mass"], 0.1)
        self.assertEqual(ap.parse_sweep_json_name("16cpus_test_025_normal_n2.json")["mass"], 0.25)
        self.assertEqual(ap.parse_sweep_json_name("16cpus_test_2_normal_n2.json")["mass"], 2.0)

    def test_legacy_massonly_names(self):
        for name in ("16cpus_test_10_massonly2.json", "16cpus_test_10_massonly.json"):
            parsed = ap.parse_sweep_json_name(name)
            self.assertEqual(parsed["run_mode"], "mass_only")
            self.assertEqual(parsed["atmos"], "n2")
            self.assertEqual(parsed["physics"], "earth")
            self.assertEqual(parsed["mass"], 1.0)

    def test_t42_suffix_has_underscore(self):
        name = ap.sweep_json_name(
            1.5, run_mode="normal", atmos_type="co2", physics_mode="other",
            resolution="T42",
        )
        self.assertEqual(name, "16cpus_test_15_normal_co2_other_T42.json")
        parsed = ap.parse_sweep_json_name(name)
        self.assertEqual(parsed["resolution"], "T42")
        glued = ap.parse_sweep_json_name("16cpus_test_15_normal_co2_otherT42.json")
        self.assertEqual(glued["resolution"], "T42")
        self.assertEqual(glued["atmos"], "co2")

    def test_venus_surface_not_confused_with_physics(self):
        parsed = ap.parse_sweep_json_name(
            "16cpus_test_10_normal_venus_surface_other.json"
        )
        self.assertEqual(parsed["atmos"], "venus_surface")
        self.assertEqual(parsed["physics"], "other")


class TestPlotVegByParams(unittest.TestCase):
    def _write_json(self, path, payload):
        with open(path, "w") as handle:
            json.dump(payload, handle)

    def test_discovers_legacy_and_current_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_json(
                os.path.join(tmp, "16cpus_test_10_massonly2.json"),
                {"1.0": {"1.0": [1.0, 8.0, 255.0, 1367.0]}},
            )
            self._write_json(
                os.path.join(tmp, ap.sweep_json_name(
                    1.5, run_mode="mass_only", atmos_type="n2", physics_mode="earth",
                )),
                {"1.0": {"1.0": [1.0, 9.0, 255.0, 1367.0]}},
            )
            self._write_json(
                os.path.join(tmp, ap.sweep_json_name(
                    1.0, run_mode="normal", atmos_type="co2", physics_mode="other",
                )),
                {
                    "0.8": {
                        "0.9": [1.0, 3.0, 255.0, 1367.0],
                        "1.0": [1.0, 4.0, 255.0, 1367.0],
                    },
                    "1.0": {
                        "0.95": [1.0, 5.0, 255.0, 1367.0],
                        "1.05": [1.0, 6.0, 255.0, 1367.0],
                    },
                },
            )
            groups = vegplot.discover(tmp)
            self.assertEqual(len(groups[("mass_only", "n2", "earth", "T21", "")]), 2)
            self.assertEqual(len(groups[("normal", "co2", "other", "T21", "")]), 1)

    def test_writes_named_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            earth = {"1.0": {"1.0": [1.0, 10.0, 255.0, 1367.0]}}
            self._write_json(os.path.join(tmp, ap.EARTH_REFERENCE_JSON), earth)
            self._write_json(
                os.path.join(tmp, "16cpus_test_10_massonly2.json"),
                {"1.0": {"1.0": [1.0, 8.0, 255.0, 1367.0]}},
            )
            self._write_json(
                os.path.join(tmp, ap.sweep_json_name(
                    1.5, run_mode="mass_only", atmos_type="n2", physics_mode="earth",
                )),
                {"1.0": {"1.0": [1.0, 9.0, 255.0, 1367.0]}},
            )
            self._write_json(
                os.path.join(tmp, ap.sweep_json_name(
                    1.0, run_mode="normal", atmos_type="co2", physics_mode="other",
                )),
                {
                    "0.8": {"1.0": [1.0, 4.0, 255.0, 1367.0]},
                    "1.0": {"1.0": [1.0, 5.0, 255.0, 1367.0]},
                },
            )
            rc = vegplot.main(["--dir", tmp, "--outdir", tmp, "--metric", "cells"])
            self.assertEqual(rc, 0)
            expected = [
                "gpp_massonly_n2_earth.png",
                "gpp_normal_co2_other_shared_linear.png",
                "gpp_normal_co2_other_shared_log.png",
                "gpp_normal_co2_other_indep_linear.png",
            ]
            for name in expected:
                path = os.path.join(tmp, name)
                self.assertTrue(os.path.isfile(path), name)
                self.assertGreater(os.path.getsize(path), 1000)

    def test_area_metrics_and_fallback_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Earth reference predates the area metrics: fall back to the
            # fixed-pressure 1 M_earth sweep point.
            self._write_json(os.path.join(tmp, ap.EARTH_REFERENCE_JSON),
                             {"1.0": {"1.0": [1.0, 10.0, 255.0, 1367.0]}})
            for mass, area, total in ((1.0, 2.0, 8.0), (2, 1.0, 12.0)):
                self._write_json(
                    os.path.join(tmp, ap.sweep_json_name(
                        mass, run_mode="mass_only", atmos_type="n2", physics_mode="earth",
                    )),
                    {"1.0": {"1.0": [1.0, 9.0, 255.0, 1367.0, area, total]}},
                )
            groups = vegplot.discover(tmp)
            key = ("mass_only", "n2", "earth", "T21", "")
            self.assertIsNone(vegplot.load_earth_baseline(
                os.path.join(tmp, ap.EARTH_REFERENCE_JSON), 4))
            base, source = vegplot.fallback_baseline(groups, key, 4)
            self.assertEqual(base, 2.0)
            self.assertIn("_10_", source)
            masses, data = vegplot.load_regime(groups[key])
            self.assertAlmostEqual(vegplot.normalized_gpp(data, 2.0, "1.0", "1.0", 8.0, 5), 1.5)
            rc = vegplot.main(["--dir", tmp, "--outdir", tmp])
            self.assertEqual(rc, 0)
            for name in ("gpp_massonly_n2_earth_perarea.png", "gpp_massonly_n2_earth_total.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, name)), name)

    def test_missing_metric_is_nan_crash_is_zero(self):
        data = {1.0: {"1.0": {"1.0": [1.0, 9.0, 255.0, 1367.0]}},
                2.0: {"1.0": {"1.0": [None, None, 255.0, 1367.0, None, None]}}}
        self.assertTrue(math.isnan(vegplot.normalized_gpp(data, 1.0, "1.0", "1.0", 1.0, 4)))
        self.assertEqual(vegplot.normalized_gpp(data, 2.0, "1.0", "1.0", 1.0, 4), 0.0)

    def test_list_and_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = vegplot.main(["--dir", tmp, "--list"])
            self.assertEqual(rc, 0)
            rc = vegplot.main(["--dir", tmp])
            self.assertEqual(rc, 1)


class TestSimbaPatch(unittest.TestCase):
    def test_patch_declares_namelist_vars(self):
        path = os.path.join(os.path.dirname(__file__), "plasim_patches", "simba.f90")
        self.assertTrue(os.path.isfile(path), path)
        with open(path) as handle:
            text = handle.read()
        for token in ("co2veg", "t_hot", "t_kill", "zco2p", "c3_rate", "co2_sat"):
            self.assertIn(token, text)


class TestIronContent(unittest.TestCase):
    def test_default_is_earth_like_and_untagged(self):
        self.assertEqual(ap.resolve_x_fe(None), ap.X_FE_EARTH)
        self.assertEqual(ap.iron_tag(None), "")
        self.assertEqual(ap.iron_tag(0.25), "_xfe025")
        with self.assertRaises(ValueError):
            ap.resolve_x_fe(0.9)

    def test_iron_tag_round_trips_through_file_names(self):
        tag = ap.regime_file_tag("mass_only", "n2", "earth", "mass", "mixing_ratio", 0.25)
        self.assertEqual(tag, "_massonly_n2_pmass_co2mix_xfe025")
        parsed = ap.parse_sweep_json_name(ap.sweep_json_name(1.0, file_tag=tag))
        self.assertAlmostEqual(parsed["x_fe"], 0.25)
        self.assertEqual(parsed["pressure_scaling"], "mass")
        plain = ap.parse_sweep_json_name(ap.sweep_json_name(
            1.0, run_mode="mass_only", atmos_type="n2", physics_mode="earth"))
        self.assertEqual(plain["x_fe"], ap.X_FE_EARTH)
        self.assertIn("_xfe045_", ap.grid_workdir_suffix(1.0, "1.0", "1.0", "n2", "earth", x_fe=0.45))

    @unittest.skipIf(mh is None, "model_helpers needs exoplasim")
    def test_iron_rich_planet_is_smaller_with_less_mass_scaled_air(self):
        earth = mh.planet_bulk(1.0)
        rich = mh.planet_bulk(1.0, 0.45)
        self.assertLess(rich["radius"], earth["radius"])
        self.assertGreater(rich["gravity"], earth["gravity"])
        self.assertEqual(mh.atmosphere_scale_factors(1.0, "mass")[0], 1.0)
        # Mantle loss outweighs the smaller radius: less pressure.
        self.assertLess(mh.atmosphere_scale_factors(1.0, "mass", 0.45)[0], 1.0)
        self.assertEqual(mh.atmosphere_scale_factors(1.0, "fixed", 0.45)[0], 1.0)


class TestStarlight(unittest.TestCase):
    @unittest.skipIf(mh is None, "model_helpers needs ExoPlaSim deps")
    def test_one_solar_mass_is_present_day_sun(self):
        startemp, flux = mh.stellar_mass_to_temp_flux(1.0, 1.0)
        self.assertEqual(startemp, 5772.0)
        self.assertAlmostEqual(flux, 1361.0, delta=2.0)


class TestHeldGasPressureSweep(unittest.TestCase):
    def test_held_gases_keep_partial_pressure(self):
        held = ap.gas_overrides(pco2_mbar=0.36, po2_mbar=209.46)
        for p in (0.5, 1.0, 9.0):
            gases = runner.pressure_overrides("n2", p, held)
            self.assertAlmostEqual(ap.total_pressure_bar(gases), p, places=12)
            self.assertAlmostEqual(gases["pCO2"], 0.36e-3, places=15)
            self.assertAlmostEqual(gases["pO2"], 0.20946, places=12)

    def test_no_held_gases_keeps_mixing_ratios(self):
        gases = runner.pressure_overrides("n2", 3.0)
        self.assertAlmostEqual(ap.co2_ppmv_from_params(gases),
                               ap.co2_ppmv_from_params(ap.EARTHLIKE_GASES), places=9)

    def test_held_gases_cannot_exceed_target(self):
        with self.assertRaises(ValueError):
            runner.pressure_overrides("n2", 0.1, ap.gas_overrides(po2_mbar=209.46))

    def test_held_gases_in_workdir_name(self):
        held = ap.gas_overrides(pco2_mbar=0.36)
        self.assertIn("_pco2_0p36mbar",
                      runner.workdir_suffix("n2", 1.0, 1.0, 1.0, "earth", 3.0, None, held))
        self.assertNotIn("pco2", runner.workdir_suffix("n2", 1.0, 1.0, 1.0, "earth", 3.0))


class TestMassPressureSweep(unittest.TestCase):
    @unittest.skipIf(mh is None, "model_helpers needs ExoPlaSim deps")
    def test_pressure_inverts_to_mass(self):
        import run_mass_pressure_sweep as mps
        earth_p = mps.surface_pressure_bar(1.0, "n2", "mixing_ratio", None)
        self.assertAlmostEqual(mps.mass_for_pressure(earth_p), 1.0, places=4)
        for p in (0.5, 3.0, 9.0):
            mass = mps.mass_for_pressure(p)
            self.assertAlmostEqual(
                mps.surface_pressure_bar(mass, "n2", "mixing_ratio", None), p, places=4)
        self.assertGreater(mps.mass_for_pressure(3.0), mps.mass_for_pressure(1.0))

    @unittest.skipIf(mh is None, "model_helpers needs ExoPlaSim deps")
    def test_points_carry_their_planet(self):
        import run_mass_pressure_sweep as mps
        point = mps.plan_points([3.0], "n2", "mixing_ratio", None)[0]
        bulk = mh.planet_bulk(point["mass"])
        self.assertAlmostEqual(point["radius_rearth"], bulk["radius"])
        self.assertAlmostEqual(point["p_actual_bar"], 3.0, places=3)
        self.assertIn("radius extrapolated", mps.point_warnings(point))
        suffix = mps.workdir_suffix("n2", "earth", point, "mixing_ratio", None)
        self.assertIn("_pmass_co2mix", suffix)
        self.assertTrue(suffix.endswith("_P3"))

    @unittest.skipIf(mh is None, "model_helpers needs ExoPlaSim deps")
    def test_gas_overrides_hold_under_partial_pressure(self):
        import run_mass_pressure_sweep as mps
        overrides = mps.gas_overrides(pco2_mbar=40.0, po2_mbar=20.0)
        self.assertEqual(overrides, {"pCO2": 0.04, "pO2": 0.02})
        self.assertIsNone(mps.gas_overrides())
        self.assertEqual(mps.gas_tag(overrides), "_pco2_40mbar_po2_20mbar")
        self.assertEqual(mps.gas_tag(mps.gas_overrides(pco2_mbar=0.36)), "_pco2_0p36mbar")
        self.assertEqual(mps.gas_tag(None), "")
        mass = mps.mass_for_pressure(5.0, "n2", "partial_pressure", None, overrides)
        params, _ = mh.base_atmosphere(mass, "n2", overrides, "mass", "partial_pressure", None)
        self.assertAlmostEqual(params["pCO2"], 0.04, places=12)
        self.assertAlmostEqual(params["pO2"], 0.02, places=12)
        self.assertAlmostEqual(ap.total_pressure_bar(params), 5.0, places=4)
        point = {"mass": mass, "p_target_bar": 5.0}
        self.assertIn("_pmass_co2pp_pco2_40mbar_po2_20mbar",
                      mps.workdir_suffix("n2", "earth", point, "partial_pressure", None, overrides))


class TestExtendRuns(unittest.TestCase):
    def test_extend_finds_restarts_and_names_output(self):
        import contextlib
        import io
        import run_mass_pressure_sweep as mps
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "sweep.json")
            with open(source, "w") as handle:
                json.dump({"years": 100, "records": [
                    {"p_target_bar": 1.0, "gpp": 1e-8},
                    {"p_target_bar": 3.0, "gpp": None},
                ]}, handle)
            args = mps.parse_args(["--pressures", "1,3,5", "--years", "100", "--extend",
                                   "--output", source, "--restart-dir", tmp])
            self.assertEqual(args.output, os.path.join(tmp, "sweep_200yr.json"))
            self.assertEqual(args.start_year, 100)
            point = mps.plan_points([1.0], "n2", "mixing_ratio", None)[0]
            base = mps.workdir_suffix("n2", "earth", point, "mixing_ratio", None)
            restart = mps.restart_file(args, base)
            self.assertTrue(restart.endswith(f"custom_earthlike_model{base}/MOST_REST.00099"))
            os.makedirs(os.path.dirname(restart))
            open(restart, "w").close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                mps.main(["--pressures", "1,3,5", "--years", "100", "--extend",
                          "--output", source, "--restart-dir", tmp, "--dry-run"])
            log = out.getvalue()
            self.assertIn(f"P=1: {restart}", log)
            self.assertIn("P=3: no finished run", log)
            self.assertIn("P=5: no finished run", log)

    def test_restart_timestep_reads_old_namelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "plasim_namelist"), "w") as handle:
                handle.write(" &plasim_nl\n MPSTEP  =  5.0\n NSTPW = 1440\n /\n")
            self.assertEqual(mh.restart_timestep(os.path.join(tmp, "MOST_REST.00099")), 5.0)

    def test_history_joins_extended_folder(self):
        import yearly_history as yh
        base = "custom_earthlike_model_diag_n2_earth_pmass_co2mix_m1_P1"
        self.assertEqual(yh.run_name(base + "_y100"), base)
        self.assertEqual(yh.sort_key(base + "_y100"), yh.sort_key(base))
        self.assertEqual(yh.run_label(base + "_y100"), yh.run_label(base))


if __name__ == "__main__":
    unittest.main(verbosity=2)
