"""Tests for muroorkit.capstone: the integrated corridor study must
agree exactly with the component modules it chains (uturn, mosque,
signals, emissions, economics, report), stay JSON-serialisable, flag
honestly, and reject bad inputs."""
import json
import math
import random

import pytest

from muroorkit import capstone, economics, emissions, mosque, signals, uturn


@pytest.fixture(scope="module")
def study():
    return capstone.corridor_study()


# --- structure / defaults ---------------------------------------------
def test_default_study_structure(study):
    assert study["preliminary"] is True
    assert study["name"] == "Illustrative corridor"
    for key in ("inputs", "uturn", "mosque", "signal", "emissions",
                "economics", "recommendation", "assumptions"):
        assert key in study
    assert study["inputs"]["green_s"] == 40.5          # 45% of 90 s
    assert study["inputs"]["offset_m"] == uturn.recommended_offset(60)
    assert study["inputs"]["total_flow_veh_h"] == 2800
    assert len(study["assumptions"]) >= 5


def test_study_is_json_serialisable_and_deterministic(study):
    assert json.loads(json.dumps(study)) == study
    assert capstone.corridor_study() == study


# --- exact agreement with component modules ---------------------------
def test_uturn_section_matches_module(study):
    assert study["uturn"]["comparison"] == uturn.compare(2400, 400,
                                                         cycle_s=90, lanes=3)
    assert study["uturn"]["design_check"] == uturn.design_check(
        2400, 400, study["inputs"]["offset_m"], lanes=3, truck_pct=0)
    assert study["uturn"]["recommended"] == "median_uturn"
    assert study["uturn"]["delay_before_s_per_veh"] == 17.5
    assert study["uturn"]["delay_after_s_per_veh"] == 7.2
    assert study["uturn"]["delay_saved_s_per_veh"] == 10.3


def test_mosque_section_matches_module(study):
    m = study["mosque"]
    assert m["friday_peak"] == mosque.friday_peak(1000)
    assert m["parking"]["needed"] == 341
    assert m["parking"]["shortfall"] == 141
    assert m["pedestrian_surge"] == mosque.ped_crossing_surge(1000)
    # Friday stress: all 1364 departures/h join the 2400 main flow
    assert m["friday_main_flow_veh_h"] == 2400 + 1364
    assert m["friday_comparison"] == uturn.compare(3764, 400,
                                                   cycle_s=90, lanes=3)
    assert m["friday_recommended"] == "signal"   # peak flips the form


def test_signal_section_matches_module(study):
    s = study["signal"]
    assert s["main_approach"] == signals.total_delay(90, 40.5, 2400, lanes=3)
    assert s["main_approach"]["los"] == "C"
    assert s["friday_main_approach"] == signals.total_delay(
        90, 40.5, 3764, lanes=3)
    assert s["friday_main_approach"]["vc_ratio"] > 1
    assert s["yellow_interval_s"] == signals.yellow_interval(60)


def test_emissions_section_matches_module(study):
    e = study["emissions"]
    assert e["link_co2_kg_per_h"] == emissions.link_co2_kg_per_h(
        2800, 1.2, 60)
    assert e["idling_before_per_peak_h"] == emissions.idling_emissions(
        2800, 17.5)
    assert e["idling_after_per_peak_h"] == emissions.idling_emissions(
        2800, 7.2)
    saving = (e["idling_before_per_peak_h"]["co2_kg"]
              - e["idling_after_per_peak_h"]["co2_kg"])
    assert e["idling_co2_saving_kg_per_peak_h"] == pytest.approx(saving)
    # annualised over peak hours only: 16.7 kg/h x 6 h x 300 d
    assert e["annual_idling_co2_saving_tonnes"] == pytest.approx(
        saving * 6 * 300 / 1000)


def test_economics_section_matches_module(study):
    e = study["economics"]
    assert e["value_of_time"] == economics.value_of_time_savings(
        17.5, 7.2, 2800)
    assert e["carbon_value_sar_per_year"] == 0.0     # not monetised
    assert e["annual_benefit_sar"] == e["value_of_time"]["value_sar_per_year"]
    assert len(e["cashflows_sar"]) == 21             # year 0 + 20 years
    assert e["cashflows_sar"][0] == -2_000_000
    assert e["npv_sar"] == economics.npv(e["cashflows_sar"], 0.07)
    assert e["npv_cross_check_sar"] == e["npv_sar"]
    assert e["npv_sar"] == 2_371_090.28
    assert e["benefit_cost_ratio"] > 1
    assert e["viable"] is True
    # NPV > 0 exactly when BCR > 1 for the same streams
    assert (e["npv_sar"] > 0) == (e["benefit_cost_ratio"] > 1)


def test_carbon_price_flows_into_benefit_and_npv():
    priced = capstone.corridor_study(carbon_price_sar_per_tonne=100)
    base = capstone.corridor_study()
    tonnes = base["emissions"]["annual_idling_co2_saving_tonnes"]
    assert priced["economics"]["carbon_value_sar_per_year"] == \
        pytest.approx(tonnes * 100)
    assert priced["economics"]["annual_benefit_sar"] == pytest.approx(
        base["economics"]["annual_benefit_sar"] + tonnes * 100)
    assert priced["economics"]["npv_sar"] > base["economics"]["npv_sar"]


def test_zero_discount_rate_npv_is_undiscounted_sum():
    s = capstone.corridor_study(discount_rate=0.0)
    assert s["economics"]["npv_sar"] == pytest.approx(
        sum(s["economics"]["cashflows_sar"]))


# --- recommendation / flags -------------------------------------------
def test_default_flags(study):
    flags = " | ".join(study["recommendation"]["flags"])
    assert "parking shortfall of 141" in flags
    assert "flips the recommended junction form" in flags
    assert "near capacity" in flags
    assert "oversaturate" in flags
    assert study["recommendation"]["junction_form"] == "median_uturn"
    assert "median_uturn" in study["recommendation"]["headline"]


def test_no_mosque_no_mosque_flags():
    s = capstone.corridor_study(mosque_capacity_worshippers=0,
                                mosque_parking_spaces=0, main_flow_veh_h=800)
    assert s["mosque"]["friday_peak"]["cars"] == 0
    assert s["mosque"]["parking"]["shortfall"] == 0
    assert s["mosque"]["friday_main_flow_veh_h"] == 800
    assert not any("osque" in f for f in s["recommendation"]["flags"])


def test_huge_capex_is_not_viable_and_flagged():
    s = capstone.corridor_study(capital_cost_sar=10 ** 9)
    assert s["economics"]["viable"] is False
    assert s["economics"]["npv_sar"] < 0
    assert any("NPV is not positive" in f
               for f in s["recommendation"]["flags"])


def test_enough_parking_removes_shortfall_flag():
    s = capstone.corridor_study(mosque_parking_spaces=500)
    assert s["mosque"]["parking"]["shortfall"] == 0
    assert not any("shortfall" in f for f in s["recommendation"]["flags"])


# --- sensitivity --------------------------------------------------------
def test_sensitivity_rows_match_direct_studies():
    rows = capstone.corridor_sensitivity([800, 2400, 3600])
    assert [r["main_flow_veh_h"] for r in rows] == [800, 2400, 3600]
    for row in rows:
        direct = capstone.corridor_study(
            main_flow_veh_h=row["main_flow_veh_h"])
        assert row["recommended"] == direct["uturn"]["recommended"]
        assert row["npv_sar"] == direct["economics"]["npv_sar"]
        assert row["signal_los"] == direct["signal"]["main_approach"]["los"]
    assert rows[1]["viable"] is True
    assert rows[2]["delay_saved_s_per_veh"] == 0.0   # signal already best


def test_sensitivity_passes_kwargs_through():
    rows = capstone.corridor_sensitivity([2400], capital_cost_sar=10 ** 9)
    assert rows[0]["viable"] is False


def test_sensitivity_rejects_bad_input():
    with pytest.raises(ValueError):
        capstone.corridor_sensitivity([])
    with pytest.raises(TypeError):
        capstone.corridor_sensitivity(2400)
    with pytest.raises(TypeError):
        capstone.corridor_sensitivity("2400")


# --- HTML via report.py -------------------------------------------------
def test_html_report(study):
    page = capstone.corridor_study_html(study)
    assert page.startswith("<!DOCTYPE html>")
    for heading in ("Recommendation", "U-turn / junction comparison",
                    "Mosque Friday peak", "Signal delay", "Emissions",
                    "Economics (NPV appraisal)", "Assumptions"):
        assert heading in page
    assert "Illustrative corridor" in page
    assert "median_uturn" in page


def test_html_from_kwargs_and_title():
    page = capstone.corridor_study_html(main_flow_veh_h=800,
                                        title="My corridor")
    assert "<title>My corridor</title>" in page


def test_html_escapes_study_name():
    s = capstone.corridor_study(name="<script>alert(1)</script>")
    page = capstone.corridor_study_html(s)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_write_html(tmp_path, study):
    path = tmp_path / "capstone.html"
    assert capstone.write_corridor_study_html(str(path), study) == str(path)
    text = path.read_text(encoding="utf-8")
    assert text == capstone.corridor_study_html(study)


def test_sections_shape_and_validation(study):
    sections = capstone.capstone_sections(study)
    assert all(isinstance(h, str) and isinstance(d, dict)
               for h, d in sections)
    assert sections[0][0] == "Recommendation"
    assert "parking shortfall" in sections[0][1]["flags"]
    with pytest.raises(TypeError):
        capstone.capstone_sections([("x", {})])
    with pytest.raises(ValueError):
        capstone.capstone_sections({"inputs": {}})


def test_html_rejects_study_and_kwargs_together(study):
    with pytest.raises(ValueError):
        capstone.corridor_study_html(study, main_flow_veh_h=800)


def test_summary():
    s = capstone.capstone_summary()
    assert s["preliminary"] is True
    assert "uturn.compare" in s["combines"]
    assert "report.html_report" in s["combines"]
    assert set(s["functions"]) == set(capstone.__all__)


# --- validation ---------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    {"main_flow_veh_h": -1},
    {"left_flow_veh_h": -5},
    {"speed_kmh": 0},
    {"speed_kmh": 201},
    {"corridor_length_km": 0},
    {"cycle_s": 0},
    {"green_s": 90},                 # green must be < cycle
    {"green_s": 120},
    {"offset_m": 0},
    {"truck_pct": 101},
    {"mosque_capacity_worshippers": -1},
    {"mosque_parking_spaces": -1},
    {"car_share": 0},
    {"car_share": 1.5},
    {"occupancy": 0},
    {"capital_cost_sar": -1},
    {"annual_om_cost_sar": -1},
    {"discount_rate": -0.01},
    {"discount_rate": 1.5},
    {"hours_per_day": 25},
    {"days_per_year": 400},
    {"carbon_price_sar_per_tonne": -10},
    {"name": ""},
    {"name": "   "},
    {"vehicle": "hovercraft"},
])
def test_invalid_values_raise(kwargs):
    with pytest.raises((TypeError, ValueError)):
        capstone.corridor_study(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"main_flow_veh_h": "2400"},
    {"main_flow_veh_h": True},
    {"main_flow_veh_h": math.nan},
    {"main_flow_veh_h": math.inf},
    {"lanes": 2.5},
    {"lanes": True},
    {"years": 20.5},
    {"name": 42},
])
def test_invalid_types_raise(kwargs):
    with pytest.raises((TypeError, ValueError)):
        capstone.corridor_study(**kwargs)


def test_lanes_and_years_minimum():
    with pytest.raises(ValueError):
        capstone.corridor_study(lanes=0)
    with pytest.raises(ValueError):
        capstone.corridor_study(years=0)


# --- seeded fuzz invariants ---------------------------------------------
def test_fuzz_invariants():
    rng = random.Random(20261224)
    for _ in range(60):
        s = capstone.corridor_study(
            main_flow_veh_h=rng.uniform(0, 4000),
            left_flow_veh_h=rng.uniform(0, 1200),
            lanes=rng.randint(1, 5),
            speed_kmh=rng.uniform(20, 120),
            mosque_capacity_worshippers=rng.uniform(0, 3000),
            mosque_parking_spaces=rng.uniform(0, 800),
            capital_cost_sar=rng.uniform(0, 8_000_000),
            discount_rate=rng.uniform(0, 0.15),
            years=rng.randint(1, 40),
        )
        json.dumps(s)                                   # serialisable
        assert s["uturn"]["delay_saved_s_per_veh"] >= 0
        assert s["emissions"]["idling_co2_saving_kg_per_peak_h"] >= 0
        assert s["mosque"]["parking"]["shortfall"] >= 0
        assert s["mosque"]["friday_main_flow_veh_h"] >= \
            s["inputs"]["main_flow_veh_h"]
        e = s["economics"]
        assert e["npv_sar"] == e["npv_cross_check_sar"]
        assert e["viable"] == (e["npv_sar"] > 0)
        assert len(e["cashflows_sar"]) == e["years"] + 1
        assert s["recommendation"]["junction_form"] in (
            "signal", "roundabout", "median_uturn")
