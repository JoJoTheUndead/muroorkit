"""App: integrated corridor capstone study demo.

Chains uturn.compare/design_check + mosque Friday peak + signal delay
+ emissions + economics NPV into one report dict, prints the headline
findings and a main-flow sensitivity table, and writes the full study
as HTML via muroorkit.report.

Usage: python examples/capstone_app.py [output.html]

All scenario numbers are ILLUSTRATIVE inputs chosen to show the
arithmetic -- preliminary screening only, not a real corridor study.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from muroorkit.capstone import (
    capstone_summary,
    corridor_sensitivity,
    corridor_study,
    write_corridor_study_html,
)


def main():
    study = corridor_study(name="Illustrative corridor (capstone demo)")
    rec = study["recommendation"]
    print("== Corridor capstone study (preliminary, illustrative) ==")
    print(f"  {rec['headline']}")
    for flag in rec["flags"]:
        print(f"  ! {flag}")

    u = study["uturn"]
    print("\n== Junction comparison (uturn.compare) ==")
    for form in ("signal", "roundabout", "median_uturn"):
        d = u["comparison"][form]
        print(f"  {form:>13}: {d['delay_s']:>6} s/veh  LOS {d['los']}")
    print(f"  design check: weaving {u['design_check']['weaving_length_needed_m']} m, "
          f"capacity_ok={u['design_check']['capacity_ok']}, "
          f"offset_ok={u['design_check']['offset_ok']}")

    m = study["mosque"]
    print("\n== Mosque Friday peak ==")
    print(f"  cars {m['friday_peak']['cars']}, parking needed "
          f"{m['parking']['needed']} vs provided {m['parking']['provided']:g} "
          f"-> shortfall {m['parking']['shortfall']:g}")
    print(f"  Friday stress main flow {m['friday_main_flow_veh_h']:g} veh/h "
          f"-> recommended form {m['friday_recommended']}")

    s = study["signal"]["main_approach"]
    print("\n== Signalised main approach ==")
    print(f"  capacity {s['capacity']} veh/h, v/c {s['vc_ratio']}, "
          f"delay {s['delay_s']} s/veh, LOS {s['los']}")

    e = study["emissions"]
    print("\n== Emissions ==")
    print(f"  link CO2 {e['link_co2_kg_per_h']} kg/h; idling saving "
          f"{e['idling_co2_saving_kg_per_peak_h']} kg/peak-h "
          f"({e['annual_idling_co2_saving_tonnes']} t/yr)")

    ec = study["economics"]
    print("\n== Economics ==")
    print(f"  annual benefit {ec['annual_benefit_sar']:,.0f} SAR, "
          f"NPV {ec['npv_sar']:,.0f} SAR, BCR {ec['benefit_cost_ratio']}, "
          f"payback {ec['payback_years']} yr, viable={ec['viable']}")

    print("\n== Sensitivity to main flow ==")
    for row in corridor_sensitivity([800, 1600, 2400, 3200, 3600]):
        print(f"  main {row['main_flow_veh_h']:>6g} veh/h: "
              f"{row['recommended']:>13}, saved "
              f"{row['delay_saved_s_per_veh']:>5} s/veh, signal LOS "
              f"{row['signal_los']}, NPV {row['npv_sar']:>12,.0f} SAR")

    out = sys.argv[1] if len(sys.argv) > 1 else "capstone_report.html"
    print(f"\nHTML report: {write_corridor_study_html(out, study)}")
    print(f"Combines: {', '.join(capstone_summary()['combines'])}")


if __name__ == "__main__":
    main()
