"""App: compare signal vs roundabout vs median U-turn, print a report.
Usage: python examples/intersection_report.py [main_flow] [left_flow]"""
import sys
sys.path.insert(0,".")
from muroorkit import uturn, signals, roundabout
def report(main=2400,left=400):
    r=uturn.compare(main,left)
    lines=[f"# Intersection options report",
           f"Main flow {main} veh/h, left/U-turn flow {left} veh/h","",
           "| Option | Delay (s/veh) | LOS |","|---|---|---|"]
    for name in ("signal","roundabout","median_uturn"):
        lines.append(f"| {name} | {r[name]['delay_s']} | {r[name]['los']} |")
    lines += ["",f"**Recommended: {r['recommended']}**",
              f"Suggested U-turn offset: {uturn.recommended_offset(60)} m, "
              f"weaving length: {uturn.weaving_length(main,60)} m",
              "","Preliminary educational estimate - verify with field data."]
    return "\n".join(lines)
if __name__=="__main__":
    main=int(sys.argv[1]) if len(sys.argv)>1 else 2400
    left=int(sys.argv[2]) if len(sys.argv)>2 else 400
    print(report(main,left))
