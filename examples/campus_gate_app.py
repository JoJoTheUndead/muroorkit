"""App: how many university gates to keep 95th-percentile wait < 2 min?
Usage: python examples/campus_gate_app.py [vehicles_per_hour]"""
import sys
sys.path.insert(0,".")
from muroorkit.simulate import gate_scenarios
def main(vph=1800):
    print(f"Campus gate scenarios at {vph} veh/h, 6s service:")
    for r in gate_scenarios(vph):
        flag="OK " if r["p95_wait_s"]<120 else "   "
        print(f"{flag}gates={r['gates']} avg_wait={r['avg_wait_s']}s "
              f"p95={r['p95_wait_s']}s max_queue_system={r['max_in_system']}")
if __name__=="__main__":
    main(int(sys.argv[1]) if len(sys.argv)>1 else 1800)
