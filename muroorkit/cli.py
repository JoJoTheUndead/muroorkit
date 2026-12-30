import argparse, json
from . import uturn, mosque, demand, signals, roundabout, warrants, incidents, saudi
from .simulate import gate_scenarios
def main(argv=None):
    p=argparse.ArgumentParser(prog="muroorkit",
        description="Saudi/Gulf traffic engineering helpers")
    p.add_argument("--ar",action="store_true",help="Arabic labels / عناوين عربية")
    sub=p.add_subparsers(dest="cmd",required=True)
    u=sub.add_parser("uturn"); u.add_argument("--main",type=float,required=True)
    u.add_argument("--left",type=float,required=True)
    m=sub.add_parser("mosque"); m.add_argument("--capacity",type=int,required=True)
    m.add_argument("--spaces",type=int,default=None)
    g=sub.add_parser("gate"); g.add_argument("--vehicles",type=int,required=True)
    g.add_argument("--gates",type=int,default=2)
    gs=sub.add_parser("gate-sim"); gs.add_argument("--vehicles",type=int,required=True)
    s=sub.add_parser("signal"); s.add_argument("--cycle",type=float,default=90)
    s.add_argument("--green",type=float,required=True)
    s.add_argument("--volume",type=float,required=True)
    s.add_argument("--lanes",type=int,default=1)
    r=sub.add_parser("roundabout"); r.add_argument("--entry",type=float,required=True)
    r.add_argument("--circulating",type=float,required=True)
    w=sub.add_parser("warrant"); w.add_argument("--major",type=float,required=True)
    w.add_argument("--minor",type=float,required=True)
    i=sub.add_parser("incident"); i.add_argument("--demand",type=float,required=True)
    i.add_argument("--capacity",type=float,required=True)
    i.add_argument("--hours",type=float,default=1)
    pr=sub.add_parser("park-ride"); pr.add_argument("--riders",type=int,required=True)
    ev=sub.add_parser("event"); ev.add_argument("--attendance",type=int,required=True)
    a=p.parse_args(argv)
    if a.cmd=="uturn": out=uturn.compare(a.main,a.left)
    elif a.cmd=="mosque":
        out=mosque.friday_peak(a.capacity)
        if a.spaces is not None:
            out.update(mosque.parking_shortfall(a.capacity,a.spaces))
    elif a.cmd=="gate": out=demand.gate_bottleneck(a.vehicles,a.gates)
    elif a.cmd=="gate-sim": out=gate_scenarios(a.vehicles)
    elif a.cmd=="signal": out=signals.total_delay(a.cycle,a.green,a.volume,lanes=a.lanes)
    elif a.cmd=="roundabout": out=roundabout.entry_delay(a.entry,a.circulating)
    elif a.cmd=="warrant": out=warrants.warrant1(a.major,a.minor)
    elif a.cmd=="incident": out=incidents.bottleneck_delay(a.demand,a.capacity,a.hours)
    elif a.cmd=="park-ride": out=saudi.park_and_ride(a.riders)
    elif a.cmd=="event": out=saudi.event_traffic(a.attendance)
    if a.ar:
        print("نتائج مروركيت (تقدير أولي):")
    print(json.dumps(out,indent=2,ensure_ascii=False))
    return out
if __name__=="__main__": main()
