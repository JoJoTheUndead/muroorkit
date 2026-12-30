"""Median U-turn (MUT) / protected U-turn intersection analysis.
The gap module: Saudi cities rely on MUTs, HCM tools do not design them.
Preliminary educational estimates only."""
import math
def mut_delay(main_flow, uturn_flow, offset_m, speed_kmh=60):
    """Extra travel time for U-turn movement + merge delay estimate (s)."""
    v=speed_kmh/3.6
    extra=2*offset_m/v  # go downstream and back
    merge=3600/max(1.0,(1800-main_flow/2)) if main_flow<3600 else 60.0
    return {"extra_travel_s":extra,"merge_delay_s":min(merge,60),
            "total_delay_s":extra+min(merge,60)}
def recommended_offset(speed_kmh, weaving_lanes=1):
    """Rule-of-thumb offset (m): longer for higher speed / more weaving."""
    return round(80+speed_kmh*0.7+(weaving_lanes-1)*30)
def weaving_length(flow_veh_h, speed_kmh):
    return round(30+flow_veh_h/40+speed_kmh*0.5)
def compare(main_flow, left_flow, cycle_s=90, lanes=3):
    """Compare signal vs roundabout vs MUT delay (s/veh), rough models."""
    from .flow import los_signalized
    sat=1900*lanes
    y=main_flow/sat+left_flow/sat
    signal=0.5*cycle_s*(1-0.45)**2/(1-min(0.95,y)*0.45) if y<1 else 120
    roundabout=8+ (main_flow+left_flow)/45  # degrades fast at high volume
    mut=mut_delay(main_flow,left_flow,recommended_offset(60))["total_delay_s"]*0.35
    out={}
    for name,d in [("signal",signal),("roundabout",roundabout),("median_uturn",mut)]:
        out[name]={"delay_s":round(d,1),"los":los_signalized(d)}
    out["recommended"]=min(out,key=lambda k:out[k]["delay_s"])
    return out

def sensitivity_table(main_flows, left_flow):
    """Delay/LOS/recommendation across main-flow levels."""
    rows=[]
    for mf in main_flows:
        r=compare(mf,left_flow)
        rows.append({"main_flow":mf,"recommended":r["recommended"],
                     "signal_delay":r["signal"]["delay_s"],
                     "roundabout_delay":r["roundabout"]["delay_s"],
                     "uturn_delay":r["median_uturn"]["delay_s"]})
    return rows
def breakeven_left_flow(main_flow, lo=0, hi=2000, tol=10):
    """Left flow where MUT stops beating signal (approx, if any)."""
    def diff(left):
        r=compare(main_flow,left)
        return r["median_uturn"]["delay_s"]-r["signal"]["delay_s"]
    if diff(lo)>=0: return lo
    if diff(hi)<=0: return None
    while hi-lo>tol:
        mid=(lo+hi)/2
        if diff(mid)<=0: lo=mid
        else: hi=mid
    return round((lo+hi)/2)

def weaving_capacity(weaving_length_m, lanes=3, truck_pct=0):
    """HCM-style weaving segment capacity screen (pc/h), preliminary.
    Longer weaving + more lanes raise capacity; trucks reduce it via PCE 2.0."""
    base=1500*lanes*(0.75+0.25*min(1.0,weaving_length_m/300))
    pce_factor=1/(1+truck_pct/100*(2.0-1))
    return round(base*pce_factor)
def storage_length(queue_veh, truck_pct=0, veh_length_m=6.0):
    """Storage bay length (m) for a U-turn queue incl. truck lengths + taper."""
    avg_len=veh_length_m*(1-truck_pct/100)+12*(truck_pct/100)
    return round(queue_veh*avg_len+15)  # +15 m taper/entry
def design_check(main_flow, left_flow, offset_m, lanes=3, truck_pct=0):
    """Full MUT design screen: weaving, storage, delay, verdict."""
    wl=weaving_length(main_flow,60)
    cap=weaving_capacity(wl,lanes,truck_pct)
    q95=max(1,round(left_flow/3600*45))  # ~45 s of arrivals
    return {"weaving_length_needed_m":wl,"weaving_capacity_pc_h":cap,
            "demand_pc_h":round((main_flow+left_flow)/(1-truck_pct/200)),
            "storage_needed_m":storage_length(q95,truck_pct),
            "offset_ok":offset_m>=recommended_offset(60),
            "capacity_ok":cap>=main_flow+left_flow,
            "delay":mut_delay(main_flow,left_flow,offset_m)}
