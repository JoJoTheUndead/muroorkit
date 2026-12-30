"""Roundabout entry capacity via gap-acceptance (exponential model).
c = A*exp(-B*vc) HCM-style single-lane coefficients; preliminary."""
import math
def entry_capacity(circulating_flow, lanes=1):
    A,B=(1130,0.0010) if lanes==1 else (1130*lanes,0.0007)
    return round(A*math.exp(-B*circulating_flow))
def entry_delay(entry_flow, circulating_flow, lanes=1, T=0.25):
    cap=entry_capacity(circulating_flow,lanes)
    x=entry_flow/cap
    d=3600/cap+900*T*((x-1)+math.sqrt((x-1)**2+((3600/cap)*x)/(450*T)))
    from .flow import los_signalized
    return {"capacity":cap,"vc_ratio":round(x,3),"delay_s":round(d,1),
            "los":los_signalized(d),
            "queue_95_veh":round(900*T*((x-1)+math.sqrt((x-1)**2+((3600/cap)*x)/(150*T)))*(cap/3600),1)}
def critical_gap_capacity(conflicting_flow, critical_gap=6.5, followup=4.0):
    """TWSC potential capacity (HCM gap acceptance)."""
    vc=conflicting_flow
    if vc==0: return round(3600/followup)
    return round(vc*math.exp(-vc*critical_gap/3600)/(1-math.exp(-vc*followup/3600)))
