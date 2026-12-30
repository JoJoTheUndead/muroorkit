"""Heat-adjusted pedestrian crossing + footbridge usage."""
def crossing_time(width_m, walk_speed=1.2, temp_c=25):
    """Heat slows effective willingness/speed; shade matters."""
    speed=walk_speed*(1-0.004*max(0,temp_c-30))
    return width_m/max(0.6,speed)
def heat_exposure(wait_s, temp_c, shaded=False):
    score=wait_s*max(0,temp_c-30)/10
    return {"exposure_index":round(score*(0.4 if shaded else 1.0),1),
            "risk":"high" if score>60 and not shaded else "moderate" if score>25 else "low"}
def footbridge_usage(detour_m, temp_c=40, escalator=False):
    """Rough % choosing bridge over jaywalking."""
    pct=85-detour_m*0.35-max(0,temp_c-30)*1.2+(15 if escalator else 0)
    return max(0,min(95,round(pct)))

def wbgt(temp_c, humidity_pct, solar=True):
    """Simplified outdoor WBGT estimate (Stull wet-bulb approx).
    WBGT=0.7Tw+0.2Tg+0.1T; Tg approx T+8 in sun, T+2 shade. Preliminary."""
    import math
    tw=temp_c*math.atan(0.151977*math.sqrt(humidity_pct+8.313659)) \
        +math.atan(temp_c+humidity_pct)-math.atan(humidity_pct-1.676331) \
        +0.00391838*humidity_pct**1.5*math.atan(0.023101*humidity_pct)-4.686035
    tg=temp_c+(8 if solar else 2)
    return round(0.7*tw+0.2*tg+0.1*temp_c,1)
def heat_walk_limit(temp_c, humidity_pct, shaded=False):
    """Max comfortable walk minutes by WBGT band (assumption register)."""
    w=wbgt(temp_c,humidity_pct,solar=not shaded)
    limit=60 if w<28 else 40 if w<30 else 25 if w<32 else 12 if w<34 else 5
    return {"wbgt_c":w,"max_walk_min":limit,
            "risk":"extreme" if w>=34 else "high" if w>=32 else "moderate" if w>=28 else "low"}
