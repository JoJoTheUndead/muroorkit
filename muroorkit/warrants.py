"""Signal warrant screening (MUTCD Warrant 1 simplified) + speed/crash studies."""
def warrant1(major_veh_h, minor_veh_h, lanes_major=2, lanes_minor=1, hours=8):
    """Simplified 8-hour warrant thresholds (70% values, preliminary screen)."""
    table={(1,1):(500,150),(2,1):(600,150),(2,2):(600,200),(3,1):(700,150)}
    maj,minor=table.get((lanes_major,lanes_minor),(600,150))
    met=major_veh_h>=maj and minor_veh_h>=minor
    return {"warrant_met":bool(met),"major_threshold":maj,"minor_threshold":minor,
            "note":"screen only - full MUTCD study required"}
def percentile_speed(speeds, pct=85):
    s=sorted(speeds); 
    if not s: raise ValueError("no speeds")
    k=(len(s)-1)*pct/100; f=int(k); c=min(f+1,len(s)-1)
    return round(s[f]+(s[c]-s[f])*(k-f),1)
def speed_study(speeds):
    import statistics
    return {"n":len(speeds),"mean":round(statistics.mean(speeds),1),
            "median":round(statistics.median(speeds),1),
            "p85":percentile_speed(speeds,85),
            "std":round(statistics.pstdev(speeds),1) if len(speeds)>1 else 0.0}
def crash_rate(crashes, aadt, years=1, length_km=None):
    """Per million entering vehicles (intersection) or per 100M veh-km."""
    if length_km:
        return round(crashes*1e8/(aadt*365*years*length_km),2)
    return round(crashes*1e6/(aadt*365*years),3)
def severity_index(fatal, injury, property_only):
    """EPDO-style weighted (fatal=12? use common 10/3/1 teaching weights)."""
    return fatal*10+injury*3+property_only
