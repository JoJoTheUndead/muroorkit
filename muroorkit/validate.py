"""Input validation + calibration helpers (field-data ready)."""
def check_positive(name,value):
    if value is None or value<0: raise ValueError(f"{name} must be >= 0")
    return value
def check_share(name,value):
    if not 0<=value<=1: raise ValueError(f"{name} must be between 0 and 1")
    return value
def calibrate_car_share(observed_cars, worshippers, occupancy=2.2):
    """Back out car share from a Friday field count."""
    if worshippers<=0: raise ValueError("worshippers must be > 0")
    return round(min(1.0,observed_cars*occupancy/worshippers),3)
def mean_absolute_pct_error(predicted, observed):
    pairs=[(p,o) for p,o in zip(predicted,observed) if o]
    if not pairs: raise ValueError("no observed values")
    return round(100*sum(abs(p-o)/o for p,o in pairs)/len(pairs),1)
def sensitivity(func, param_values):
    """Run func(v) for each v; returns list of (value,result)."""
    return [(v,func(v)) for v in param_values]
