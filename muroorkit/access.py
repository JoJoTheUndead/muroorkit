"""Accessibility: jobs reachable, transit coverage, equity screen."""
def jobs_within(travel_times_min, jobs, threshold_min=45):
    return sum(j for t,j in zip(travel_times_min,jobs) if t<=threshold_min)
def coverage(population_by_zone, served_zones):
    total=sum(population_by_zone)
    served=sum(p for i,p in enumerate(population_by_zone) if i in served_zones)
    return {"served":served,"total":total,
            "coverage_pct":round(100*served/total,1) if total else 0}
def equity_gap(access_by_group):
    """Ratio worst/best group accessibility (1.0 = equal)."""
    vals=list(access_by_group.values())
    return {"ratio":round(min(vals)/max(vals),3) if vals and max(vals) else 0,
            "worst_group":min(access_by_group,key=access_by_group.get),
            "best_group":max(access_by_group,key=access_by_group.get)}
