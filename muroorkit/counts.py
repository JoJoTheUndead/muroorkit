"""Turning-movement count processing (Arabic field-count friendly)."""
from .flow import peak_hour_factor
def summarize_15min(counts):
    """counts: list of 15-min totals for one hour."""
    total=sum(counts)
    return {"hourly_volume":total,"peak_15min":max(counts),
            "phf":round(peak_hour_factor(total,max(counts)),3)}
def expand_short_count(count, minutes, factor=1.0):
    return count*(60/minutes)*factor
def design_hour_volume(aadt, k=0.10, d=0.55):
    return {"dhv_total":round(aadt*k),"dhv_directional":round(aadt*k*d)}
