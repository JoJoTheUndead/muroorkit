"""Import field-count CSVs (templates in data_templates/) and analyse."""
import csv, io
def read_counts(text):
    """Parse CSV text with a header; returns list of dicts, numeric coerced."""
    rows=[]
    for row in csv.DictReader(io.StringIO(text)):
        clean={}
        for k,v in row.items():
            if k is None: continue
            try: clean[k.strip()]=float(v)
            except (TypeError,ValueError): clean[k.strip()]=(v or "").strip()
        rows.append(clean)
    return rows
def peak_hour(rows, column):
    """Sliding 4x15-min peak hour from a count column."""
    vals=[r[column] for r in rows if isinstance(r.get(column),(int,float))]
    if len(vals)<4: raise ValueError("need at least 4 intervals")
    best=max(range(len(vals)-3),key=lambda i:sum(vals[i:i+4]))
    total=sum(vals[best:best+4]); peak15=max(vals[best:best+4])
    from .flow import peak_hour_factor
    return {"start_index":best,"hourly_volume":total,"peak_15min":peak15,
            "phf":round(peak_hour_factor(total,peak15),3)}
def mosque_count_analysis(text, capacity_column="cars_in"):
    rows=read_counts(text)
    return peak_hour(rows,capacity_column)
