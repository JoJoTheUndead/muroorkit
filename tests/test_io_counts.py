import pytest
from muroorkit import io_counts
CSV="time,cars_in,cars_out\n11:30,50,5\n11:45,120,8\n12:00,200,10\n12:15,150,40\n12:30,60,180\n"
def test_read():
    rows=io_counts.read_counts(CSV)
    assert len(rows)==5 and rows[2]["cars_in"]==200
def test_peak():
    r=io_counts.mosque_count_analysis(CSV)
    assert r["hourly_volume"]==530 and 0.25<=r["phf"]<=1
def test_short():
    with pytest.raises(ValueError): io_counts.peak_hour([{"x":1}],"x")
