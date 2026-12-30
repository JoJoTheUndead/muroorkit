import pytest
from muroorkit import validate, uturn, mosque
def test_calibrate_roundtrip():
    cars=mosque.friday_peak(1000,car_share=0.75,occupancy=2.2)["cars"]
    assert validate.calibrate_car_share(cars,1000,2.2)==pytest.approx(0.75,abs=0.01)
def test_mape():
    assert validate.mean_absolute_pct_error([110,90],[100,100])==10.0
    with pytest.raises(ValueError): validate.mean_absolute_pct_error([1],[0])
def test_validation_errors():
    with pytest.raises(ValueError): validate.check_positive("x",-1)
    with pytest.raises(ValueError): validate.check_share("x",1.5)
def test_sensitivity_table():
    rows=uturn.sensitivity_table([800,1600,2400,3200],400)
    assert len(rows)==4
    assert rows[-1]["roundabout_delay"]>rows[0]["roundabout_delay"]
def test_breakeven():
    be=uturn.breakeven_left_flow(2400)
    assert be is None or 0<=be<=2000
