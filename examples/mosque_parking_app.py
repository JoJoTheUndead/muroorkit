"""App: Friday mosque parking report. Usage: python examples/mosque_parking_app.py [capacity] [spaces]"""
import sys
sys.path.insert(0,".")
from muroorkit import mosque
def main(cap=1000,spaces=200):
    peak=mosque.friday_peak(cap); short=mosque.parking_shortfall(cap,spaces)
    print(f"Mosque capacity {cap}: {peak['cars']} cars Friday peak")
    print(f"Parking needed {short['needed']}, provided {spaces}, shortfall {short['shortfall']}")
    print(f"Departure surge {peak['departure_rate_veh_h']} veh/h after prayer")
if __name__=="__main__":
    main(int(sys.argv[1]) if len(sys.argv)>1 else 1000,
         int(sys.argv[2]) if len(sys.argv)>2 else 200)
