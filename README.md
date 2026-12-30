# MuroorKit 🚦 مرور

[![PyPI](https://img.shields.io/pypi/v/muroorkit.svg)](https://pypi.org/project/muroorkit/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![tests](https://github.com/JoJoTheUndead/muroorkit/actions/workflows/tests.yml/badge.svg)](https://github.com/JoJoTheUndead/muroorkit/actions/workflows/tests.yml)

Traffic-engineering calculation helpers built for the Saudi/Gulf context —
the problems HCM software does not cover. Companion to
[CivilKit](https://github.com/JoJoTheUndead/civilkit).

> ⚠️ Preliminary / educational estimates with stated assumptions.
> Verify with field data and governing standards before design decisions.

## Install
```bash
pip install muroorkit
```

## The gap modules
| Module | What it does |
|---|---|
| `muroorkit.uturn` | Median U-turn vs signal vs roundabout delay/LOS, offset + weaving |
| `muroorkit.mosque` | Friday-prayer peak cars, parking shortfall, prayer pulses, Ramadan iftar surge |
| `muroorkit.hajj` | Pedestrian LOS, bottleneck clearance, pilgrim bus fleet/convoys |
| `muroorkit.pedestrian` | Heat-adjusted crossing time, heat exposure, footbridge usage |
| `muroorkit.school` | Drop-off queues, bus mode-split effect |
| `muroorkit.environment` | Wadi flood closure risk, sandstorm safe speed, tire-blowout heat risk, camel crossings |
| `muroorkit.safety` | Saher camera effect, tafheet hotspots, wrong-way ramps, speed humps, delivery riders, emergency corridors |
| `muroorkit.demand` | Wedding-hall peaks, drive-thru spillback, university gates, stadium exit, border queues, EV charging, parking cruising |
| `muroorkit.flow` | q=k·v, PHF, LOS, Webster signal timing, saturation flow, M/M/1 queues |
| `muroorkit.counts` | 15-min count summaries, PHF, design-hour volume |
| `muroorkit.desert` | Passing sight distance, overtaking risk |

| `muroorkit.signals` | HCM delay, yellow/all-red, ped green, cycle optimizer |
| `muroorkit.roundabout` | Gap-acceptance entry capacity/delay, TWSC critical gap |
| `muroorkit.warrants` | Signal warrant screen, 85th-percentile speed, crash rates |
| `muroorkit.transit` | Bus capacity/headway/fleet/dwell, truck PCE |
| `muroorkit.simulate` | Seeded discrete-event queue simulator |
| `muroorkit.planning` | Gravity distribution, logit mode choice, induced demand |
| `muroorkit.incidents` | Incident/work-zone bottleneck delay |
| `muroorkit.streets` | Road diet, heat walk catchment, shared parking, aquaplaning |
| `muroorkit.curb` | Curb capacity, loading bays, e-scooter heat range, metro feeders |
| `muroorkit.airport` | Airport curb demand, parking duration mix |

## Apps (examples/)
- `examples/intersection_report.py` — signal vs roundabout vs U-turn report
- `examples/campus_gate_app.py` — gate scenarios with simulation
- `examples/mosque_parking_app.py` — Friday parking report

## Quick start
```python
from muroorkit import uturn, mosque
print(uturn.compare(main_flow=2400, left_flow=400))
print(mosque.friday_peak(capacity_worshippers=1000))
```
```bash
muroorkit uturn --main 2400 --left 400
muroorkit mosque --capacity 1000
muroorkit gate --vehicles 2000 --gates 2
```

## License
MIT
