# MuroorKit User Guide — مرور

Traffic-engineering calculation helpers built for the Saudi/Gulf context:
the problems standard HCM-style software does not cover — median U-turns,
mosque Friday peaks, Hajj crowds, pedestrians in extreme heat, wadi
floods, sandstorms, wedding-hall and university-gate peaks, and more.
MuroorKit is the traffic companion to
[CivilKit](https://github.com/JoJoTheUndead/civilkit).

> ⚠️ **Preliminary / educational estimates.** Every model in this package
> is a transparent screening calculation with stated assumptions, not a
> design standard. Verify with field data and the governing standards
> before making design decisions. See [Assumptions](#8-assumptions-and-calibration)
> and `ASSUMPTIONS.md` in the repository root.

**Contents**

1. [Install](#1-install)
2. [Quick start (Python)](#2-quick-start-python)
3. [Command-line interface](#3-command-line-interface)
4. [Conventions: units, return values, errors](#4-conventions-units-return-values-errors)
5. [The gap modules in depth](#5-the-gap-modules-in-depth)
6. [Worked end-to-end scenarios](#6-worked-end-to-end-scenarios)
7. [Module catalogue summary](#7-module-catalogue-summary)
8. [Assumptions and calibration](#8-assumptions-and-calibration)
9. [Troubleshooting](#9-troubleshooting)
10. [دليل عربي مختصر](#10-دليل-عربي-مختصر)

---

## 1. Install

MuroorKit is currently **local-only** (not published to PyPI). From the
repository root — the folder containing `pyproject.toml`:

```bash
pip install .
```

For development, so edits to the source take effect without reinstalling:

```bash
pip install -e .
```

Requirements, from `pyproject.toml`:

| Item | Value |
|---|---|
| Python | `>= 3.9` |
| Runtime dependencies | none declared — the core package is pure standard library |
| Build backend | `setuptools >= 61` |
| Console script | `muroorkit` (installed by pip, entry point `muroorkit.cli:main`) |
| Version | `0.2.0` (`muroorkit.__version__`) |
| License | MIT |

One optional extra exists in practice: the HTML-report/sensitivity-chart
helpers in `muroorkit.report` can use `matplotlib` if it is installed;
nothing else needs it.

**No install at all?** The demo script adds the repository root to
`sys.path` itself, so this works straight from a checkout:

```bash
python examples/full_demo.py
```

For your own scripts without installing, run them from the repository
root (so `muroorkit/` is importable) or set `PYTHONPATH` to the
repository root.

Verify the install:

```bash
python -c "import muroorkit; print(muroorkit.__version__)"
muroorkit --help
```

---

## 2. Quick start (Python)

Every module is imported through the package, so all of these work:

```python
import muroorkit
from muroorkit import uturn, mosque, hajj, pedestrian

print(muroorkit.__version__)                     # '0.2.0'
print(uturn.compare(main_flow=2400, left_flow=400))
print(mosque.friday_peak(capacity_worshippers=1000))
```

Output:

```python
{'signal': {'delay_s': 17.5, 'los': 'B'},
 'roundabout': {'delay_s': 70.2, 'los': 'E'},
 'median_uturn': {'delay_s': 7.2, 'los': 'A'},
 'recommended': 'median_uturn'}
{'cars': 341, 'parking_spaces_needed': 341,
 'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
```

(These two outputs, and the other headline examples marked ◆ below, are
the recorded outputs in `WORKED_EXAMPLES.md`.)

The full guided tour — one section per gap module, printing every
result — is:

```bash
python examples/full_demo.py
```

Other ready-made apps live in `examples/` (for example
`intersection_report.py`, `campus_gate_app.py`, `mosque_parking_app.py`,
plus many topic apps). They are illustrative scripts, not part of the
installed package.

---

## 3. Command-line interface

Installing the package provides a `muroorkit` command. It prints JSON
(UTF-8, indented), so it pipes cleanly into `jq`, a file, or another
script.

```bash
muroorkit uturn --main 2400 --left 400
muroorkit mosque --capacity 1000
muroorkit mosque --capacity 1000 --spaces 250
muroorkit gate --vehicles 2000 --gates 2
muroorkit --ar mosque --capacity 1000
```

### 3.1 Subcommands

| Subcommand | Required flags | Optional flags (default) | Calls |
|---|---|---|---|
| `uturn` | `--main`, `--left` (veh/h) | — | `uturn.compare(main, left)` |
| `mosque` | `--capacity` (worshippers) | `--spaces` (none) | `mosque.friday_peak(capacity)`, plus `mosque.parking_shortfall(capacity, spaces)` merged in when `--spaces` is given |
| `gate` | `--vehicles` | `--gates` (2) | `demand.gate_bottleneck(vehicles, gates)` |
| `gate-sim` | `--vehicles` | — | `simulate.gate_scenarios(vehicles)` (seeded simulation) |
| `signal` | `--green` (s), `--volume` (veh/h) | `--cycle` (90 s), `--lanes` (1) | `signals.total_delay(cycle, green, volume, lanes=lanes)` |
| `roundabout` | `--entry`, `--circulating` (veh/h) | — | `roundabout.entry_delay(entry, circulating)` |
| `warrant` | `--major`, `--minor` (veh/h) | — | `warrants.warrant1(major, minor)` |
| `incident` | `--demand`, `--capacity` (veh/h) | `--hours` (1) | `incidents.bottleneck_delay(demand, capacity, hours)` |
| `park-ride` | `--riders` (daily) | — | `saudi.park_and_ride(riders)` |
| `event` | `--attendance` | — | `saudi.event_traffic(attendance)` |

### 3.2 Arabic labels: `--ar`

`--ar` is a **global** flag and must come *before* the subcommand:

```bash
muroorkit --ar mosque --capacity 1000     # correct
muroorkit mosque --capacity 1000 --ar     # error: unrecognized argument
```

It prints the Arabic heading `نتائج مروركيت (تقدير أولي):`
("MuroorKit results (preliminary estimate):") before the JSON. The JSON
keys themselves stay in English, so scripts parsing the output are
unaffected apart from that first line — drop `--ar` when piping to a
JSON parser.

### 3.3 Example session

```bash
$ muroorkit uturn --main 2400 --left 400
{
  "signal": {"delay_s": 17.5, "los": "B"},
  "roundabout": {"delay_s": 70.2, "los": "E"},
  "median_uturn": {"delay_s": 7.2, "los": "A"},
  "recommended": "median_uturn"
}

$ muroorkit mosque --capacity 1000 --spaces 250
{
  "cars": 341,
  "parking_spaces_needed": 341,
  "arrival_rate_veh_h": 682,
  "departure_rate_veh_h": 1364,
  "needed": 341,
  "provided": 250,
  "shortfall": 91,
  "spillover_street_spaces": 91
}
```

---

## 4. Conventions: units, return values, errors

- **Units are in the parameter names.** `_veh_h` = vehicles/hour,
  `_s` = seconds, `_min` = minutes, `_m` = metres, `_kmh` = km/h,
  `_c` = °C, `_pct` = percent (0–100, not a fraction), shares such as
  `car_share=0.75` *are* fractions (0–1).
- **Most functions return a plain `dict`** with self-describing keys,
  ready for `json.dumps`. A few return a single number (e.g.
  `hajj.clearance_time` → minutes, `desert.passing_sight_distance` →
  metres) or a letter grade (`flow.los_signalized`, `hajj.pedestrian_los`).
- **Rounding is per-function.** Screening outputs are usually rounded
  to whole vehicles/seconds; some raw floats pass through unrounded
  (e.g. `hajj.clearance_time(100000, 20)` → `83.33333333333333`).
  Round at display time if you need tidy output.
- **Unstable queues are reported, not hidden.** Queue-style functions
  either return `{"stable": False, ...}` with the extra capacity needed
  (school, drive-thru, border, EV), or raise `ValueError` where the
  maths has no finite answer: `flow.queue_mm1` raises when
  arrival ≥ service, and `flow.webster_cycle` raises when the sum of
  flow ratios is ≥ 1 (oversaturated). Catch `ValueError` if you sweep
  inputs programmatically.
- **Defaults are assumptions, not standards.** Almost every default
  (car share, occupancy, windows, capacities) is a keyword argument —
  override it with your field value. Section 8 lists them.

---

## 5. The gap modules in depth

The "gap" modules are the original reason MuroorKit exists: Saudi/Gulf
traffic problems with no ITE trip rate and no HCM procedure. Each
subsection gives the question the module answers, its functions, and a
worked example. ◆ marks outputs recorded in `WORKED_EXAMPLES.md`;
other outputs follow directly from the formulas in the source.

### 5.1 `muroorkit.uturn` — median U-turn (MUT) intersections

Saudi arterials rely on median U-turns instead of direct left turns;
HCM tools do not design them. This module screens delay, offset,
weaving and storage.

| Function | Answers |
|---|---|
| `compare(main_flow, left_flow, cycle_s=90, lanes=3)` | Signal vs roundabout vs MUT delay (s/veh) + LOS + recommendation |
| `mut_delay(main_flow, uturn_flow, offset_m, speed_kmh=60)` | Extra travel time down-and-back + merge delay (merge capped at 60 s) |
| `recommended_offset(speed_kmh, weaving_lanes=1)` | Rule-of-thumb offset: `80 + 0.7·speed + 30·(weaving_lanes−1)` m |
| `weaving_length(flow_veh_h, speed_kmh)` | Weaving length screen (m) |
| `weaving_capacity(weaving_length_m, lanes=3, truck_pct=0)` | Weaving-segment capacity screen (pc/h), trucks via PCE 2.0 |
| `storage_length(queue_veh, truck_pct=0, veh_length_m=6.0)` | U-turn bay storage incl. 15 m taper |
| `design_check(main_flow, left_flow, offset_m, lanes=3, truck_pct=0)` | All of the above in one verdict dict |
| `sensitivity_table(main_flows, left_flow)` | Recommendation across main-flow levels |
| `breakeven_left_flow(main_flow)` | Left flow where MUT stops beating the signal (`None` if never in range) |

◆ Worked example — 2,400 veh/h main road, 400 veh/h left-turn demand:

```python
>>> from muroorkit import uturn
>>> uturn.compare(2400, 400)
{'signal': {'delay_s': 17.5, 'los': 'B'}, 'roundabout': {'delay_s': 70.2, 'los': 'E'},
 'median_uturn': {'delay_s': 7.2, 'los': 'A'}, 'recommended': 'median_uturn'}
>>> uturn.recommended_offset(60)
122
>>> uturn.design_check(2400, 400, offset_m=150)
{'weaving_length_needed_m': 120, 'weaving_capacity_pc_h': 3825, 'demand_pc_h': 2800,
 'storage_needed_m': 45, 'offset_ok': True, 'capacity_ok': True,
 'delay': {'extra_travel_s': 18.0, 'merge_delay_s': 6.0, 'total_delay_s': 24.0}}
```

Reading it: at this volume the roundabout model degrades fast
(LOS E), the signal is acceptable (B), and the MUT wins (A) — *provided*
the offset (150 m ≥ 122 m recommended) and weaving capacity
(3,825 ≥ 2,800 pc/h) check out, which `design_check` confirms, with
45 m of U-turn storage. Note the two delay figures measure different
things: `compare` reports a network-average-style delay per vehicle,
while `design_check["delay"]` is the U-turn movement's own extra
travel + merge time (24 s). Use `sensitivity_table` /
`breakeven_left_flow` before generalising the recommendation to other
volumes.

### 5.2 `muroorkit.mosque` — Friday / prayer-time peaks

No ITE rate exists for mosques, so this is a transparent
assumption-based model: `cars = worshippers × car_share / occupancy`,
arriving over 30 min and departing over 15 min on Friday (defaults:
`car_share=0.75`, `occupancy=2.2`).

| Function | Answers |
|---|---|
| `friday_peak(capacity, car_share=0.75, occupancy=2.2, arrival_window_min=30)` | Cars, spaces needed, arrival/departure rates |
| `parking_shortfall(capacity, provided_spaces, **kw)` | Shortfall = spillover onto surrounding streets |
| `prayer_pulse(capacity, prayers=5, daily_share=0.35)` | Cars per daily prayer (smaller, repeated pulses) |
| `ramadan_iftar_peak(capacity, sunset_window_min=20)` | Iftar surge: arrivals compressed before Maghrib |
| `turnover_parking(capacity, provided_spaces, turnover=1.0)` | Effective supply if spaces turn over between prayers |
| `shared_with_retail(mosque_spaces, retail_spaces, retail_friday_factor=0.6)` | Shared-parking saving vs separate provision |
| `ped_crossing_surge(capacity, crossing_width_m=4, window_min=10)` | Pedestrian flow/LOS/clearance as worshippers leave |

◆ Worked example — 1,000-worshipper mosque:

```python
>>> from muroorkit import mosque
>>> mosque.friday_peak(1000)
{'cars': 341, 'parking_spaces_needed': 341,
 'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
>>> mosque.parking_shortfall(1000, provided_spaces=250)
{'needed': 341, 'provided': 250, 'shortfall': 91, 'spillover_street_spaces': 91}
>>> mosque.prayer_pulse(1000)
{'daily_prayer_cars_each': 119, 'pulses_per_day': 5}
>>> mosque.ramadan_iftar_peak(1000)
{'cars': 341, 'parking_spaces_needed': 341, 'arrival_rate_veh_h': 1023,
 'departure_rate_veh_h': 1364,
 'note': 'Iftar surge: arrivals compressed before Maghrib'}
```

Reading it: the design event is the **departure** — 1,364 veh/h leaving
in ~15 min, double the arrival rate — so exit capacity and the
pedestrian crossing surge usually govern, not the car-park size alone.
With 250 spaces, expect ~91 cars spilling onto nearby streets. The
single most sensitive inputs are `car_share` and `occupancy`: a
walkable neighbourhood mosque and a highway mosque with the same
capacity need very different parking. Measure them; don't trust 0.75/2.2.

### 5.3 `muroorkit.hajj` — Hajj/Umrah crowds and pilgrim buses

Fruin/Weidmann pedestrian models plus bus-fleet arithmetic for mass
movements.

| Function | Answers |
|---|---|
| `pedestrian_los(flow_ped_min_m)` | LOS A–F by unit flow (A ≤16 … E ≤75 ped/min/m) |
| `density_los(density_ped_m2)` | LOS A–F by density (A ≤0.3 … E ≤2.0 ped/m²) |
| `fruin_speed(density_ped_m2, free_speed=1.34)` | Weidmann speed–density, jam density 5.4 ped/m² |
| `fruin_flow(density_ped_m2)` | Unit flow = density × speed × 60 (ped/min/m) |
| `bottleneck_capacity(width_m, unit_flow=75)` | ped/min through a bottleneck |
| `clearance_time(people, width_m, unit_flow=60)` | Minutes to clear a crowd through a width |
| `counterflow_capacity(width_m, opposing_share=0.3)` | Two-way flow capacity penalty |
| `bus_fleet(pilgrims, bus_capacity=50, cycle_min=90, window_min=360)` | Buses needed + total trips |
| `convoy_headway(buses, window_min)` | Seconds between buses |

◆ Worked example — clearing 100,000 people through a 20 m bottleneck:

```python
>>> from muroorkit import hajj
>>> hajj.clearance_time(100000, 20)
83.33333333333333          # minutes, at the default 60 ped/min/m
>>> hajj.pedestrian_los(40)
'D'
>>> hajj.bus_fleet(12345)
{'buses_needed': 62, 'trips_total': 247}
```

Note the two unit-flow defaults differ on purpose: `bottleneck_capacity`
uses the Fruin maximum (~75 ped/min/m), while `clearance_time` defaults
to a more sustainable 60. For safety-critical crowd work these are
screening numbers only — real planning needs observed densities,
counterflow, and the responsible authorities' standards.

### 5.4 `muroorkit.pedestrian` — walking and crossing in extreme heat

Heat changes pedestrian behaviour: slower effective crossing, short
tolerable waits, and footbridges people won't climb to.

| Function | Answers |
|---|---|
| `crossing_time(width_m, walk_speed=1.2, temp_c=25)` | Heat-adjusted crossing time (s); speed floor 0.6 m/s |
| `heat_exposure(wait_s, temp_c, shaded=False)` | Exposure index + risk for waiting at a crossing |
| `footbridge_usage(detour_m, temp_c=40, escalator=False)` | Rough % who use the bridge vs crossing at grade |
| `wbgt(temp_c, humidity_pct, solar=True)` | Simplified outdoor WBGT (Stull wet-bulb approx.) |
| `heat_walk_limit(temp_c, humidity_pct, shaded=False)` | Max comfortable walk minutes by WBGT band |

◆ Worked example — 46 °C, 25% RH:

```python
>>> from muroorkit import pedestrian
>>> pedestrian.heat_walk_limit(46, 25)
{'wbgt_c': 35.5, 'max_walk_min': 5, 'risk': 'extreme'}
>>> round(pedestrian.crossing_time(24, temp_c=46), 1)
21.4                        # seconds for a 24 m crossing
>>> pedestrian.footbridge_usage(80, temp_c=46, escalator=True)
53                          # % expected to use the bridge
```

Reading it: at WBGT 35.5 °C the model allows ~5 minutes of walking —
so a metro station 800 m away is effectively *not* walkable at midday
in summer, whatever the map says. Shade (`shaded=True`), shorter
signal waits, and escalators move these numbers materially; long
detours to a footbridge kill usage even with an escalator.

### 5.5 `muroorkit.school` — drop-off queues and bus mode split

| Function | Answers |
|---|---|
| `dropoff_queue(students, car_share=0.8, window_min=30, bays=4, service_s=45)` | Cars, stability, average queue/wait — or bays needed |
| `mode_split_effect(students, bus_share, car_share=0.8)` | Cars before/after shifting students to buses |

Worked example — 800 students:

```python
>>> from muroorkit import school
>>> school.dropoff_queue(800, bays=12)
{'cars': 400, 'stable': True, 'avg_queue': 4.2, 'avg_wait_min': 0.3}
>>> school.dropoff_queue(800, bays=4)
{'cars': 400, 'stable': False, 'queue_growth_veh_h': 480, 'bays_needed': 10}
>>> school.mode_split_effect(800, bus_share=0.3)
{'cars_before': 400, 'cars_after': 250, 'cars_removed': 150}
```

Reading it: 400 cars in a 30-min window is 800 veh/h of arrivals;
4 bays at 45 s/car serve only 320 veh/h, so the queue grows without
bound (`stable: False`) — the fix is ~10+ bays, a longer/staggered
window, or mode shift. Moving 30% of students to buses removes
150 cars, which is often cheaper than building bays.

### 5.6 `muroorkit.environment` — wadi, sandstorm, heat, camels

| Function | Answers |
|---|---|
| `wadi_closure_risk(rainfall_mm_h, catchment_km2, channel_capacity_m3s)` | Rational-method runoff vs channel capacity → low / watch / close road |
| `sandstorm_safe_speed(visibility_m, reaction_s=2.5, friction=0.35)` | Speed whose stopping distance fits the visibility |
| `tire_blowout_risk(pavement_temp_c, speed_kmh, tire_age_years)` | Heat/speed/age risk score |
| `camel_crossing_spacing(herd_crossings_per_year, aadt, fencing=False)` | Exposure index → signs vs fencing + crossings |

Worked examples:

```python
>>> from muroorkit import environment
>>> environment.wadi_closure_risk(20, 10, 20)
{'runoff_m3s': 33.3, 'risk': 'close road'}
>>> environment.sandstorm_safe_speed(100)
68                          # km/h at 100 m visibility
>>> environment.tire_blowout_risk(70, 130, 5)
{'score': 103, 'risk': 'high'}
>>> environment.camel_crossing_spacing(20, 20000)
{'exposure_index': 400.0, 'recommendation': 'fence + crossings every 5 km'}
```

These are screening triggers ("close / watch / sign / fence"), not
hydraulic or vehicle-dynamics design. The wadi model is a rational-
method approximation (runoff coefficient 0.6); the sandstorm speed
solves `d = v·t + v²/(2·g·f)` for the visibility distance.

### 5.7 `muroorkit.demand` — localised demand peaks

The generators that actually break Saudi streets: wedding halls,
drive-thrus, campus gates, stadiums, borders, EV chargers, and parking
search. Queue-based functions return `stable: False` plus the capacity
needed when demand exceeds service.

| Function | Answers |
|---|---|
| `wedding_peak(guests, car_share=0.85, occupancy=2.5, exit_window_min=45)` | Cars, parking, exit rate |
| `drivethru_queue(arrival_per_h, service_min=3)` | Average queue + storage, or spillback rate |
| `gate_bottleneck(vehicles, gates, service_s=6, window_min=60)` | Gate capacity vs demand, v/c, queue at end of window |
| `stadium_exit(attendance, car_share=0.6, occupancy=3, exits=4, exit_rate=900)` | Cars + clearance minutes |
| `border_queue(vehicles_per_h, booths, service_min=2)` | Wait, or booths needed |
| `ev_charging_wait(arrival_per_h, chargers, charge_min=30)` | Wait, or chargers needed |
| `parking_cruising(searching_cars, avg_search_min, speed_kmh=15)` | Wasted veh-km/h spent searching |
| `informal_stop_design(passengers_per_h, buses_per_h)` | Dwell + bay length for informal bus stops |

Worked examples:

```python
>>> from muroorkit import demand
>>> demand.gate_bottleneck(2000, gates=2)
{'capacity_veh_h': 1200, 'demand_veh_h': 2000, 'vc_ratio': 1.67, 'queue_at_end': 800}
>>> demand.gate_bottleneck(2000, gates=4)
{'capacity_veh_h': 2400, 'demand_veh_h': 2000, 'vc_ratio': 0.83, 'queue_at_end': 0}
>>> demand.wedding_peak(600)
{'cars': 204, 'parking_needed': 204, 'exit_rate_veh_h': 272}
>>> demand.stadium_exit(20000)
{'cars': 4000, 'clearance_min': 67}
>>> demand.drivethru_queue(12)
{'stable': True, 'avg_queue': 0.9, 'storage_needed_veh': 4}
```

Reading it: a university gate is a *service-rate* problem — 2 gates at
6 s/vehicle cap out at 1,200 veh/h, so 2,000 vehicles in the peak hour
leave an 800-vehicle queue; doubling the gates (or halving service
time with better credentials/ANPR) clears it. The same arithmetic
sizes border booths and EV chargers.

### 5.8 `muroorkit.safety` — Saher, tafheet, wrong-way, riders

Screening scores for locally specific safety problems. Scores are
relative indices for prioritisation, **not** crash predictions.

| Function | Answers |
|---|---|
| `camera_effect(speed_before, speed_after, crashes_before, crashes_after)` | Speed reduction + crash change % (before/after) |
| `tafheet_risk(lanes, straight_length_m, lighting, near_school=False)` | Drifting-hotspot score + countermeasures |
| `wrong_way_risk(ramp_angle_deg, signage, lighting)` | Wrong-way entry risk score |
| `hump_spacing(target_speed_kmh)` | Speed-hump spacing + emergency delay per hump |
| `delivery_rider_exposure(riders_per_h, lanes, speed_kmh)` | Rider exposure index |
| `emergency_corridor_delay(distance_km, signals, preemption=False)` | Ambulance travel time ± signal preemption |

Worked examples:

```python
>>> from muroorkit import safety
>>> safety.camera_effect(110, 95, 40, 28)
{'speed_reduction_kmh': 15, 'crash_change_pct': -30.0}
>>> safety.tafheet_risk(4, 1000, lighting=False, near_school=True)
{'score': 95, 'risk': 'high',
 'countermeasures': ['rumble strips', 'speed humps', 'camera', 'median barrier']}
>>> safety.delivery_rider_exposure(200, 4, 80)
{'exposure_index': 64.0, 'risk': 'moderate'}
```

### 5.9 `muroorkit.desert` — two-lane desert highway overtaking

| Function | Answers |
|---|---|
| `passing_sight_distance(speed_kmh, opposing_kmh=None)` | Simplified AASHTO-style passing sight distance (m) |
| `overtaking_risk(aadt, trucks_pct, speed_kmh)` | Risk score → markings/signs vs passing lanes |

```python
>>> from muroorkit import desert
>>> desert.passing_sight_distance(100)
544                         # metres
>>> desert.overtaking_risk(8000, 25, 110)
{'score': 98, 'risk': 'high', 'recommendation': 'passing lanes every 10-15 km'}
```

### 5.10 `muroorkit.flow` and `muroorkit.counts` — fundamentals

The shared building blocks the gap modules stand on.

`flow`: `flow_rate(k, v)` (q = k·v), `density(q, v)`,
`peak_hour_factor(V, V15)` = V/(4·V15), `los_signalized(delay_s)`
(HCM bands: A ≤10, B ≤20, C ≤35, D ≤55, E ≤80 s/veh),
`webster_cycle(lost_time_s, flow_ratios)`, `green_split(...)`,
`saturation_flow(lanes, ideal=1900, factors=())`,
`capacity(saturation, green_s, cycle_s)`, and
`queue_mm1(arrival_per_h, service_per_h)`.

`counts`: `summarize_15min(counts)` for one hour of 15-min field
counts, `expand_short_count(count, minutes, factor=1.0)`, and
`design_hour_volume(aadt, k=0.10, d=0.55)`.

```python
>>> from muroorkit import flow, counts
>>> flow.flow_rate(25, 80)
2000                        # veh/h
>>> round(flow.peak_hour_factor(2400, 700), 3)
0.857
>>> round(flow.webster_cycle(12, [0.30, 0.25]), 1)
51.1                        # seconds
>>> counts.summarize_15min([500, 650, 700, 550])
{'hourly_volume': 2400, 'peak_15min': 700, 'phf': 0.857}
>>> counts.design_hour_volume(30000)
{'dhv_total': 3000, 'dhv_directional': 1650}
```

---

## 6. Worked end-to-end scenarios

### 6.1 "Should this junction be a signal, roundabout, or median U-turn?"

```python
from muroorkit import uturn

for main in (1200, 2400, 3600):
    print(main, uturn.compare(main, left_flow=400))
print(uturn.design_check(2400, 400, offset_m=150))
print("breakeven left flow:", uturn.breakeven_left_flow(2400))
```

Use `compare` for the headline, `design_check` to confirm the MUT
geometry (offset, weaving capacity, storage) actually fits the site,
and the sensitivity/breakeven helpers to see how robust the answer is
to growth. If `offset_ok` or `capacity_ok` is `False`, the delay
advantage is not realisable as drawn.

### 6.2 "How much parking and exit capacity does this mosque need?"

```python
from muroorkit import mosque

cap, provided = 1000, 250
print(mosque.friday_peak(cap))                    # 341 cars, 1364 veh/h out
print(mosque.parking_shortfall(cap, provided))    # 91 spill onto streets
print(mosque.shared_with_retail(341, 200))        # can retail share?
print(mosque.ped_crossing_surge(cap))             # crossing after prayer
```

Then re-run with measured `car_share`/`occupancy` for the actual
neighbourhood — those two inputs dominate everything else.

### 6.3 "The campus gate queues every morning — gates, service, or demand?"

```python
from muroorkit import demand

for gates in (2, 3, 4):
    print(gates, demand.gate_bottleneck(2000, gates))
print(demand.gate_bottleneck(2000, 2, service_s=3))  # faster service instead
```

`gate_bottleneck` separates the three levers: number of gates, service
seconds per vehicle, and the arrival window. The CLI equivalent is
`muroorkit gate --vehicles 2000 --gates 2`, and `muroorkit gate-sim
--vehicles 2000` runs the seeded simulation version for comparison.

### 6.4 "Can people walk to the station at midday in August?"

```python
from muroorkit import pedestrian

print(pedestrian.heat_walk_limit(46, 25))               # 5 min, extreme
print(pedestrian.heat_walk_limit(46, 25, shaded=True))  # shade helps
print(pedestrian.heat_exposure(90, 46))                 # waiting to cross
```

Convert the walk limit to a catchment with a realistic walking speed
(~80 m/min) and compare against the station spacing before claiming a
walkable catchment on a plan.

---

## 7. Module catalogue summary

`muroorkit/__init__.py` exports **100 modules**. They fall into three
tiers. `MODULES.md` in the repository root is an auto-generated index
covering the first tier in more detail; treat this section as the map
and each module's docstrings as the territory.

### 7.1 Gap modules (the core — §5 above)

`uturn` · `mosque` · `hajj` · `pedestrian` · `school` · `environment` ·
`safety` · `demand` · `desert` · `flow` · `counts`

Plus their second-round companions: `uturn2`, `mosque2`, `hajj2`,
`heat2`, and Saudi-specific helpers in `saudi` (prayer signal plans,
metro park-and-ride, event traffic) and `cities_saudi`.

◆ Two `saudi` examples from `WORKED_EXAMPLES.md`: metro park-and-ride
for 10,000 daily riders → `{'spaces_needed': 2448, 'area_m2': 73427,
'levels_at_500_per_level': 5}`; event traffic for 20,000 attendance →
`{'cars': 3929, 'arrival_rate_veh_h': 2619, 'exit_rate_veh_h': 3929,
'parking_needed': 3929}`. CLI: `muroorkit park-ride --riders 10000`,
`muroorkit event --attendance 20000`.

### 7.2 Standard traffic-engineering modules

| Module | Purpose |
|---|---|
| `signals` | HCM-style uniform + incremental delay, yellow/all-red, ped green, cycle optimisation |
| `roundabout` | Gap-acceptance entry capacity/delay, two-way-stop critical gap |
| `warrants` | Signal-warrant screen (MUTCD Warrant 1, simplified), 85th-percentile speed, crash rates |
| `transit` | Bus capacity/headway/fleet/dwell, truck PCE, metro feeders |
| `simulate` / `simulation2` | Seeded discrete-event queue simulation (reproducible) |
| `planning` | Trip generation, gravity distribution, logit mode choice, induced demand |
| `incidents` | Incident / work-zone bottleneck delay (deterministic queueing) |
| `streets` | Road diet, heat walk catchment, shared parking, aquaplaning |
| `curb` | Curb capacity, loading bays, e-scooter heat range, metro feeders |
| `airport` / `aviation_landside` | Airport curb demand, parking duration mix, landside access |
| `geometry` | Highway geometric-design screening |
| `pavement` | Traffic loading for pavement-design screening |
| `emissions` | Traffic emissions & energy screening ◆ (CO₂/km at 30/63/120 km/h → `[195, 161, 201]`) |
| `freight` / `rail_freight` / `ports` / `water_transport` / `goods_movement` | Freight and intermodal corridor screening |
| `metro` | Metro capacity/access helpers |
| `access` / `landuse` / `urban_design` / `public_realm` | Accessibility, land-use and street-design screens |
| `resilience` / `risk` / `emergency_ops` | Closure impact, redundancy, detour capacity, emergency operations |
| `its` / `av` / `future_mobility` / `micromobility` | Detectors/control/probes, automated vehicles, e-scooters & bikes in heat |
| `economics` / `finance_transport` / `optimization` | Appraisal, finance and optimisation helpers |
| `network` / `bridges_traffic` / `tunnels` / `structures_traffic` | Network and structure-traffic screens |
| `parking_deep` | Deeper parking analysis |
| `io_counts` / `data_quality` / `validate` / `surveys` | Field-count CSV import (templates in `data_templates/`), data-quality and calibration helpers |
| `report` / `viz_data` | HTML report generation + sensitivity charts (matplotlib optional), visualisation data |
| `climate_roads` / `air_quality` / `noise` / `lighting` / `signage` | Climate and roadside-environment screens |

### 7.3 Thematic / sector modules

Screening helpers organised by traveller group, sector, or setting —
same conventions (dicts out, assumptions as keyword arguments):
`children_safety`, `elderly_access`, `disability_access`,
`night_transport`, `weekend_travel`, `behaviour`, `maintenance`,
`weather_ops`, `construction_traffic`, `heritage`, `tourism`,
`health_transport`, `education_transport`, `sports_events`,
`film_events`, `religious_travel`, `agriculture_transport`,
`mining_transport`, `defence_logistics`, `space_transport`,
`energy_transport`, `logistics_city`, `standards`, `ml_traffic`,
`gis_tools`, and the road-engineering set `materials_roads`,
`drainage_roads`, `earthworks`, `surveying_roads`, `geotech_roads`,
`hydraulics_roads`, `project_mgmt`.

> Honesty note: the further a module is from §5, the more it is a
> *screening sketch* — useful for structuring a question and getting
> an order of magnitude, not a substitute for the specialist standard
> in that field. Check the module docstring for its stated basis
> before quoting a number.

### 7.4 Finding a function

```python
import muroorkit
print(muroorkit.__all__)          # every exported module name
help(muroorkit.mosque)            # docstrings + signatures
```

There is no single flat function namespace: always call through the
module (`mosque.friday_peak(...)`), which keeps identically-named
helpers in different modules from colliding.

---

## 8. Assumptions and calibration

The full register is `ASSUMPTIONS.md`; the defaults that most affect
answers are:

| Area | Key default assumptions |
|---|---|
| Median U-turn | offset `80 + 0.7·speed` m; weaving-capacity screen; merge delay capped at 60 s; saturation 1,900 pc/h/lane |
| Mosque | car share 0.75, occupancy 2.2, Friday arrival window 30 min, departure 15 min; daily-prayer share 0.35 |
| Hajj crowds | Weidmann speed–density, jam density 5.4 ped/m², bottleneck 75 ped/min/m max (60 for clearance) |
| Heat pedestrian | WBGT via Stull wet-bulb approximation, globe temp ≈ air +8 °C in sun / +2 °C shade; walk limits by WBGT band (60/40/25/12/5 min) |
| School | car share 0.8, 1.6 students/car, 30-min window, 45 s service per car; bus capacity 45, 50-min route |
| Demand peaks | wedding car share 0.85 / occupancy 2.5; stadium 0.6 / 3.0; gate service 6 s/veh; drive-thru service 3 min |
| Environment | wadi runoff coefficient 0.6 (rational method); sandstorm friction 0.35, reaction 2.5 s |
| Prayer signals | extra ped green = capacity/100 s, capped at 30 s |
| Park-and-ride | occupancy 1.3, turnover 1.1, 30 m²/space incl. circulation |
| Events | car share 0.55, occupancy 2.8 |
| Signals | HCM uniform + incremental delay, saturation 1,900 pc/h/lane |
| Roundabout | gap-acceptance entry capacity, critical gap 6.5 s |
| Counts | design-hour K = 0.10, directional split D = 0.55 |
| Vertical city | **SPECULATIVE scenario only**, 2.5 trips/person/day |

**How to calibrate:** every default above is a keyword argument.
Replace it with a counted value (15-min counts via `muroorkit.counts`
or CSVs via `muroorkit.io_counts`, templates in `data_templates/`),
re-run, and report the assumption next to the result. A MuroorKit
number quoted without its car-share/occupancy/window assumptions is
not reproducible.

**What these models are not:** microscopic simulation, HCM-compliant
capacity analysis, crowd-safety certification, or hydraulic design.
They are for screening options, sizing first-pass provisions, teaching,
and deciding where real data collection is worth paying for.

---

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'muroorkit'` | Not installed and not running from the repo root. `pip install .` from the root, or run from the root / set `PYTHONPATH`. `examples/full_demo.py` handles this itself. |
| `muroorkit: command not found` | The console script installs with the package — `pip install .` first, and check the environment's `bin`/`Scripts` is on `PATH`. Fallback: `python -m muroorkit.cli …` runs the same CLI from an installed package or the repo root. |
| `error: unrecognized arguments: --ar` | `--ar` is global: put it before the subcommand (`muroorkit --ar mosque …`). |
| `ValueError: unstable queue` | `flow.queue_mm1` with arrival ≥ service: the queue has no steady state. Add capacity or use a `stable: False`-style function that reports the shortfall. |
| `ValueError: oversaturated: sum of flow ratios >= 1` | `flow.webster_cycle`: demand exceeds what any cycle can serve — add lanes/green or reduce demand; no cycle length fixes it. |
| Result is `{'stable': False, ...}` | Working as intended: demand exceeds service. The dict says how much extra capacity (bays/booths/chargers) is needed. |
| Numbers look too round / unrounded | Per-function rounding (§4). Round for display; don't round mid-calculation. |
| Answer changes a lot when I tweak a default | Expected — car share, occupancy and window length dominate the peak models. That sensitivity *is* the finding; measure those inputs. |

---

## 10. دليل عربي مختصر

**مروركيت (MuroorKit)** مجموعة أدوات حسابية لهندسة المرور مصممة للسياق
السعودي والخليجي: المشاكل التي لا تغطيها البرامج القياسية مثل
الدورانات الوسطية (U-turn)، وذروة صلاة الجمعة ومواقف المساجد، وحشود
الحج والعمرة، ومشي المشاة في الحر الشديد، وسيول الأودية، والعواصف
الرملية، وذروات قاعات الأفراح وبوابات الجامعات.

> ⚠️ جميع النتائج **تقديرات أولية تعليمية** بافتراضات معلنة، وليست
> بديلاً عن البيانات الميدانية أو المعايير المعتمدة في التصميم.

### التثبيت

من مجلد المشروع (حيث يوجد ملف `pyproject.toml`):

```bash
pip install .
```

يتطلب بايثون 3.9 أو أحدث، ولا يحتاج أي مكتبات خارجية. الحزمة حالياً
محلية فقط وغير منشورة على PyPI.

### البدء السريع

```python
from muroorkit import uturn, mosque

# مقارنة إشارة / دوّار / دوران وسطي: 2400 مركبة/ساعة رئيسي + 400 يسار
print(uturn.compare(main_flow=2400, left_flow=400))
# {'signal': {'delay_s': 17.5, 'los': 'B'},
#  'roundabout': {'delay_s': 70.2, 'los': 'E'},
#  'median_uturn': {'delay_s': 7.2, 'los': 'A'},
#  'recommended': 'median_uturn'}

# ذروة الجمعة لمسجد سعته 1000 مصلٍّ
print(mosque.friday_peak(capacity_worshippers=1000))
# {'cars': 341, 'parking_spaces_needed': 341,
#  'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
```

### سطر الأوامر

```bash
muroorkit uturn --main 2400 --left 400      # دوران وسطي
muroorkit mosque --capacity 1000            # ذروة مسجد
muroorkit mosque --capacity 1000 --spaces 250   # مع حساب نقص المواقف
muroorkit gate --vehicles 2000 --gates 2    # بوابة جامعة
muroorkit --ar mosque --capacity 1000       # عنوان عربي قبل النتائج
```

ملاحظة: خيار `--ar` يأتي **قبل** الأمر الفرعي دائماً. النتائج تخرج
بصيغة JSON بمفاتيح إنجليزية حتى يسهل تمريرها لبرامج أخرى.

### أهم الوحدات

| الوحدة | وظيفتها |
|---|---|
| `muroorkit.uturn` | الدوران الوسطي مقابل الإشارة والدوار: التأخير ومستوى الخدمة والإزاحة وطول النسج |
| `muroorkit.mosque` | ذروة الجمعة، نقص المواقف، نبضات الصلوات، زحمة إفطار رمضان |
| `muroorkit.hajj` | مستوى خدمة المشاة، زمن إخلاء الاختناقات، أسطول حافلات الحجاج |
| `muroorkit.pedestrian` | زمن العبور مع الحر، حد المشي الآمن (WBGT)، استخدام جسور المشاة |
| `muroorkit.school` | طوابير إنزال الطلاب وأثر نقلهم بالحافلات |
| `muroorkit.environment` | خطر إغلاق الأودية، سرعة آمنة في العواصف الرملية، انفجار الإطارات بالحر، معابر الإبل |
| `muroorkit.safety` | أثر كاميرات ساهر، نقاط التفحيط، الدخول عكس الاتجاه، عمال التوصيل |
| `muroorkit.demand` | قاعات الأفراح، الدرايف ثرو، بوابات الجامعات، خروج الملاعب، الحدود، شحن المركبات الكهربائية |
| `muroorkit.desert` | مسافة الرؤية للتجاوز ومخاطره في الطرق الصحراوية |
| `muroorkit.flow` / `counts` | أساسيات التدفق (q=k·v، معامل ساعة الذروة، توقيت وبستر) ومعالجة العدّات الميدانية |

### الافتراضات الأساسية

كل قيمة افتراضية قابلة للتغيير من الكود، ويجب معايرتها ببيانات
ميدانية: نسبة القادمين بالسيارة للمسجد 0.75 وإشغال السيارة 2.2،
وصول الجمعة خلال 30 دقيقة والمغادرة خلال 15 دقيقة، وإزاحة الدوران
الوسطي `80 + 0.7 × السرعة` متر، وكثافة ازدحام المشاة 5.4 شخص/م².
القائمة الكاملة في ملف `ASSUMPTIONS.md`.

### جولة كاملة

```bash
python examples/full_demo.py
```

يشغّل جولة على كل وحدات «الفجوة» ويطبع نتائجها، ويعمل مباشرة من
نسخة المشروع دون تثبيت.

---

*See also: `README.md` (overview), `README.ar.md` (Arabic overview),
`MODULES.md` (auto-generated module index), `ASSUMPTIONS.md`
(assumptions register), `WORKED_EXAMPLES.md` (recorded example outputs),
`examples/full_demo.py` (guided tour).*
