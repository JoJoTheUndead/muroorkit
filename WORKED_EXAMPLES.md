# MuroorKit worked examples (generated from real runs)

## Intersection: signal vs roundabout vs median U-turn (2400+400 veh/h)
```
{'signal': {'delay_s': 17.5, 'los': 'B'}, 'roundabout': {'delay_s': 70.2, 'los': 'E'}, 'median_uturn': {'delay_s': 7.2, 'los': 'A'}, 'recommended': 'median_uturn'}
```

## MUT design check
```
{'weaving_length_needed_m': 120, 'weaving_capacity_pc_h': 3825, 'demand_pc_h': 2800, 'storage_needed_m': 45, 'offset_ok': True, 'capacity_ok': True, 'delay': {'extra_travel_s': 18.0, 'merge_delay_s': 6.0, 'total_delay_s': 24.0}}
```

## Mosque Friday peak, 1000 worshippers
```
{'cars': 341, 'parking_spaces_needed': 341, 'arrival_rate_veh_h': 682, 'departure_rate_veh_h': 1364}
```

## Metro park-and-ride, 10000 daily riders
```
{'spaces_needed': 2448, 'area_m2': 73427, 'levels_at_500_per_level': 5}
```

## Event traffic, 20000 attendance
```
{'cars': 3929, 'arrival_rate_veh_h': 2619, 'exit_rate_veh_h': 3929, 'parking_needed': 3929}
```

## CO2 per km at 30/63/120 km/h
```
[195, 161, 201]
```

## Hajj bottleneck clearance 100k people, 20 m
```
83.33333333333333
```

## Heat walk limit 46C 25% RH
```
{'wbgt_c': 35.5, 'max_walk_min': 5, 'risk': 'extreme'}
```
