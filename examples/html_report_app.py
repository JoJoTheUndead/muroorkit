"""Demo app: intersection + mosque HTML report with sensitivity chart."""
from muroorkit import uturn, mosque, report
sections=[("Intersection comparison", uturn.compare(2400,400)),
          ("MUT design check", uturn.design_check(2400,400,150)),
          ("Mosque Friday peak", mosque.friday_peak(1000))]
print(report.write_report("muroorkit_report.html","MuroorKit demo report",sections))
print(report.sensitivity_chart("uturn_sensitivity.png",
                               [800,1400,2000,2600,3200],400))
