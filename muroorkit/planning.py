"""Transport planning: trip generation, gravity distribution, logit mode choice.
Textbook four-step model pieces, student-readable."""
import math
def trip_generation(units, rate_per_unit):
    return round(units*rate_per_unit)
def gravity_distribution(productions, attractions, impedance, beta=1.0):
    """Singly-constrained gravity: T_ij = P_i * A_j*f(c)/sum(A*f(c)).
    impedance[i][j]=travel time/cost; f=exp(-beta*c)."""
    out=[]
    for i,p in enumerate(productions):
        weights=[a*math.exp(-beta*impedance[i][j]) for j,a in enumerate(attractions)]
        total=sum(weights)
        out.append([p*w/total if total else 0 for w in weights])
    return out
def logit_mode_choice(utilities):
    """Multinomial logit shares from utilities dict."""
    exps={k:math.exp(u) for k,u in utilities.items()}
    total=sum(exps.values())
    return {k:round(v/total,4) for k,v in exps.items()}
def utility(time_min, cost, comfort=0, beta_time=-0.05, beta_cost=-0.10):
    return beta_time*time_min+beta_cost*cost+comfort
def induced_demand(capacity_increase_pct, elasticity=0.6):
    """Long-run VKT response to capacity (Duranton-Turner style elasticity)."""
    return {"vkt_increase_pct":round(capacity_increase_pct*elasticity,1)}
