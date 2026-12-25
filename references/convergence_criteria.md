# Convergence Criteria

Defines when the evolutionary search should stop on a given machine.

## Three Convergence Conditions

All three conditions must be satisfied for **5 consecutive rounds** for the system to declare convergence.

### Condition A: Stable Average Error Rate

The **average error rate across all operators that have ever detected at least one error**
fluctuates less than ±10% (relative change) for 5 consecutive rounds.

```
Let R_i = {operators with error_rate > 0 in round i}
Let avg_i = mean(error_rate of each op in R_i)

Convergence: for i in [current-4, current]:
  |avg_i - avg_{i-1}| / avg_{i-1} < 0.10
```

Edge cases:
- If no operator has ever detected an error (all error_rates = 0), the system does NOT converge.
  Instead, it widens the search space (more operators, more extreme configurations).
- If a round has only 1 detecting operator, avg_i is just that operator's rate.
- If a previously detecting operator drops to 0% in the current round, it is excluded from R_i
  but the drop itself is evidence of non-convergence (warrants investigation).

### Condition B: Stable Top-5 Detector Ranking

No new operator has entered the **Top-5 by error rate** for 5 consecutive rounds.

```
Let T_i = set of operators in Top-5 error rate in round i

Convergence: for i in [current-4, current]:
  T_i ⊆ cumulative_T_{i-1}  (where cumulative_T = union of all T up to that round)
```

Edge cases:
- If fewer than 5 operators have detected errors, consider all detecting operators as the Top-N.
- An operator that was in Top-5, dropped out for one round, then re-entered counts as a NEW entry
  (violates convergence and resets the counter).
- Same operator with meaningfully different config (execution mode, dtype family) counts as distinct.

### Condition C: No New Fault Patterns Discovered

No new fault pattern has been discovered for 5 consecutive rounds.

A "fault pattern" is defined as a unique combination:
```
{hardware_unit, operator_family, dtype_family, execution_mode, shape_family}
```

with error rate strictly greater than 0%.

```
Let P_i = set of fault patterns with error_rate > 0 in round i

Convergence: for i in [current-4, current]:
  P_i ⊆ cumulative_P_{i-1}
```

Edge cases:
- A pattern with the same operator_family but different hardware_unit is a NEW pattern.
- A pattern with 0.01% error rate one round and 0% the next: the pattern drops out but
  its disappearance resets the counter (evidence of instability).

## Convergence Counter

Maintain a single convergence counter `C`:
- Start: `C = 0`
- After each round analysis:
  - If ALL three conditions are met for this round vs the previous: `C += 1`
  - If ANY condition is violated: `C = 0`
- Converged when `C >= 5`

## Non-Convergence Actions

When a convergence condition is violated (C resets to 0), the system should:
1. Note which condition(s) failed
2. Increase exploration weight for the area that changed:
   - Condition A failed → increase uncertainty-driven weight (system is still unstable)
   - Condition B failed → increase genetic-mutation weight on the new Top-5 entrant
   - Condition C failed → increase fault-pattern-guided weight for the new pattern
3. Report the violation to the user

## Early Stopping Override

The user may override convergence and:
- **Continue searching**: Manually reset C = 0 and continue for N more rounds
- **Stop early**: Accept current results even if not converged (e.g., time pressure)
- **Pause and archive**: Save current state and resume later on the same machine

## Convergence Threshold Tuning

The ±10% relative threshold for Condition A may be adjusted per machine:
- If the fault is "noisy" (high variance in error rates), increase to ±20% to avoid premature convergence
- If the fault is "clean" (very stable error rates), decrease to ±5% for higher confidence

The adjustment is made by the result analyzer (`scripts/result_analyzer.py`) based on
the coefficient of variation of error rates across rounds.
