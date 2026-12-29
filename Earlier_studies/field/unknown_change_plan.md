# Exploratory bridge to the product model

Planned after the Jester comparison, before simulating this experiment. Use the same
error rule as on digits without tuning. The change point, unseen by the rule, is
uniform from 5000 to 11000 completed updates. Through update 17000 interventions
may use at most 3000 cap steps. Evaluate the mean fraction in the informative region
from step 17000 through 22000, uninterrupted retention, excess nominal cost and
post-change cumulative expected reward. Use the balanced pair with s=.08, b=m,
eta=.01 and the usual m=-.65, g=1.5, sigma=.5, lambda=.01, baseline=.00625,
cap=.1. Use 4096 independent histories, seed 2026122704.

Compare pulse and permanent reduction to .001 at the same error alarm.
Compare swapping alarms in adjacent pairs, no change to learning, a single
pulse at 5000, uniform spreading from 5000, and a pulse at the true change
(uses extra information). Also report the baseline alarm rate under no change.
No tuning or formal significance testing. Summarize within-run differences,
using independent two-run blocks when swapping. The policy sees only the
residuals of the risky actions it takes. The shift times and reward means
are reserved for evaluation and the stated benchmark.
