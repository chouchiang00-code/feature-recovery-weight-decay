# Analysis plan for the revision

A dated local plan, not a public preregistration. The existing simulations, including
the signs of the original digits contrasts, were known. The Jester archive was
inspected for format, counts and missingness before this plan. No Jester policy
results were inspected. Report the controls even if the monitor fails.

## Primary comparisons

Use 128 independent paired histories per Jester design, and two batches of 128 for
digits. Unit of simulation is a complete run. Condition on the rating table and
on the digits split. Mean paired changes, paired standard errors and descriptive
pointwise 95% resampling intervals are conditional on these data. No selection
of a winner by testing many pairs. For the matched timing comparison swap
alarm times within independent pairs of runs and resample two-run blocks.
Prespecified contrasts are monitor minus unchanged baseline, monitor minus
triggered permanent decay reduction and monitor minus swapped timing.
Use observed mean rating (Jester) and mean qualifying-state fraction (digits).
Also give actual exploration intensity, reward and strict success as relevant.

Every 256 rounds, if at least 90% of the last disjoint block of greedy choices
are identical, start one 3000-round pulse on the next round, if it fits the
first 12000 rounds. Epsilon is .0125 at baseline and .20 in a pulse. Apply
the same alarm to reduce lambda .01 to .001 permanently or pause decay for
3000 rounds. Compare fixed early, uniform spread, permanent lower decay,
zero decay, and no intervention. Use matched exogenous randomness. Compare
80% and 98% thresholds on Jester as sensitivity checks. The rule assumes
an operational start date, not a known reward law. For digits the original
intervention window begins at the change. Include a separate error-based
monitor starting during uninformative training with no access to change time,
and audit its false alarms on a no-change stream.

## Jester

Use Berkeley Dataset 1 file 1, the 40 most frequently rated jokes (ties by ID),
users with all 40 ratings, 32 context ratings and eight selectable jokes.
Primary split uses increasing joke ID. Sensitivity reassigns columns randomly
on each run. Shuffle rows without replacement. One pass, no warm-up.
Only the chosen rating updates the learner. Use /10 for contexts and training
targets, report ratings in original units. A shared bias-free tanh hidden layer
of width 16, eight linear heads with unpenalized intercepts initially zero,
normal weights SD .075, learning rate .02, global decay on all weights.
Include uniform random, disjoint ridge LinUCB (alpha 1, ridge 1, intercept),
and the retrospective best constant arm as references. Report cumulative
shortfall from the best recorded rating per row as a descriptive curve.
Seeds 2026122701 (fixed) and 2026122702 (random columns). No tuning.

## Digits

Reuse both original paired streams, network and split. Audit original successes
from trajectory data and record held-out decision margins, coefficient norms,
and cumulative conditional rewards as mechanism checks. Report the first
qualifying time on a coarse grid separately from time above threshold during
follow-up. Keep the 5001-state intersection as a stress test. For the supplementary
unknown-change check, learn the reference squared error from the first 16
risky pulls, compare each subsequent disjoint block of 8 pulls with 4 times
this mean, and intervene on the next round at the first excess. Last possible
start is round 14001 counting the 5000 training steps. No threshold tuning.
Measure the fraction triggering before the change, and the fraction triggering
by that last possible start under a null stream.
