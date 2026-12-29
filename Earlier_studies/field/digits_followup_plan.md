# Exploratory digits check after seeing the primary results

The block alarm fired at 256 on every original digits history. The combined
pulse and decay change gave 99.41% qualifying states. Test if the timing
itself matters by comparing with a fixed early pulse plus reduced decay and
uniform exploration plus reduced decay. Keep all parameters fixed. Also
repeat base, monitor alone, triggered reduction, lower decay, no decay,
uniform. Compare two fresh streams of 128 histories each. Use the same
ordered split (seed 2026122705) and reverse the within-class order before
taking the original class counts (seed 2026122706). Refit transformations
on training rows in each condition. Assess held-out policies at all 5001
states. The reversal is a sensitivity check on the same digit collection,
not an independent external cohort. No random parameter search.
