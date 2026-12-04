# Rule for the keep-first-five comparison (written before scoring)

## Status of this analysis

Exploratory. The rule was chosen after seeing the strict gate result (HOLD) and the answer
classification in `parse_failures.md`. The strict parser and its HOLD remain the result of
record, whatever this comparison shows.

Known when this was written: how many failed answers have six pairs (52 champion, 137
candidate), their length in tokens, and that their first five points mostly lie at
constant-speed distance. No score had been computed for any of those answers.

## Rule

- An answer qualifies if it fails the strict parser and is exactly six complete [x,y] pairs,
  with nothing else but whitespace, commas and periods.
- The first five pairs are taken as t = 1 s to 5 s and upsampled exactly as strict answers
  are. The row is then scored as a parsed answer.
- Every other row is left as it is. The same rule applies to champion and candidate.
- Saved predictions are not modified, and the shipped parser does not change.

## Comparison

The same gate call as the strict comparison: `configs/gate.yaml`, covariate adjustment on,
random seed 0, champion as control and 4-bit candidate as treatment.

## Reported, whatever the outcome

1. Parse failures per model, strict and under the rule.
2. Mean RFS per model, strict and under the rule.
3. Mean RFS of the answers the rule recovers, and the share of them at the 4.0 floor.
4. Overall paired difference and interval, its verdict at margins 0.10, 0.25 and 0.50, the
   recommendation and the blocking groups.
5. Every group's paired difference, interval and verdict, strict and under the rule.
6. The paired difference on scenarios both models parse, with a 95% bootstrap interval, and
   the parse-status cross-tabulation if the small-count rules allow it.

The strict figures are recomputed in the same run and must match the published ones
(Overall -0.307, interval [-0.564, -0.052]); otherwise nothing from the run is reported.

No other repair rule is tried under this heading. Any later variant gets its own written rule
and is labelled as chosen after this one.
