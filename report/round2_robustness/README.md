# Robustness tests of the trained policies (B)

Material for report section 4 (success within and beyond coverage) and 5.
Policies: C's E6 (ACT) and E10 (Diffusion Policy), both trained on v2 with
brightness/contrast augmentation. 100 rollouts per row, one environment.

| Policy | Cup range | Seed | Success | 95 % CI (Wilson) |
|---|---|---|---|---|
| ACT (C's run, for reference) | ±10 cm (public) | 42 | 98/100 | 93–99 % |
| ACT | ±10 cm (public) | 7 | 87/100 | 79–92 % |
| ACT | ±15 cm | 7 | 73/100 | 64–81 % |
| Diffusion Policy | ±15 cm | 7 | 36/100 | 27–46 % |
| ACT | ±20 cm | 42 | 44/100 | 35–54 % |

The ±15 and ±20 cm files are `my_evals/cup_stacking_{wide,beyond}_eval.py`:
copies of the public file in which only the cup ranges and the task id differ.

## Within and beyond the dataset's coverage (ACT, ±20 cm)

| Starts | Success |
|---|---|
| Within coverage (both cups in cells with ≥ 5 demos) | 25/34 = 74 % (57–85 %) |
| Beyond coverage | 19/66 = 29 % (19–41 %) |

Fisher exact test p < 0.001. Far starts are also closer to the arm's reach
limit, so missing data is not the only possible cause. All ±15 cm starts are
within coverage, and 27 of 100 still failed: per-cup coverage is not enough.

## ACT against Diffusion at ±15 cm

Same 100 starts: 43 only ACT, 6 only Diffusion (exact McNemar p < 0.001).

## Hypothesis from the failures

In the seed 7 public run, ACT succeeded in 1 of 9 starts with the blue cup at
x ≥ 8.895 and more than 10 cm behind the pink cup in y, against 86 of 91
elsewhere. This rule was found after seeing the results. In the ±20 cm run
(another seed) it gives 4 of 14 against 40 of 86; only 2 of those 14 starts
are within coverage. In C's seed 42 run all 6 such starts succeeded. Still a
hypothesis: test it with new starts.

## Limits

- C's reference run used another machine (RTX PRO 6000 Blackwell). Here (RTX
  6000 Ada) episodes 0–7 of seed 42 also all succeeded, but the full 100 were
  not repeated, so 98 against 87 may include a machine effect.
- One training run per policy.
- For offline loading, `pretrained_backbone_weights` was set to null in a copy
  of the ACT config. All weights still come from C's checkpoint (checked: the
  234 tensors are identical).
