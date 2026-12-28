# Changing the table without moving the dice

Frozen before evaluating new test images, 28 December 2026. This is an internal protocol, without formal preregistration. The original model and threshold come from dice-bench revision 6821a0b. All scenes are synthetic. This experiment tests a renderer and two readers under a controlled color change. It cannot establish camera performance.

## Units and contrasts

A scene contains two independently rendered 128-pixel crops. Each scene appears on exactly two backgrounds. The dice, camera, lighting, noise, occluder and blur draw remain fixed. Train uses green and blue from the earlier renderer. Validation and test each use their own two colors. Each visible split crosses all 36 ordered pairs with each background. In a separate stress stratum one crop is deliberately covered. Left and right each receive exactly one complete 36-pair block per split. These flags are independent of face. Masks mark the projected outline, including occluded areas, before optical blur. Edges can change color after blur.

Scene seeds start at 4,000,000, 5,000,000 and 6,000,000. Assign scenes to a split before rendering. Train has 540 visible pairs, validation 144 and test 216. Each split also has 72 covered scenes. Never use the training illustration or its two counterfactual views to measure accuracy. The frozen v1 model uses threshold 0.75. Fit a new 64/32 MLP once with the same feature function, no search. Choose its cutoff on validation only by minimizing 4 times the count of wrong accepted pairs plus all refusals, breaking ties in favor of a higher cutoff. Candidates are 0.50 to 1.00 by 0.01. A predicted obscured class always abstains.

## Report

Report both strata separately. Measure a raw flip when the predicted unordered pair of labels changes. Report decision changes between right, wrong and reject for each scene. Coverage is accepted divided by views. Conditional risk is wrong divided by accepted, undefined at zero. Covered scenes have no valid answer. Use 2,000 paired scene bootstrap draws per stratum for the visible difference in raw exact accuracy (B minus A). Intervals describe sensitivity to the synthetic scene sample under resampling, with no inference about human players. The palette-only comparator predicts the most common visible unordered training pair for the given color, using a lexicographic tie break and the pooled mode on unseen colors. Never tune on test rows.
