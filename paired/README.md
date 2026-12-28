# Does a different table change the roll?

These two images of scene `test-0129` show double four. The original reader accepts both. It reports 4–4 on violet and 4–2 on olive. Both images have the same camera, lighting, die positions and noise. The renderer changes only the background color, which also changes pixels near blurred edges. This pair was selected to illustrate a failure after scoring. It is one example, not an estimate of frequency.

![Two fours against violet](a.png) ![Two fours against olive](b.png)

[Open the error explorer](https://poyeshsoftware.github.io/dice-bench/paired/) · [Get images, masks, generator, weights and tables](https://github.com/poyeshsoftware/dice-bench/releases/tag/v1.1.0) · [Read the protocol](protocol.md)

## Why run this control?

In the earlier generator, modular arithmetic selected both backgrounds and labels from related indices. A learner might pick up a shortcut. Seeing a correlation in a generator does not establish that the trained reader used it. Here the unit of comparison is a whole scene. We render it twice, cross every visible face pair with each color and compare outputs **within** the scene. The question is whether changing the table can change the answer in this controlled setting. The experiment cannot identify the internal cause of any particular decision.

The original model is frozen at revision [6821a0b](https://github.com/poyeshsoftware/dice-bench/tree/6821a0b). The new MLP uses the same feature extractor but receives a different amount of training data and a different occlusion mixture, and is evaluated at a new cutoff. Interpret each reader's A/B contrast separately. This is not a causal estimate of the benefit of balancing. No photographs, user records or live game logs were used.

## Reading the results

The visible test set has 216 scenes and two views per scene. A raw flip means that **the unordered labels** differ before applying any threshold. A decline occurs when either label is obscured or the lower of the two maximum class scores falls below the cutoff. The score is a decision statistic, not calibrated confidence.

| Reader | Cutoff | Right | Wrong | Decline | Coverage | Wrong among accepted | Raw flips / 216 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Palette fallback | always | 24 | 408 | 0 | 100% | 94.44% | 0 |
| Original | 0.75 | 307 | 62 | 63 | 85.42% | 16.80% | 24 |
| Balanced training | 0.94 | 285 | 41 | 106 | 75.46% | 12.58% | 37 |

The second learned reader makes 21 fewer accepted errors and gives up 22 correct answers. Its raw answer changes more often. A reader can also be perfectly stable and consistently poor. The table-only control encounters two unseen colors and returns the pooled, lexicographically first mode, 1–2, every time. Its stored score of 1 is a sentinel.

In a separate stress set of 72 scenes (144 views), one die is deliberately obscured. Both learned readers decline all 144. Their conditional error is undefined. Calling that 100% accuracy would hide the fact that neither produced any numbers. The fallback makes 144 mistakes.

| Raw correctness on visible scenes | A | B | Lost / gained | B minus A | Paired 95% resampling interval |
| --- | ---: | ---: | --- | ---: | ---: |
| Original | 166 | 158 | 13 / 5 | −3.70 points | −7.41 to 0.00 |
| Balanced training | 170 | 156 | 20 / 6 | −6.48 points | −11.11 to −2.31 |

The intervals resample complete scenes with replacement 2,000 times and take percentiles of the mean paired differences. They describe sensitivity to the synthetic scene sample. They do not address population shifts, alternative color choices, repeated training or real cameras. These are descriptive comparisons. See [the full transition matrices](metrics.json).

## Use the explorer with your own predictions

1. Download [a short CSV](sample.csv). In a copy, change the reader name across all rows, edit a prediction, and set its score to 0.62. Keep the header. Each model gets one cutoff. Use the same group ID for the two views of a scene and keep left/right truth fixed.
2. Open the copy under **Open local CSV**. Inputs stay in the browser. The explorer recomputes decisions from the labels and scores. It ignores any supplied decision column.
3. Slide between 0.62 and 0.63 to test the inclusive boundary. A declined row can still have the right raw number. Switch the row filter to Declined and download those decisions. Only matching rows are exported, including pages beyond the first twelve.
4. To reproduce the earlier result, choose **Use earlier audit** and keep All images selected. At 0.75, expect 134 right, 21 wrong and 61 declined. At 1, all 216 decline. The result is “N/A” for error among accepted.

The method compares face pairs without regard to order. A sum of seven is ambiguous. In [backgammon](https://boardgammon.com/backgammon/rules/), the intermediate point for 2 followed by 5 is different from the one for 3 followed by 4. A single total loses that distinction.

## Dataset card

The [field dictionary](schema.json) describes all four tables. The archive has RGB 256 × 128 views and binary 256 × 128 masks. Each half is a centered crop. The support mask covers the projected die silhouette before blur and includes covered areas. Do not treat it as a pip segmentation mask. The two colors of a scene share one mask.

| Split | Visible groups | Covered groups | Total views | Intended use |
| --- | ---: | ---: | ---: | --- |
| train | 540 | 72 | 1,224 | Fit the second reader |
| valid | 144 | 72 | 432 | Choose the threshold once |
| test | 216 | 72 | 576 | Score frozen choices |

**Prevent leakage.** IDs, filename suffixes, seeds and row order encode the labels. For visible scene i, the left value is 1 + (i mod 6), the right is 1 + (floor(i / 6) mod 6). Use only pixels for inference. Never shuffle A and B independently across folds. Pair by group before calculating uncertainty. These public answers are unsuitable for a hidden leaderboard.

The MLP takes two rows of handcrafted features per scene view. Output columns 0–5 are faces 1–6, column 6 means obscured. Visible training and test combinations are balanced in ordered pairs. Unequal unordered pairs are naturally twice as frequent as doubles. Separate palette and lighting shifts across splits mean the split-to-split difference is not a pure color effect.

Validation minimized four times the wrong count plus the number declined over 51 candidate cutoffs. The minimum, 171, was tied from 0.88 through 0.94. The highest tied value wins. The original objective rewarded right calls and subtracted four per error, equivalent at fixed sample size to penalizing wrong calls by five and refusals by one. Do not claim that both cutoffs optimize the same loss. [Inspect every validation cost](validation.csv).

## Run locally

Unpack the release archive and change into its top directory. Python 3.12 was used. The pinned scientific dependencies are in requirements.txt. Node 24 runs the browser engine tests with no npm install. The archive includes the original frozen reader for comparison.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python paired/check.py paired
node paired/audit.test.cjs
python -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/paired/ for the explorer. To run the new model on the example and then regenerate the full corpus in a **new** directory, use the commands below from the same root.

```python
import onnxruntime as rt
from PIL import Image
from reader import read

model = rt.InferenceSession("paired/balanced.onnx", providers=["CPUExecutionProvider"])
for name in ("a", "b"):
    with Image.open(f"paired/{name}.png") as image:
        print(name, read(image, model, 0.94))
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paired/study.py reproduced
python paired/check.py reproduced
```

For the two illustration images, the balanced model returns no pair for either view. Its minimum scores are 0.51608 and 0.83250, both below 0.94. The opening example instead describes the original reader at its own cutoff.

A fresh source checkout contains tables, illustration crops and weights. Only the release archive or the regenerated directory contains all image folders. The checker verifies hashes, group separation, color balance, outcomes and threshold selection. It does not retrain. Exact floating-point results can vary across numeric libraries. Compare the published weights before comparing new training runs. Preserve the test set for evaluation and build separate development fixtures for any changes.

## Reuse and scope

Poyesh Software develops Boardgammon and maintains this AI-assisted experiment. Source and weights are [MIT](../LICENSE). The new synthetic images, masks, tables and this guide are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Suggested credit is “Paired Dice, paired background study 1.1, Poyesh Software, 2026” with a link to this release, the license and any changes. The licenses do not cover trademarks or linked games. This is an offline teaching and testing artifact. It is not a fairness certification or a reader for unsegmented camera images.

## A decision report and a fixed input graph

[Reproduce the cost comparison](decisions.qmd) with Quarto and a Python Jupyter kernel. Run `quarto render paired/decisions.qmd` from the checkout. The report uses only the prediction table and Python's standard library. Doubling a human review cost can reverse the preferred policy. The report keeps the test decisions fixed.

For systems that do not accept a dynamic batch dimension, use the current checkout for the script and the [1.1.0 release](https://github.com/poyeshsoftware/dice-bench/releases/tag/v1.1.0) for the images. After unpacking, run `python paired/device.py /path/to/paired-dice-1.1.0/paired exports` from the checkout. The first path must contain views.csv and the image folders. For the [data-only archive](https://doi.org/10.23728/b2share.43yvw-hbq73), pass its unpacked root instead. It creates one-crop.onnx, shape 1 × 151, and validation-features.npy, shape 864 × 151. An input is a feature vector from reader.features, not an image. Apply exactly the same preprocessor to each 128 × 128 crop. Run the device twice for a pair. Decline whenever either top class is obscured or the lower of the two maximum scores is below 0.94. Never quantize with the held-out test set.

The export script compares both floating-point CPU graphs, including each class choice and every threshold decision. The 2,016 validation and test crops gave identical scores in our run. Quantization, latency and memory use need separate checks on the target device.


[Read the executed report](https://01a2bd70-489b-e66a-7477-f97ac9910bc5.share.connect.posit.cloud/) or [inspect the single-crop model in Edge Impulse](https://studio.edgeimpulse.com/public/1201810/latest). Edge Impulse estimates device resources. The ONNX comparison does not establish accuracy after conversion to quantized TensorFlow Lite or latency on real hardware.

## When should the reader ask a person?

[Open the lab in a browser](https://py.cafe/app/poyeshsoftware/paired-dice-decision-analysis) or run the [Dash source](cost_app.py) locally. The browser copy embeds the validation grid and the 576 balanced model test rows. The first run downloads the Python runtime and may take a moment.

The lab lets a class set the relative cost of a wrong entry, pick a threshold on validation data and inspect its consequences on a separate test set. It uses precomputed predictions. Nothing is trained in the browser.

From this directory, in a fresh Python 3.12 environment, run `python -m pip install 'dash>=3,<5' plotly` and `python cost_app.py`. Open the local address it prints. Keep `validation.csv` and `predictions.csv` in the same folder. The first file holds aggregate counts for 51 cutoffs. The second includes all three models. The lab selects the balanced reader and checks that every scene has two distinct observations with identical ground truth. Reproduce the checks with `python -m unittest test_cost`.

1. Set a wrong entry to four times the cost of a manual review. Find the lowest point on the validation curve. Ties go to the higher threshold.
2. With two dice visible, open the CSV and count the decisions. Of 432 views, 285 are correct automatic entries, 41 are wrong and 106 require review. The cost is 41 × 4 + 106 = 270. Divide errors by 326 accepted views to get 12.6%. Dividing by 432 answers a different question.
3. Switch to one die covered. The cutoff stays fixed. No automatic answer can be justified from the image, so even a lucky guess is an error. When zero readings are accepted the conditional error rate is undefined. The download now contains 144 rows.
4. Sort by group and compare A with B. Both rows describe the same underlying roll. The interval calculation samples whole pairs, preserving that dependence. It holds training, cutoff and the costs fixed. It cannot describe uncertainty about a new camera or whether review actually costs one unit.

Discuss the price of a forced choice before moving the slider. The exercise models a review as a correct final entry and charges a constant cost per mistake. Neither assumption is an observation about real players.
