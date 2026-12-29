# Paired Dice · when should a reader abstain?

**Paired background study.** [Audit a CSV](https://poyeshsoftware.github.io/dice-bench/paired/), [read the experiment](paired/) or [download the 2,232 images and 1,116 masks](https://github.com/poyeshsoftware/dice-bench/releases/tag/v1.1.0). Both readers change their answers on some identical rolls. The original model and its results below remain available.

A small, offline ONNX example for testing a surprisingly difficult decision. You need **both** dice to transcribe a roll. If a reader confidently calls a five a three, guessing the other face correctly does little good.

[Explore the held-out decisions](https://poyeshsoftware.github.io/dice-bench/) · [Raw test audit](audit.csv) · [Scene annotations](scenes.csv) · [Weights](reader.onnx) · [Measurement details](metrics.json)

![Two light or dark dice making up the example roll](examples/right.png)
![A confidently mistaken prediction](examples/wrong.png)
![One face deliberately covered](examples/reject-masked.png)

This is a research baseline for **two centered synthetic crops**. It does not locate dice in a photograph. The data generator supplies boxes so that you can replace this assumption and measure detection separately. There is no evidence here of accuracy on a phone, a physical board, printed digits or nonstandard dice. Never use these predictions to settle a score or adjudicate a dispute.

## Try a background-only control

[A die reader that never sees the die](corner-audit.ipynb) uses NumPy and Pillow to ask whether a corner patch can identify an odd or even face. Render two views of each of 180 scenes, fit a four-cell count table and swap the colors on held-out scenes. The deliberately exposed shortcut disappears under a paired control. The exercise tests what the generator makes possible. It does not measure the trained reader or its official test performance.

## Run one prediction

Use CPython 3.12. All inference happens locally. No accounts or GPU are needed.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pillow onnxruntime
python reader.py examples/right.png
python reader.py examples/reject-masked.png
python reader.py examples/wrong.png
python -m unittest -v
```

The first pair is [1, 1]. The mask gives `null` even with a large score, because the model can confidently identify the obscured class. The last example is deliberately wrong. The actual faces are a four and a five. Under a highlight the network reports [3, 4] with a minimum softmax around 0.982. That counterexample is why a high score must never be presented as a guarantee.

To process a batch, load the session once. Each panel should be 128 × 128, in RGB, with a square face roughly 56–78 pixels wide at its center. Crop with a little surface around the die and no other pieces in view. Put the panels next to each other without a gap. A wrong size raises an exception instead of silently resampling.

```python
from pathlib import Path
import json
from PIL import Image
from reader import read, session
model = session()
cutoff = json.loads(Path("metrics.json").read_text())["threshold"]
for path in sorted(Path("examples").glob("*.png")):
    with Image.open(path) as pair:
        result = read(pair, model, cutoff)
    print(path.name, result["pair"] or "review the image")
```

## Rebuild and challenge the experiment

Use Python 3.12 for the complete environment below. For an inference-only install, use the smaller set above. To explore review costs without training a model, install [Quarto](https://quarto.org/) and render the included report with `quarto render paired/decisions.qmd` after installing the requirements. The report uses Jupyter and the checked-in prediction table.

```sh
python -m pip install -r requirements.txt
python scene.py scenes
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python experiment.py scenes
python -m unittest -v
python -m http.server 8080 --bind 127.0.0.1
```

Run in a fresh checkout. The experiment overwrites the weights, sample files, audit and metrics. Open `http://127.0.0.1:8080` to explore your new audit. The file reader consumes no labels during prediction. The experiment checks that every row agrees with its YOLO box and that predicted probabilities from ONNX and the training implementation agree within 0.00005. Threading, library and CPU differences can change timings and retrained weights.

### Data card

900 generated 256 × 128 RGB PNGs contain two independent panels each. The two panels can have different backgrounds. They are assembled to test recognition, with no attempt to simulate a single camera or physical throw. There are 540 training scenes, 144 validation scenes and 216 held-out test scenes. Each split cycles evenly through all 36 **underlying ordered** pairs before masking. Class IDs 0–5 are the face values 1–6. Class 6 is an intentional foreground mask, even if a human could infer the hidden face. Train on the visible label, never the underlying value. Do not feed row number, filename or seed to a learner. They reveal the enumeration.

The split determines a disjoint seed range and background palette before rendering. Test also increases noise, blur, rotation and the probability and strength of glare. The generator checks for byte-identical panels across the entire corpus. It uses a single pip geometry family and one mask style, so shared design cues remain. A held-out palette is a limited distribution shift. A future validation should reserve entire cameras, light sources, dice designs and physical locations before making crops.

- `scenes.csv` uses one row per panel. `side` is 0 for left, 1 for right. Pixel boxes refer to the full paired image, with right and bottom exclusive. They bound the face before masking and blur. `angle_mod90` is the sampled residual angle in degrees before the random quarter-turn. `glare` means the renderer applied a bright stripe, regardless of intersection.
- `scenes/*/labels` records class, center x, center y, width and height in normalized full-image coordinates. `data.yaml` maps the seven labels.
- `audit.csv` has one test scene per row. Raw predictions precede rejection. `min_score` is rounded for display. `glare` is one when either panel received the treatment. Use the saved decision to reproduce the original threshold exactly.

### What the network sees

We average nonoverlapping 2 × 2 pixels before taking the central 36 × 36 grid. A connected-component baseline counts isolated bright or dark components of plausible area with four-neighbor connectivity. Border objects are discarded. Fewer than one or more than six candidates on a side cause that baseline to abstain.

The neural reader instead receives 144 polarity-normalized intensity cells and seven scaled measurements of candidate counts, areas and contrast. The graph expects a float32 matrix `features[N,151]` and returns `probabilities[N,7]`. It has two ReLU layers of 64 and 32 units. It is not an image-to-box graph. `reader.features` is part of the model contract. There is no post-hoc calibration.

### Reading the results

A pair is accepted when neither face is marked obscured and both scores meet the cutoff. Score unordered pairs, preserving doubles. Select the cutoff on validation only by awarding one point for a correct pair, subtracting four for a false acceptance and assigning zero to abstention. Ties go to the smallest candidate. The selected cutoff was 0.75. This illustrative cost function is easy to change in `experiment.py`.

| Held-out synthetic set | Accepted / 216 | Correct among accepted | Wrong among accepted | Masked accepted / 39 |
| --- | ---: | ---: | ---: | ---: |
| Connected components | 204 | 107 | 97 | 31 |
| ONNX reader | 155 | 134 | 21 | 0 |

On the 177 unmasked pairs the network had 147 exact matches before thresholding. It declined 22 unmasked cases. Among accepted pairs with glare, 17 of 112 were wrong. Without glare, 4 of 43 were wrong. These subgroups also vary in pose and appearance, so this is not a causal estimate. Validation looked much easier, with 2 errors in 114 accepted pairs. Do not tune a new rule on the published test results and report it as independent.

Median CPU time was 10.923 ms per pair on one Apple M5 Max run, including feature extraction, with the example already decoded, one ONNX intra-op thread, eight warmups and 101 repetitions. File I/O and session startup are excluded. This is a measurement on one device.

## Where this fits

The [backgammon rules at Boardgammon](https://boardgammon.com/backgammon/rules/) illustrate why reporting just the sum loses information. A double has a different move budget. An adjacent problem for people transcribing board positions is studied in [Chess Moment’s guide to legal replies](https://boardgammon.com/chess/learn/check-mate-stalemate/). The visible pieces still need a separate rules check. Neither game supplied photographs, accounts or training records.

Poyesh Software maintains this AI-assisted project. Code and weights use the [MIT license](LICENSE). The generated scenes, annotations and evaluation tables are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit “Paired Dice, Poyesh Software, v1.0” and link to this repository. Identify modifications.
