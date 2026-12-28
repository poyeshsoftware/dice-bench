"""Paired Dice decision lab. Run here with python cost_app.py.
Requires Dash 3+ and Plotly. Uses the neighboring public CSV files only.
"""

import csv
import io
import random
import sys
from functools import lru_cache
from pathlib import Path

import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html

HERE = Path(globals().get("__file__", "app.py")).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cohort(records):
    pairs = {}
    for rec in records:
        if rec["model"] != "balanced":
            continue
        key = (rec["group"], rec["view"])
        if key in pairs:
            raise ValueError(f"Duplicate observation {key}")
        pairs[key] = rec
    groups = sorted({group for group, _ in pairs})
    if len(groups) != 288 or len(pairs) != 576:
        raise ValueError("Expected 288 held-out pairs for the balanced model.")
    result = []
    for group in groups:
        if not all((group, v) in pairs for v in "AB"):
            raise ValueError("Every test scene must have exactly A and B.")
        first, second = [pairs[group, v] for v in "AB"]
        if (first["left"], first["right"]) != (second["left"], second["right"]):
            raise ValueError("The paired truth changed.")
        result.append((first, second))
    return result


CURVE = read("validation.csv")
PAIRS = cohort(read("predictions.csv"))
if len(CURVE) != 51 or any(
    sum(int(r[k]) for k in ("right", "wrong", "reject")) != 432
    or float(r["threshold"]) != i / 100
    for i, r in enumerate(CURVE, 50)
):
    raise ValueError("Expected the complete 51-point validation grid of 432 views.")


def choose(cost):
    loss = [cost * int(r["wrong"]) + int(r["reject"]) for r in CURVE]
    index = min(range(len(loss)), key=lambda i: (loss[i], -i))
    return float(CURVE[index]["threshold"]), loss


def label(row, cutoff):
    truth = (row["left"], row["right"])
    prediction = (row["pred_left"], row["pred_right"])
    if "obscured" in prediction or float(row["score"]) < cutoff:
        return "review"
    return (
        "right"
        if sorted(truth) == sorted(prediction) and "obscured" not in truth
        else "wrong"
    )


def results(cost, subset):
    cutoff, _ = choose(cost)
    for pair in PAIRS:
        covered = "obscured" in (pair[0]["left"], pair[0]["right"])
        if covered != (subset == "covered"):
            continue
        for row in pair:
            verdict = label(row, cutoff)
            yield {
                **{
                    k: row[k]
                    for k in (
                        "group",
                        "view",
                        "left",
                        "right",
                        "pred_left",
                        "pred_right",
                        "score",
                    )
                },
                "threshold": cutoff,
                "decision": verdict,
                "error_cost": cost,
                "units": {"right": 0, "wrong": cost, "review": 1}[verdict],
            }


@lru_cache(maxsize=24)
def interval(cost, subset):
    # The two views of a scene are related. Sample whole scenes together.
    rows = list(results(cost, subset))
    totals = [(a["units"] + b["units"]) / 2 for a, b in zip(rows[::2], rows[1::2])]
    rng = random.Random(741)
    samples = sorted(
        sum(rng.choices(totals, k=len(totals))) / len(totals) for _ in range(1000)
    )
    return samples[24], samples[974]


app = Dash(__name__, title="Review or record?")
panel = {
    "padding": "1rem",
    "border": "1px solid #c3d6de",
    "borderRadius": "14px",
    "margin": "0.8rem 0",
}
ink, accent = "#163448", "#006e60"
app.layout = html.Main(
    [
        html.Small("PAIRED DICE    /    DECISION LAB", style={"letterSpacing": "2px"}),
        html.H1(
            "Review or record?",
            style={"font": "bold 2.5rem Georgia", "margin": "0.4em 0"},
        ),
        html.P(
            "A volunteer can check one uncertain reading for one unit of effort. "
            "How much more does it cost to fix a wrong entry after the event?"
        ),
        html.Div(
            [
                html.Label("Cost of a wrong entry in review units"),
                dcc.Slider(
                    id="cost",
                    min=1,
                    max=12,
                    step=1,
                    value=4,
                    marks={n: str(n) for n in range(1, 13)},
                ),
                html.P("Choose the held-out group"),
                dcc.RadioItems(
                    id="subset",
                    options=[
                        {"label": "Two visible dice · 216 pairs", "value": "visible"},
                        {"label": "One die covered · 72 pairs", "value": "covered"},
                    ],
                    value="visible",
                    labelStyle={"display": "inline-block", "padding": "0.35em 1em 0 0"},
                ),
            ],
            style=panel,
        ),
        html.Div(id="summary", role="status"),
        dcc.Graph(id="curve", config={"displayModeBar": False, "responsive": True}),
        html.Details(
            [
                html.Summary("Why choose on validation only?"),
                html.P(
                    "The curve uses 432 validation views and the balanced model. It includes "
                    "covered cases. A covered scene requires a review, even if a guess happens to match the hidden face. Any automatic entry for it counts as wrong. At every threshold, multiply wrong accepted reads by your "
                    "cost and add the review count. A correct automatic entry costs zero. "
                    "The highest tied threshold wins. A completely manual policy costs 432."
                ),
                html.P(
                    "A read is accepted when neither predicted class is obscured and both "
                    "maximum class scores reach the cutoff. The order of the two faces does "
                    "not matter. This score is not a calibrated probability. Change the cost "
                    "to explore a policy, but do not use test results to tune it."
                ),
            ],
            style=panel,
        ),
        html.H2("Where it goes wrong"),
        html.Div(id="errors"),
        html.Button(
            "Download this group’s decisions",
            id="export",
            style={
                "padding": "0.9rem",
                "background": ink,
                "color": "white",
                "borderRadius": "8px",
                "cursor": "pointer",
            },
        ),
        dcc.Download(id="out"),
        html.H2("A check you can do by hand"),
        html.P(
            "At cost 4, validation picks 0.94. For 432 visible test views, 41 mistakes "
            "and 106 reviews cost 270 units. A person checking everything would spend "
            "432 under this assumed scale. Switch to the covered group. A policy which "
            "accepts nothing has no measurable error rate among accepted reads."
        ),
        html.P(
            "The range is the 2.5th to 97.5th empirical percentile of mean cost per view "
            "from 1,000 resamples of intact scene pairs with replacement, seed 741. "
            "The threshold stays fixed. It measures variation within this synthetic "
            "sample, excluding refitting or uncertainty in the cost assumptions."
        ),
        html.P(
            [
                (
                    "All images were generated. No player logs or photographs were used. "
                    "Reading 4–3 as 4–4 would offer four moves instead of two, subject to legal moves. See the rule for "
                ),
                html.A(
                    "playing doubles",
                    href="https://boardgammon.com/backgammon/rules/#doubles",
                ),
                ". Poyesh Software develops Boardgammon. The cost scale is illustrative.",
            ]
        ),
        html.P(
            [
                html.A(
                    "Paired Dice 1.1.0",
                    href="https://github.com/poyeshsoftware/dice-bench/releases/tag/v1.1.0",
                ),
                " · Data ",
                html.A(
                    "CC BY 4.0", href="https://creativecommons.org/licenses/by/4.0/"
                ),
                " · Code MIT · AI-assisted.",
            ]
        ),
    ],
    style={
        "maxWidth": "850px",
        "margin": "auto",
        "padding": "3%",
        "font": "17px/1.5 system-ui",
        "color": ink,
    },
)


@app.callback(
    Output("summary", "children"),
    Output("curve", "figure"),
    Output("errors", "children"),
    Input("cost", "value"),
    Input("subset", "value"),
)
def update(cost, subset):
    cutoff, loss = choose(cost)
    rows = list(results(cost, subset))
    mistakes = [row for row in rows if row["decision"] == "wrong"]
    accepted = sum(row["decision"] != "review" for row in rows)
    units = sum(row["units"] for row in rows)
    lower, upper = interval(cost, subset)
    error = (
        f"{len(mistakes) / accepted:.1%}" if accepted else "undefined (none accepted)"
    )
    summary = html.Section(
        [
            html.H2(f"Cutoff {cutoff:.2f} · {units} test units"),
            html.P(
                f"{accepted} of {len(rows)} accepted ({accepted / len(rows):.1%}). "
                f"{len(rows) - accepted} sent for review. {len(mistakes)} wrong. Error among accepted reads is {error}."
            ),
            html.P(
                f"Cost per test view {units / len(rows):.3f} · Paired resampling range {lower:.3f} to {upper:.3f}."
            ),
            html.Strong(f"Validation minimum {min(loss)} units for 432 views."),
        ],
        style=panel,
    )
    fig = go.Figure()
    fig.add_scatter(
        x=[float(x["threshold"]) for x in CURVE],
        y=loss,
        mode="lines",
        line={"color": accent, "width": 3},
        name="Validation cost",
    )
    fig.add_scatter(
        x=[cutoff],
        y=[min(loss)],
        mode="markers",
        marker={"color": "#b14412", "size": 13},
        name="Selected",
    )
    fig.update_layout(
        xaxis_title="Acceptance threshold",
        yaxis_title="Validation units",
        height=310,
        showlegend=False,
        margin={"t": 18, "b": 58, "l": 58, "r": 14},
        template="plotly_white",
    )
    examples = (
        html.Ol(
            [
                html.Li(
                    f"{r['group']} {r['view']} · true {r['left']} and {r['right']}, "
                    f"read {r['pred_left']} and {r['pred_right']} · score {float(r['score']):.5f}"
                )
                for r in sorted(mistakes, key=lambda r: -float(r["score"]))[:3]
            ]
        )
        if mistakes
        else html.P(
            "No wrong automatic entries in this group. Check the acceptance count first."
        )
    )
    return summary, fig, examples


@app.callback(
    Output("out", "data"),
    Input("export", "n_clicks"),
    State("cost", "value"),
    State("subset", "value"),
    prevent_initial_call=True,
)
def download(_, cost, subset):
    rows = list(results(cost, subset))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return dcc.send_string(stream.getvalue(), f"decisions-{subset}-{cost}.csv")


if __name__ == "__main__" and sys.platform != "emscripten":
    app.run(debug=False)
