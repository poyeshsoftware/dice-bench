"use strict";
// This schema deliberately excludes commas and line breaks inside a field.
// Accept simple quoted fields, without interpreting spreadsheet formulas.
function parseAudit(text) {
  function stop(n, what) {
    throw new Error("Line " + n + " — " + what);
  }
  function cells(line, n) {
    return line.split(",").map((s) => {
      s = s.trim();
      if (s.length >= 2 && s[0] === '"' && s.endsWith('"')) s = s.slice(1, -1);
      if (s.includes('"'))
        stop(n, "Unexpected quote. Use simple cells without embedded commas.");
      return s;
    });
  }
  if (text.length > 5000000) throw new Error("Maximum CSV size is 5 MB.");
  const lines = text
    .replace(/^\uFEFF/, "")
    .trimEnd()
    .split(/\r?\n/);
  const fields = cells(lines.shift(), 1),
    legacy = fields.includes("scene");
  if (new Set(fields).size !== fields.length) stop(1, "Duplicate column.");
  const required = (
    legacy
      ? "scene,label_left,label_right,raw_left,raw_right,min_score"
      : "model,group,view,left,right,pred_left,pred_right,score,cutoff"
  ).split(",");
  for (const k of required)
    if (!fields.includes(k)) stop(1, "Missing " + k + ". See the template.");
  if (lines.length < 1 || lines.length > 20000)
    throw new Error("Supply 1 to 20,000 prediction rows.");
  const keys = new Set(),
    cutoffs = new Map(),
    answers = new Map();
  return lines.map((line, i) => {
    const parts = cells(line, i + 2),
      bad = (msg) => stop(i + 2, msg);
    if (parts.length !== fields.length) bad("Unexpected field count.");
    const [model, id, view, a, b, u, v, score, cut] = legacy
      ? [
          "legacy",
          parts[fields.indexOf("scene")],
          "A",
          ...required.slice(1).map((k) => parts[fields.indexOf(k)]),
          "0.75",
        ]
      : required.map((k) => parts[fields.indexOf(k)]);
    for (const k of [id, model])
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$/.test(k))
        bad(
          "Use short alphanumeric IDs, optionally with dots, underscores or dashes.",
        );
    if (!["A", "B"].includes(view)) bad("The view must be A or B.");
    for (const k of [a, b, u, v])
      if (!/^(?:[1-6]|obscured)$/.test(k)) bad("Faces are 1 to 6 or obscured.");
    for (const k of [score, cut])
      if (!/^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(k) || +k > 1)
        bad("Scores and cutoffs must be numbers from zero to one.");
    const key = [model, id, view].join("/");
    if (keys.has(key)) bad("Duplicate model, group and view.");
    keys.add(key);
    if (cutoffs.has(model) && cutoffs.get(model) !== +cut)
      bad("Cutoff must be constant within each model.");
    cutoffs.set(model, +cut);
    if (answers.has(id) && answers.get(id) !== a + b)
      bad("Inconsistent ground truth for " + id + ".");
    answers.set(id, a + b);
    return {
      model,
      id,
      view,
      truth: [a, b],
      pred: [u, v],
      score: +score,
      cut: +cut,
      covered: [a, b].includes("obscured"),
    };
  });
}
function computeAudit(data, model, cut, stratum) {
  if (!Number.isFinite(cut) || cut < 0 || cut > 1)
    throw new Error("Invalid cutoff.");
  const counts = { right: 0, wrong: 0, reject: 0 },
    rows = [],
    pairs = new Map();
  const key = (p) => p.slice().sort().join("/");
  let flips = 0,
    complete = 0,
    switches = 0;
  for (const r of data) {
    if (
      r.model !== model ||
      (stratum === "visible" && r.covered) ||
      (stratum === "covered" && !r.covered)
    )
      continue;
    const decision =
      r.pred.includes("obscured") || r.score < cut
        ? "reject"
        : !r.covered && key(r.truth) === key(r.pred)
          ? "right"
          : "wrong";
    counts[decision]++;
    const row = { ...r, decision };
    const other = pairs.get(r.id);
    if (other) {
      complete++;
      flips += Number(key(other.pred) !== key(row.pred));
      switches += Number(other.decision !== decision);
    } else pairs.set(r.id, row);
    rows.push(row);
  }
  const n = rows.length,
    accepted = counts.wrong + counts.right;
  return {
    counts,
    rows,
    flips,
    complete,
    switches,
    risk: accepted ? counts.wrong / accepted : null,
    coverage: n ? accepted / n : null,
  };
}
function outputAudit(rows, cut) {
  return (
    [
      "model,group,view,left,right,pred_left,pred_right,score,cutoff,decision",
      ...rows.map((r) =>
        [
          r.model,
          r.id,
          r.view,
          ...r.truth,
          ...r.pred,
          r.score,
          cut,
          r.decision,
        ].join(","),
      ),
    ].join("\r\n") + "\r\n"
  );
}
if (typeof module !== "undefined")
  module.exports = { parseAudit, computeAudit, outputAudit };
