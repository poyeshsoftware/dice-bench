const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  path = require("node:path");
const { parseAudit, computeAudit, outputAudit } = require("./audit.js");
const read = (f) => fs.readFileSync(path.join(__dirname, f), "utf8");
const paired = parseAudit(read("predictions.csv")),
  legacy = parseAudit(read("../audit.csv")),
  metrics = JSON.parse(read("metrics.json"));
assert.equal(paired.length, 1728);
for (const [t, r, w, j] of [
  [0, 147, 29, 40],
  [0.75, 134, 21, 61],
  [0.95, 110, 12, 94],
  [1, 0, 0, 216],
]) {
  const z = computeAudit(legacy, "legacy", t, "all");
  assert.deepEqual(z.counts, { right: r, wrong: w, reject: j });
  if (t === 1) assert.equal(z.risk, null);
}
for (const model of ["background", "balanced", "original"])
  for (const mask of ["visible", "covered"]) {
    const t = paired.find((r) => r.model === model).cut;
    const m = metrics[model][mask],
      a = computeAudit(paired, model, t, mask);
    for (const k in a.counts) assert.equal(a.counts[k], m[k]);
    assert.deepEqual(
      [a.flips, a.complete, a.coverage, a.risk],
      [m.raw_pair_flips, m.groups, m.coverage, m.conditional_error],
    );
    const back = parseAudit(outputAudit(a.rows, t));
    assert.deepEqual(computeAudit(back, model, t, mask), a);
  }
const stub = "model,group,view,left,right,pred_left,pred_right,score,cutoff\n";
const line = "a,one,A,2,1,1,2,.75,.75";
assert.equal(
  computeAudit(parseAudit(stub + line), "a", 0.75, "all").counts.right,
  1,
);
for (const row of [
  "a",
  "x,one,A,0,2,1,2,1,1",
  line + "\n" + line,
  "=a,one,A,1,2,1,2,1,1",
  line.replace(".75", "NaN"),
  line.replace(".75", ""),
  line.replace("A", "C"),
  line + "\n" + line.replace("A,2", "B,3"),
])
  assert.throws(() => parseAudit(stub + row));
console.log(
  "All 1,728 paired and 216 legacy rows, cutoff checks, input errors and exports passed.",
);
