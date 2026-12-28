"use strict";
const el = (id) => document.getElementById(id);
let data = [],
  filtered = [],
  page = 0,
  request = 0,
  useExample = false;
const fmt = (v) => (v === null ? "N/A" : (100 * v).toFixed(1) + "%");
const showRows = () => {
  const size = 12,
    first = page * size,
    last = Math.min(first + size, filtered.length);
  el("results").replaceChildren();
  for (const r of filtered.slice(first, last)) {
    const row = document.createElement("tr");
    for (const text of [
      r.id,
      r.view,
      r.truth.join(" + "),
      r.pred.join(" + "),
      r.score.toFixed(5),
      r.decision,
    ]) {
      const cell = document.createElement("td");
      cell.textContent = text;
      row.append(cell);
    }
    el("results").append(row);
  }
  el("amount").textContent = filtered.length
    ? "Showing " +
      (first + 1) +
      "–" +
      last +
      " of " +
      filtered.length +
      ". The download includes every matching row."
    : "No matching rows.";
  el("prev").disabled = page === 0;
  el("next").disabled = last >= filtered.length;
  el("save").disabled = !filtered.length;
};
function refresh(reset = false) {
  if (!data.length) return;
  const name = el("reader").value,
    baseline = useExample && name === "background";
  const t = el("slider");
  if (reset) t.value = data.find((x) => x.model === name).cut;
  t.disabled = baseline;
  el("reset").disabled = baseline;
  const cut = +t.value;
  el("score").textContent = baseline ? "—" : String(cut);
  el("note").textContent = baseline
    ? "The table-only baseline always returns 1 and 2 on these unseen colors. Its stored 1 is a placeholder, not a probability."
    : "An obscured prediction always declines, regardless of score.";
  const { counts, rows, flips, complete, switches, coverage, risk } =
    computeAudit(data, name, cut, el("part").value);
  for (const k in counts) el(k).textContent = counts[k];
  el("coverage").textContent = fmt(coverage);
  el("risk").textContent = fmt(risk);
  el("pair").textContent = complete
    ? "Across " +
      complete +
      " complete A/B pairs, " +
      flips +
      " change the raw prediction and " +
      switches +
      " change the outcome (right, wrong or declined)."
    : "No complete A/B pairs in this selection.";
  const f = el("filter").value;
  filtered = rows.filter((r) => f === "all" || r.decision === f);
  page = 0;
  showRows();
}
async function load(path, file) {
  const token = ++request;
  el("controls").disabled = true;
  el("msg").textContent = "Checking rows…";
  try {
    if (file && file.size > 5000000)
      throw new Error("Maximum CSV size is 5 MB.");
    let txt;
    if (file) txt = await file.text();
    else {
      const res = await fetch(path);
      if (!res.ok) throw new Error("Could not fetch the example.");
      txt = await res.text();
    }
    if (token !== request) return;
    data = parseAudit(txt);
    useExample = path === "predictions.csv";
    const models = [...new Set(data.map((r) => r.model))];
    el("reader").replaceChildren(...models.map((n) => new Option(n, n)));
    if (useExample) el("reader").value = "original";
    el("part").value = useExample ? "visible" : "all";
    el("filter").value = "wrong";
    el("msg").textContent =
      (file ? file.name : path) + " · " + data.length + " valid rows";
    el("controls").hidden = false;
    el("controls").disabled = false;
    refresh(true);
  } catch (err) {
    if (token !== request) return;
    el("controls").hidden = true;
    data = [];
    filtered = [];
    el("msg").textContent =
      err.message +
      (file ? "" : " Open predictions.csv from disk for offline use.");
  }
}
el("reader").onchange = el("reset").onclick = () => refresh(true);
el("filter").onchange =
  el("part").onchange =
  el("slider").oninput =
    () => refresh();
el("slider").onkeydown = (e) => {
  if (["ArrowRight", "ArrowUp", "ArrowLeft", "ArrowDown"].includes(e.key)) {
    e.preventDefault();
    const d = ["ArrowRight", "ArrowUp"].includes(e.key) ? 1 : -1;
    e.target.value =
      Math.min(100, Math.max(0, Math.round(+e.target.value * 100) + d)) / 100;
    refresh();
  }
};
el("slider").oninput = (e) => {
  e.target.value = Math.round(+e.target.value * 100) / 100;
  refresh();
};
el("prev").onclick = () => {
  page--;
  showRows();
};
el("next").onclick = () => {
  page++;
  showRows();
};
el("sample").onclick = () => load("predictions.csv");
el("v1").onclick = () => load("../audit.csv");
el("file").onchange = (e) => {
  const f = e.target.files[0];
  if (f) load("", f);
  e.target.value = "";
};
el("save").onclick = () => {
  const link = document.createElement("a");
  link.download = "dice-review.csv";
  link.href = URL.createObjectURL(
    new Blob([outputAudit(filtered, +el("slider").value)], {
      type: "text/csv",
    }),
  );
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
load("predictions.csv");
