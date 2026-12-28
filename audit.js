const get = (id) => document.getElementById(id);
function render(data) {
  const t = Number(get("score").value),
    subset = get("subset").value;
  get("v").value = t.toFixed(3);
  let n = 0,
    r = 0,
    w = 0;
  get("errors").replaceChildren();
  for (const [scene, a, b, c, d, p, old, g] of data) {
    if (subset && g !== subset) continue;
    n++;
    if (+p < t || [c, d].includes("obscured")) continue;
    if ((a === c && b === d) || (a === d && b === c)) {
      r++;
      continue;
    }
    w++;
    const tr = document.createElement("tr");
    for (const txt of [
      scene.slice(5),
      a + " / " + b,
      c + " / " + d,
      Number(p).toFixed(3),
    ]) {
      const td = document.createElement("td");
      td.textContent = txt;
      tr.append(td);
    }
    get("errors").append(tr);
  }
  get("right").style.width = (100 * r) / n + "%";
  get("wrong").style.width = (100 * w) / n + "%";
  get("results").textContent =
    `${r} correct · ${w} wrong · ${n - r - w} for review. Accepted ${r + w} of ${n}.${r + w ? " Accuracy on accepted pairs " + ((100 * r) / (r + w)).toFixed(1) + "%." : ""}`;
}
fetch("audit.csv")
  .then((r) => r.text())
  .then((s) => {
    const rows = s
      .trim()
      .split(/\r?\n/)
      .slice(1)
      .map((l) => l.split(","));
    if (rows.length !== 216 || rows.some((l) => l.length !== 8))
      throw Error("Invalid audit");
    for (const id of ["score", "subset"]) get(id).oninput = () => render(rows);
    render(rows);
  })
  .catch(
    () =>
      (get("results").textContent =
        "Open the published page or run a local server to load audit.csv."),
  );
