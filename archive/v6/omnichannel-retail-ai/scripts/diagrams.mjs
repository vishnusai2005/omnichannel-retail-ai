import { instance } from "../.local/node_modules/@viz-js/viz/dist/viz.js";
import fs from "node:fs";
const v = await instance();
for (let [name, body] of Object.entries({
  system:
    '"November CSV" -> "PySpark" -> "Parquet" -> "Polars + Numba"; "Polars + Numba" -> "PyTorch on MPS" -> "Weights and calibration" -> "FastAPI"; "Polars + Numba" -> "PostgreSQL gallery" -> "FastAPI" [dir=both]; "FastAPI" -> "Captum" [dir=both]; "FastAPI" -> "React dashboard" [dir=both]',
  data: '"UTC events" -> "64 customer partitions" -> "Ordered prefixes"; "Ordered prefixes" -> "A   Observed features"; "Ordered prefixes" -> "Seeded context" -> "B   Simulated channels"; "A   Observed features" -> "Chronological splits"; "B   Simulated channels" -> "Chronological splits"; "Chronological splits" -> "Train"; "Chronological splits" -> "Validate"; "Chronological splits" -> "Test"',
  model:
    '"Event and item embeddings" -> Sum; "Numeric projection" -> Sum; "Learned positions" -> Sum; Sum -> "Masked attention\n2 heads, width 24" -> "Residual MLP\nGELU, width 64" -> "Last valid token"; "Last valid token" -> "Shared MLP"; "64 history measures" -> "Shared MLP"; "Shared MLP" -> "Action-specific classifier" -> "4 actions"; "Stock, offer, channel" -> "Fitted stay or redraw model" -> "3 channels (B)"; "3 channels (B)" -> "1 minus stay probability"',
  database:
    "customers -> sessions -> events; products -> events; customers -> journeys; customers -> journey_context; customers -> scenarios; customers -> inventory; stores -> inventory; products -> inventory; customers -> promotions; customers -> predictions -> recommendations; versions -> predictions; versions -> explanations; customers -> explanations",
})) {
  const dot =
    "digraph G {rankdir=" +
    (name === "database" ? "LR" : "TB") +
    '; graph [pad=.15,ranksep=.32,nodesep=.23,bgcolor="transparent"]; node [shape=box,style="filled,rounded",fillcolor="#e2f4ed",color="#7db7ad",fontcolor="#13393e",fontname="Helvetica",fontsize=13,margin=".18,.11"]; edge [color="#45686e",arrowsize=.65];' +
    body.replaceAll("\n", "\\n") +
    ";}";
  fs.writeFileSync("docs/" + name + ".dot", dot);
  fs.writeFileSync(
    "docs/" + name + ".svg",
    v.renderString(dot, { format: "svg" }),
  );
}
