import React, { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  ChartNoAxesCombined,
  Route,
  ScanSearch,
  SlidersHorizontal,
  Store,
  FlaskConical,
  Moon,
  Sun,
  ArrowDownToLine,
  ArrowRight,
  Waypoints,
  RefreshCw,
  Presentation,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
} from "recharts";
import "./style.css";
const nav = [
  "Overview",
  "Event patterns",
  "Journeys",
  "Explanations",
  "What-if lab",
  "Retail context",
  "Model results",
];
const titles = [
  "November at a glance",
  "Event patterns",
  "Customer journeys",
  "Prediction drivers",
  "What-if lab",
  "Inventory & promotions",
  "Model results",
];
const icons = [
  LayoutDashboard,
  ChartNoAxesCombined,
  Route,
  ScanSearch,
  SlidersHorizontal,
  Store,
  FlaskConical,
];
const fmt = (n: number) => n?.toLocaleString("en-US"),
  pct = (n: number) => (n == null ? "—" : (100 * n).toFixed(1) + "%"),
  fix = (n: number) => (n == null ? "—" : n.toFixed(4));
const act = ["View", "Cart", "Purchase", "Inactive"],
  ch = ["Website", "App", "Store"];
async function api(path: string, data?: any, method = "POST") {
  const r = await fetch(
    "/" + path,
    data
      ? {
          method,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : { method: method === "DELETE" ? "DELETE" : "GET" },
  );
  if (!r.ok)
    throw Error(
      path + " returned " + r.status + ". Check the local API and database.",
    );
  return r.json();
}
function Panel({ title, children, sub = "", className = "" }: any) {
  return (
    <section className={className}>
      <h2>{title}</h2>
      {sub && <p className="mb-5">{sub}</p>}
      {children}
    </section>
  );
}
function Lines({ data, keys = ["events"], height = 250, cal = false }: any) {
  const C: any = cal ? LineChart : AreaChart;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <C data={data} margin={{ left: 0, right: 20, top: 16, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--edge)" />
        <XAxis
          dataKey="x"
          type={cal ? "number" : "category"}
          domain={cal ? [0, 1] : undefined}
          tickFormatter={cal ? pct : undefined}
          minTickGap={20}
        />
        <YAxis
          width={52}
          domain={cal ? [0, 1] : undefined}
          tickFormatter={
            cal
              ? pct
              : (v) => (v >= 1e6 ? v / 1e6 + "m" : v >= 1e3 ? v / 1e3 + "k" : v)
          }
        />
        <Tooltip
          formatter={(v: number) => (cal ? pct(v) : fmt(v))}
          contentStyle={{
            background: "var(--panel)",
            borderColor: "var(--edge)",
            borderRadius: 9,
          }}
        />
        {cal && (
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke="var(--muted)"
            strokeDasharray="4 4"
          />
        )}
        {keys.map((k: string, i: number) =>
          cal ? (
            <Line
              isAnimationActive={false}
              dot={{r:i?3:5,fill:i?"var(--green)":"#de8952"}}
              key={k}
              type="linear"
              dataKey={k}
              stroke={i ? "var(--green)" : "#de8952"}
              strokeWidth={2.5}
              connectNulls
            />
          ) : (
            <Area
              key={k}
              type="monotone"
              dataKey={k}
              stroke="var(--green)"
              strokeWidth={2.5}
              fill="var(--green)"
              fillOpacity={0.12}
            />
          ),
        )}
      </C>
    </ResponsiveContainer>
  );
}
function Bars({ values, prob = false, signed = false }: any) {
  const entries = Object.entries(values) as [string, number][],
    max = prob ? 1 : Math.max(...entries.map((x) => Math.abs(x[1])), 0.00001);
  return (
    <div className="space-y-3 mt-4">
      {entries.map(([k, v]) => (
        <div key={k}>
          <div className="flex justify-between gap-3 text-sm">
            <span className="truncate">{k}</span>
            <b>
              {signed ? (v > 0 ? "+" : "") + fix(v) : prob ? pct(v) : fmt(v)}
            </b>
          </div>
          <div className="bar">
            <div
              style={{
                width: (Math.abs(v) * 100) / max + "%",
                background: v < 0 ? "#d57d4b" : "var(--green)",
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
function Table({ cols, rows }: any) {
  return (
    <div className="overflow-auto max-h-[500px]">
      <table>
        <thead>
          <tr>
            {cols.map((c: string) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r: any[], i: number) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Overview({ a, more, go }: any) {
  const [hour, H] = useState(false);
  const bars = (k: string, l: string[]) =>
    Object.fromEntries(l.map((s, i) => [s, a[k][i]]));
  if (more)
    return (
      <div className="grid2">
        <Panel
          title="Interaction gaps"
          sub="Between consecutive events for the same customer"
        >
          <Bars
            values={bars("gaps", [
              "Same second",
              "1–59 sec",
              "1–9 min",
              "10–29 min",
              "30 min to 1 day",
              "1–7 days",
              "7 days or more",
            ])}
          />
        </Panel>
        <Panel title="Events per customer">
          <Bars
            values={bars("lengths", [
              "1",
              "2–4",
              "5–9",
              "10–19",
              "20–49",
              "50–99",
              "100+",
            ])}
          />
        </Panel>
        <Panel title="Leading categories">
          <Bars values={a.categories} />
        </Panel>
        <Panel title="Leading brands">
          <Bars values={a.brands} />
        </Panel>
        <Panel title="Price distribution" sub="As recorded in the source file">
          <Bars
            values={bars("prices", [
              "Under 10",
              "10–49.99",
              "50–99.99",
              "100–249.99",
              "250–499.99",
              "500–999.99",
              "1,000+",
            ])}
          />
        </Panel>
        <Panel
          title="Next event by current action"
          sub="All observed transitions across the month"
        >
          <Table
            cols={["From", ...act.slice(0, 3)]}
            rows={act.slice(0, 3).map((s, i) => {
              let r = a.transitions.slice(i * 3, i * 3 + 3);
              return [
                s,
                ...r.map((v: number) =>
                  pct(v / r.reduce((a: number, b: number) => a + b)),
                ),
              ];
            })}
          />
          <h2 className="mt-8">Test labels</h2>
          <Bars
            values={Object.fromEntries(
              act.map((k, i) => [k, a.splits.test[i]]),
            )}
          />
        </Panel>
      </div>
    );
  return (
    <>
      <div className="stats">
        {[
          ["Events", a.raw],
          ["Customers", a.customers],
          ["Sessions", a.sessions],
          ["Products", a.products],
        ].map(([k, n]) => (
          <section key={k}>
            <p>{k}</p>
            <strong>{fmt(n)}</strong>
          </section>
        ))}
      </div>
      <div className="grid2 wide">
        <Panel
          title="Interaction volume"
          sub={hour ? "Hourly totals in UTC" : "Daily totals in November 2019"}
        >
          <div className="toggle">
            <button className={!hour ? "active" : ""} onClick={() => H(false)}>
              Day
            </button>
            <button className={hour ? "active" : ""} onClick={() => H(true)}>
              Hour
            </button>
          </div>
          <Lines
            data={(hour ? a.hourly : a.daily).map(
              (events: number, i: number) => ({
                x: hour ? i + ":00" : i + 1,
                events,
              }),
            )}
          />
        </Panel>
        <Panel title="Event mix" sub="Observed activity">
          <Bars values={a.types} />
          <p className="mt-6">
            {pct(a.types.view / a.raw)} of recorded events are views. Macro F1
            gives each target class equal weight.
          </p>
        </Panel>
      </div>
      <div className="grid2">
        <Panel
          title="Customer reach"
          sub="Distinct customers at each stage, regardless of order"
        >
          <Bars
            values={{
              Viewed: a.views_users,
              "Added to cart": a.cart_users,
              Purchased: a.buyers,
            }}
          />
        </Panel>
        <Panel title="Return behaviour">
          <Table
            cols={["Measure", "Rate"]}
            rows={[
              [
                "Cart sessions without a purchase",
                pct(a.abandoned / a.sessions_cart),
              ],
              [
                "Customers active on multiple days",
                pct(a.retained / a.customers),
              ],
              ["Buyers with repeat purchase events", pct(a.repeat / a.buyers)],
            ]}
          />
          <button className="link" onClick={() => go(2)}>
            Explore individual journeys <ArrowRight size={15} />
          </button>
        </Panel>
      </div>
    </>
  );
}
function Results({ d }: any) {
  const [tab, T] = useState(0),
    [model, M] = useState("B-full"),
    [head, H] = useState("channel");
  const r = d.metrics.find((z: any) => z.name === model),
    m = r[head],
    s = r.switch,
    full = d.metrics.find((z: any) => z.name === "B-full");
  const cal = ["before", "after"]
    .flatMap((key, i) =>
      (i ? m : m.before).curve
        .filter((v: any) => v[0])
        .map((v: any) => ({ x: v[1], [key]: v[2] })),
    )
    .sort((a, b) => a.x - b.x);
  const labels = head === "action" ? act : ch;
  return (
    <>
      <div className="chips">
        {["Comparison", "Ablations", "Switches", "Calibration", "Training"].map(
          (s, i) => (
            <button
              key={s}
              className={tab === i ? "active" : ""}
              onClick={() => T(i)}
            >
              {s}
            </button>
          ),
        )}
      </div>
      {tab === 0 && (
        <Panel
          title="Held-out performance"
          sub="A uses observed events. B adds simulated channels and retail context. All models share the same test anchors."
        >
          <Table
            cols={[
              "Model",
              "Action F1",
              "Channel F1",
              "Switch F1",
              "Action accuracy",
              "CPU ms",
            ]}
            rows={d.metrics
              .filter((r: any) => !r.name.includes("no_"))
              .map((r: any) => [
                r.name,
                fix(r.action.macro_f1),
                fix(r.channel?.macro_f1),
                fix(r.switch?.all.f1),
                pct(r.action.accuracy),
                fix(r.latency_ms),
              ])}
          />
        </Panel>
      )}
      {tab === 1 && (
        <Panel
          title="Feature removal in B"
          sub="Differences in macro F1 relative to the full simulated model"
        >
          <Table
            cols={[
              "Variant",
              "Action Δ",
              "Channel Δ",
              "Switch Δ",
              "Online to store Δ",
            ]}
            rows={d.metrics
              .filter(
                (r: any) => r.name.startsWith("B-no") || r.name === "B-order",
              )
              .map((r: any) => [
                r.name,
                fix(r.action.macro_f1 - full.action.macro_f1),
                fix(r.channel.macro_f1 - full.channel.macro_f1),
                fix(r.switch.all.f1 - full.switch.all.f1),
                fix(r.switch.online_store.f1 - full.switch.online_store.f1),
              ])}
          />
        </Panel>
      )}
      {tab === 2 && (
        <Panel
          title="Simulated channel changes"
          sub="B-full, conditional on another event. Each threshold maximises validation F1 for that task."
        >
          <Table
            cols={[
              "Direction",
              "Actual",
              "Mean probability",
              "Precision",
              "Recall",
              "F1",
              "Cutoff",
            ]}
            rows={Object.entries(full.switch).map(([k, v]: any) => [
              k.replace("_", " to "),
              fmt(v.positive),
              pct(v.probability),
              pct(v.precision),
              pct(v.recall),
              fix(v.f1),
              pct(v.threshold),
            ])}
          />
        </Panel>
      )}
      {(tab === 3 || tab === 0) && (
        <>
          <div className="chips mt-6">
            <select
              aria-label="Model"
              value={model}
              onChange={(e) => {
                M(e.target.value);
                if (e.target.value.startsWith("A")) H("action");
              }}
            >
              {d.metrics.map((r: any) => (
                <option key={r.name}>{r.name}</option>
              ))}
            </select>
            <button
              className={head === "action" ? "active" : ""}
              onClick={() => H("action")}
            >
              Action
            </button>
            {s && (
              <button
                className={head === "channel" ? "active" : ""}
                onClick={() => H("channel")}
              >
                Simulated channel
              </button>
            )}
          </div>
          <div className="grid2">
            <Panel
              title="Reliability"
              sub="Confidence vs accuracy. Orange shows raw scores and green shows calibrated scores."
            >
              <Lines cal data={cal} keys={["before", "after"]} />
              <Table
                cols={["Metric", "Before", "After"]}
                rows={["ece", "logloss", "brier"].map((k) => [
                  k,
                  fix(m.before[k]),
                  fix(m[k]),
                ])}
              />
            </Panel>
            <Panel
              title="Confusion matrix"
              sub="Rows show actual labels and columns show predictions."
            >
              <Table
                cols={["Actual", ...labels]}
                rows={m.confusion.map((r: number[], i: number) => [
                  labels[i],
                  ...r.map(fmt),
                ])}
              />
              <Bars
                prob
                values={Object.fromEntries(
                  labels.map((s, i) => [s + " F1", m.per_class[i]]),
                )}
              />
              <p className="mt-4">
                Temperature {fix(m.temperature)}. Confidence threshold{" "}
                {m.threshold > 1 ? "unmet" : pct(m.threshold)}. Coverage{" "}
                {pct(m.coverage)}.
              </p>
            </Panel>
          </div>
        </>
      )}
      {tab === 4 && (
        <Panel
          title="Training history"
          sub="One row per full epoch. Loss includes the masked channel objective for B."
        >
          <Table
            cols={[
              "Model",
              "Epoch",
              "Loss",
              "Validation loss",
              "Action F1",
              "Channel F1",
              "Seconds",
              "Rows/s",
            ]}
            rows={Object.entries(d.training).flatMap(([k, h]: any) =>
              h.map((v: any) => [
                k,
                v.epoch,
                fix(v.train_loss),
                fix(v.val_loss),
                fix(v.action_f1),
                fix(v.channel_f1),
                v.seconds.toFixed(1),
                fmt(Math.round(v.rows_sec)),
              ]),
            )}
          />
        </Panel>
      )}
    </>
  );
}
function Customer({ users, id, set, tab }: any) {
  const [q, Q] = useState(""),
    [mode, E] = useState("B"),
    [d, D] = useState<any>(),
    [cfg, C] = useState<any>(),
    [res, R] = useState<any>(),
    [err, F] = useState(""),
    [busy, L] = useState(false);
  const [refresh, bump] = useState(0);
  const experiment = tab === 4 ? "B" : mode;
  useEffect(() => {
    let ok = true;
    D(null);
    R(null);
    F("");
    L(false);
    const req = { id, experiment };
    Promise.all([
      api("customers/" + id + "/journey"),
      api("predict", req),
      tab === 3 ? api("explain", req) : null,
    ])
      .then(([j, p, e]) => {
        if (ok) {
          D({ j, p, e });
          C(j.sim_context);
        }
      })
      .catch((e) => ok && F(e.message));
    return () => {
      ok = false;
    };
  }, [id, experiment, tab, refresh]);
  const opts = users.filter(
    (v: any) =>
      v.id.includes(q.toLowerCase()) ||
      v.brand?.toLowerCase().includes(q.toLowerCase()),
  );
  const { j, p, e } = d || {};
  async function saveScenario(reset: boolean) {
    L(true);
    try {
      const { km, ...fields } = cfg;
      await api(
        "inventory/scenario" + (reset ? "/" + id : ""),
        reset ? undefined : { id, ...fields },
        reset ? "DELETE" : "PUT",
      );
      bump((n) => n + 1);
    } catch (e: any) {
      F(e.message);
    } finally {
      L(false);
    }
  }
  async function run() {
    L(true);
    F("");
    const { km, ...change } = cfg;
    try {
      R(await api("counterfactual", { id, ...change }));
    } catch (e: any) {
      F(e.message);
    } finally {
      L(false);
    }
  }
  return (
    <>
      <div className="chips">
        <input
          aria-label="Search"
          placeholder="Search ID or brand"
          value={q}
          onChange={(e) => Q(e.target.value)}
        />
        <select
          aria-label="Customer"
          value={opts.some((v: any) => v.id === id) ? id : ""}
          onChange={(e) => set(e.target.value)}
        >
          <option value="" disabled>
            Choose customer
          </option>
          {opts.map((v: any) => (
            <option key={v.id} value={v.id}>
              {v.id} / {v.brand || "Unknown"}
            </option>
          ))}
        </select>
        <p>{opts.length} histories</p>
        {tab !== 4 &&
          ["A", "B"].map((k, i) => (
            <button
              className={mode === k ? "active" : ""}
              key={k}
              onClick={() => E(k)}
            >
              {i ? "B · Simulated" : "A · Observed"}
            </button>
          ))}
      </div>
      <p className="mb-5">
        Selected customer {id} · Last eight events at the decision point.{" "}
        {experiment === "B" ? "Channels, stock and offers are simulated." : ""}
      </p>
      {err && <section role="alert">{err}</section>}
      {!d && !err && <p>Scoring history…</p>}
      {p && tab === 2 && (
        <div className="grid2">
          <Panel
            title="Event timeline"
            sub="Select an event to see product details. Times in UTC."
          >
            {j.events.map((v: any, i: number) => (
              <details key={i} className="event">
                <summary>
                  {act[v.action]}{" "}
                  <span>
                    {new Date(v.epoch * 1000)
                      .toISOString()
                      .slice(5, 19)
                      .replace("T", " ")}{" "}
                    {p.simulated && " / " + ch[v.sim_channel]}
                  </span>
                </summary>
                <p>
                  Product {v.product} · {v.brand || "Unknown"} ·{" "}
                  {v.category || "Unclassified"} · Price {v.price}
                </p>
              </details>
            ))}
          </Panel>
          <Panel title="Next action" sub="Calibrated seven-day prediction">
            <Bars prob values={p.action} />
            <p className="mt-3">
              {p.action_uncertain
                ? "Low confidence"
                : "Above confidence threshold"}
            </p>
            {p.simulated && (
              <>
                <h2 className="mt-6">Next channel</h2>
                <p>Conditional on another event · Switch {pct(p.switch)}</p>
                <Bars prob values={p.channel} />
                <div className="hint">{p.recommendation}</div>
              </>
            )}
          </Panel>
        </div>
      )}
      {e && tab === 3 && (
        <div className="grid2">
          <Panel
            title="Integrated Gradients"
            sub={
              "Largest contributions to " +
              e.target +
              ". Orange lowers probability and green raises it."
            }
          >
            <Bars
              signed
              values={Object.fromEntries(
                Object.entries(e.features)
                  .sort((a: any, b: any) => Math.abs(b[1]) - Math.abs(a[1]))
                  .slice(0, 10),
              )}
            />
          </Panel>
          <Panel
            title="History contributions"
            sub="Signed probability contributions in chronological order"
          >
            <Bars
              signed
              values={Object.fromEntries(
                j.events.map((v: any, i: number) => [
                  i + 1 + ". " + act[v.action] + " / " + (v.brand || v.product),
                  e.events[i],
                ]),
              )}
            />
            <p className="mt-5">
              Zero embedding and numeric baseline. Integration residual{" "}
              {fix(e.residual)}. These scores explain the model, not cause and
              effect.
            </p>
          </Panel>
        </div>
      )}
      {p && cfg && tab === 4 && (
        <div className="grid2">
          <Panel
            title="Simulated conditions"
            sub="Only the latest context changes. The observed history stays fixed."
          >
            {["stock", "discount"].map((k, i) => (
              <label key={k}>
                {i ? "Discount" : "Stock"} · {cfg[k]}
                {i ? "%" : " units"}
                <input
                  type="range"
                  min="0"
                  max={i ? 30 : 20}
                  step={i ? 5 : 1}
                  value={cfg[k]}
                  onChange={(e) => {
                    C({ ...cfg, [k]: +e.target.value });
                    R(null);
                  }}
                />
              </label>
            ))}
            {["near", "eligible", "pickup"].map((k, i) => (
              <label key={k}>
                <input
                  type="checkbox"
                  checked={cfg[k]}
                  onChange={(e) => {
                    C({ ...cfg, [k]: e.target.checked });
                    R(null);
                  }}
                />
                {
                  [
                    "Nearby store available",
                    "Offer eligible",
                    "Pickup enabled",
                  ][i]
                }
              </label>
            ))}
            <button className="active" disabled={busy} onClick={run}>
              {busy ? "Calculating…" : "Compare predictions"}
            </button>
            <div className="chips mt-4">
              <button
                disabled={busy || !res}
                onClick={() => saveScenario(false)}
              >
                Save simulation
              </button>
              <button disabled={busy} onClick={() => saveScenario(true)}>
                Restore original
              </button>
            </div>
            <p>
              Saved conditions apply to this demo customer until restored. Study
              results stay fixed.
            </p>
          </Panel>
          <Panel
            title="Store probability"
            sub="Given another event within seven days"
          >
            <strong>
              {pct(p.channel.Store)}{" "}
              {res && " → " + pct(res.modified.channel.Store)}
            </strong>
            {res && (
              <>
                <div className="hint">
                  Absolute change {(100 * res.absolute).toFixed(2)} percentage
                  points. Predicted channel {p.channel_label} →{" "}
                  {res.modified.channel_label}.
                </div>
                <Bars prob values={res.modified.channel} />
                <p className="mt-4">{res.modified.recommendation}</p>
              </>
            )}
            <p className="mt-5">
              Model scenario only. Changing these inputs cannot establish a
              causal effect.
            </p>
          </Panel>
        </div>
      )}
    </>
  );
}
function Retail({ go, set }: any) {
  const [rows, S] = useState<any[]>([]),
    [only, O] = useState(false),
    [search, Q] = useState(""),
    [error, F] = useState("");
  useEffect(() => {
    Promise.all([api("inventory"), api("promotions")])
      .then(([i, p]) =>
        S(
          i.map((v: any) => ({
            ...v,
            ...p.find((e: any) => e.customer === v.customer),
          })),
        ),
      )
      .catch((e) => F(e.message));
  }, []);
  const list = rows.filter(
    (v) =>
      (!only || (v.sim_eligible && v.sim_discount)) &&
      v.customer.includes(search),
  );
  return (
    <Panel
      title="Store snapshots"
      sub="Synthetic, customer-specific inventory and promotional eligibility. Open a customer to change the scenario."
    >
      <div className="chips">
        <input
          placeholder="Filter customer ID"
          value={search}
          onChange={(e) => Q(e.target.value)}
        />
        <button className={only ? "active" : ""} onClick={() => O(!only)}>
          Eligible offers
        </button>
        <p>{list.length} records</p>
      </div>
      {error || (
        <Table
          cols={[
            "Customer",
            "Outlet",
            "Product",
            "Units",
            "Distance",
            "Pickup",
            "Discount",
            "Eligible",
          ]}
          rows={list.map((v) => [
            <button
              className="link"
              onClick={() => {
                set(v.customer);
                go(4);
              }}
            >
              {v.customer}
            </button>,
            v.store +
              (v.override
                ? " adjusted"
                : v.preferred
                  ? " preferred"
                  : " alternate"),
            v.product,
            v.sim_stock,
            v.sim_km + " km",
            v.sim_pickup && v.sim_stock ? "Yes" : "No",
            v.sim_discount + "%",
            v.sim_eligible ? "Yes" : "No",
          ])}
        />
      )}
    </Panel>
  );
}
function App() {
  const [tab, T] = useState(0),
    [dark, B] = useState(false),
    [data, D] = useState<any>(),
    [id, I] = useState(""),
    [error, F] = useState("");
  useEffect(() => {
    Promise.all(["analytics", "model/metrics", "customers"].map((k) => api(k)))
      .then(([a, m, u]) => {
        I(
          u.find((v: any) => v.sim_channel !== 2 && v.action === 1)?.id ||
            u[0].id,
        );
        D({ a, m, u });
      })
      .catch((e) => F(e.message));
  }, []);
  return (
    <div className={dark ? "app dark" : "app"}>
      <aside>
        <div className="brand">
          <Waypoints size={28} /> Journey Lab
        </div>
        <small>RETAIL INTELLIGENCE</small>
        <nav>
          {nav.map((s, i) => {
            let Icon = icons[i];
            return (
              <button
                key={s}
                onClick={() => T(i)}
                className={tab === i ? "selected" : ""}
              >
                <Icon size={18} />
                {s}
              </button>
            );
          })}
        </nav>
        <a href="/presentation.html" target="_blank">
          <Presentation size={18} />
          Project slides
        </a>
        <footer>
          MBU / AI & ML
          <br />
          B1 · Batch 4
        </footer>
      </aside>
      <main>
        <header>
          <p>
            Research workspace <span> / </span> November 2019
          </p>
          <div className="flex gap-2">
            <a href="/export">
              <ArrowDownToLine size={16} />
              CSV
            </a>
            <button aria-label="Change theme" onClick={() => B(!dark)}>
              {dark ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>
        <h1>{titles[tab]}</h1>
        {error ? (
          <section role="alert">
            {error}
            <button onClick={() => location.reload()}>
              <RefreshCw size={16} /> Retry
            </button>
          </section>
        ) : !data ? (
          <p>Loading the study…</p>
        ) : (
          <div key={tab} className="page">
            {tab < 2 ? (
              <Overview a={data.a} more={tab} go={T} />
            ) : tab < 5 ? (
              <Customer users={data.u} id={id} set={I} tab={tab} />
            ) : tab === 5 ? (
              <Retail go={T} set={I} />
            ) : (
              <Results d={data.m} />
            )}
          </div>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
