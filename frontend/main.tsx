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
  FileText,
  ArrowUpRight,
  Eye,
  ShoppingBag,
  ShoppingCart,
  ChevronRight,
  CircleCheck,
  Clock3,
  UsersRound,
  Package,
  MousePointer2,
  CalendarDays,
  ChevronLeft,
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
  "Stores & offers",
  "Model results",
  "Cart review",
];
const titles = [
  "How people shopped in November",
  "Event patterns",
  "Customer journeys",
  "Why this prediction?",
  "What if the offer changed?",
  "Inventory & promotions",
  "Model results",
  "Cart prediction across two months",
];
const icons = [
  LayoutDashboard,
  ChartNoAxesCombined,
  Route,
  ScanSearch,
  SlidersHorizontal,
  Store,
  FlaskConical,
  ShoppingCart,
];
const fmt = (n: number) => n?.toLocaleString("en-US"),
  pct = (n: number) => (n == null ? "—" : (100 * n).toFixed(1) + "%"),
  fix = (n: number) => (n == null ? "—" : n.toFixed(4));
const describe = (a: string) =>
  ({
    View: "view a product",
    Cart: "add an item to the cart",
    Purchase: "make a purchase",
    Inactive: "have no further activity for seven days",
  })[a] || a;
const when = (s: number) =>
  s < 1
    ? "in the same second"
    : s < 60
      ? s + " seconds later"
      : s < 3600
        ? Math.floor(s / 60) + " min later"
        : s < 86400
          ? Math.floor(s / 3600) + " hr later"
          : (s / 86400).toFixed(1) + " days later";
const displayTime = (epoch: number) =>
  new Date(epoch * 1000).toLocaleString("en-GB", {
    timeZone: "UTC",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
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
      r.status === 404
        ? "We couldn’t find that record. Try a different customer."
        : "Couldn’t load this view. Check that the local server is running and try again.",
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
function Lines({
  data,
  keys = ["events"],
  height = 250,
  cal = false,
  focus = null,
  onPick,
}: any) {
  const C: any = cal ? LineChart : AreaChart;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <C
        data={data}
        onClick={(e: any) => {
          if (onPick && e?.activeLabel != null) onPick(e.activeLabel);
        }}
        margin={{ left: 0, right: 20, top: 16, bottom: 0 }}
      >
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
        {focus !== null && (
          <ReferenceLine
            x={focus}
            stroke="var(--green)"
            strokeDasharray="4 4"
          />
        )}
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
              dot={{ r: i ? 3 : 5, fill: i ? "var(--green)" : "#de8952" }}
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
              {signed
                ? (v > 0 ? "+" : "") + (100 * v).toFixed(2) + " pp"
                : prob
                  ? pct(v)
                  : fmt(v)}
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
  const peak = a.daily.indexOf(Math.max(...a.daily));
  const [day, pick] = useState(peak + 1);
  const vs = (a.daily[day - 1] / (a.raw / 30) - 1) * 100;
  const peakHour = a.hourly.indexOf(Math.max(...a.hourly));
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
      <div className="intro">
        <div>
          <p>
            Of the {fmt(a.customers)} shoppers who visited,{" "}
            <b>{pct(a.buyers / a.customers)}</b> made a purchase. The busiest
            day was {peak + 1} November.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="active" onClick={() => go(2)}>
            Explore a journey <ArrowRight size={16} />
          </button>
          <button onClick={() => go(7)}>
            Compare December <CalendarDays size={16} />
          </button>
        </div>
      </div>
      <div className="stats">
        {[
          ["Events", a.raw],
          ["Customers", a.customers],
          ["Sessions", a.sessions],
          ["Products", a.products],
        ].map(([k, n], i) => (
          <section key={k}>
            <p className="kpi">
              {k}
              {React.createElement(
                [MousePointer2, UsersRound, CalendarDays, Package][i],
                { size: 17 },
              )}
            </p>
            <strong>{fmt(n)}</strong>
          </section>
        ))}
      </div>
      <div className="grid2 wide">
        <Panel
          title="Shopping activity"
          sub={
            hour
              ? "Across the month, by hour in UTC"
              : "Select a day to compare it with a typical day."
          }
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
            focus={hour ? null : day}
            onPick={hour ? null : pick}
            data={(hour ? a.hourly : a.daily).map(
              (events: number, i: number) => ({
                x: hour ? i + ":00" : i + 1,
                events,
              }),
            )}
          />
          {hour ? (
            <p>
              The busiest hour started at {peakHour}:00 UTC, with{" "}
              {fmt(a.hourly[peakHour])} events across the month.
            </p>
          ) : (
            <div className="dayline">
              <button
                aria-label="Previous day"
                onClick={() => pick(day === 1 ? 30 : day - 1)}
              >
                <ChevronLeft size={15} />
              </button>
              <p>
                <b>{day} Nov</b> · {fmt(a.daily[day - 1])} events ·{" "}
                {Math.abs(vs).toFixed(0)}% {vs > 0 ? "above" : "below"} average
              </p>
              <button
                aria-label="Next day"
                onClick={() => pick(day === 30 ? 1 : day + 1)}
              >
                <ChevronRight size={15} />
              </button>
            </div>
          )}
        </Panel>
        <Panel title="What shoppers did" sub="All recorded actions in November">
          <div className="mix">
            {["view", "cart", "purchase"].map((k, i) => (
              <div key={k}>
                <i
                  style={{
                    background: ["var(--green)", "#6897bc", "#e99f61"][i],
                  }}
                />
                <span>
                  {["Product views", "Cart additions", "Purchases"][i]}
                </span>
                <b>{fmt(a.types[k])}</b>
              </div>
            ))}
            <div className="strip">
              {["view", "cart", "purchase"].map((k, i) => (
                <span
                  key={k}
                  style={{
                    width: pct(a.types[k] / a.raw),
                    background: ["var(--green)", "#6897bc", "#e99f61"][i],
                  }}
                />
              ))}
            </div>
          </div>
          <p className="mt-6">
            Shoppers viewed products{" "}
            {Math.round(a.types.view / a.types.purchase)} times for every
            purchase event. A shopper can appear in all three counts.
          </p>
        </Panel>
      </div>
      <div className="grid2">
        <Panel
          title="How far shoppers got"
          sub="Each shopper counts once per row. A purchase can appear without a recorded cart addition."
        >
          <Bars
            values={{
              Viewed: a.views_users,
              "Added to cart": a.cart_users,
              Purchased: a.buyers,
            }}
          />
        </Panel>
        <Panel title="Visits and repeat purchases">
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
function Benchmarks({ d }: any) {
  const find = (tag: string) =>
    d.metrics.find((m: any) => m.name === tag).action;
  const now = find(d.selected.A),
    v3 = find("A-v3"),
    v4 = find("A-v4");
  const span = (k: string, b: string, scale = 1) =>
    d.intervals[k][b]
      .filter((_: number, i: number) => i !== 1)
      .map(
        (v: number) =>
          (v > 0 ? "+" : "") + (v * scale).toFixed(scale === 1 ? 4 : 2),
      )
      .join(" to ");
  return (
    <section className="benchmarks">
      <h2>Did we meet both goals?</h2>
      <p>
        We used the same {fmt(now.n)} forecasts for both scores. Each prediction
        is the most likely action.{" "}
        {Math.floor(now.n * 0.7104) >= Math.round(now.n * now.accuracy) && (
          <>
            We needed{" "}
            {fmt(
              Math.floor(now.n * 0.7104) + 1 - Math.round(now.n * now.accuracy),
            )}{" "}
            more correct predictions to exceed 71.04%.
          </>
        )}
      </p>
      <div className="benchmarkRows">
        {[
          ["Accuracy", now.accuracy, v3.accuracy, "v3"],
          ["Action macro F1", now.macro_f1, v4.macro_f1, "v4"],
        ].map(([label, value, baseline, version]: any, i) => {
          const format = (v: number) =>
            i ? fix(v) : (100 * v).toFixed(2) + "%";
          const ok = i ? value >= baseline : value > baseline;
          return (
            <div key={label}>
              <p>{label}</p>
              <strong>{format(value)}</strong>
              <span className={ok ? "increase" : "decrease"}>
                {ok ? "Met" : "Below target"}
              </span>
              <p>
                {i ? "Keep at least " : "Beat "}
                {format(baseline)} from {version}
              </p>
              <details className="footnote">
                <summary>How certain is the difference?</summary>
                <p>
                  The 95% interval for the change from {version} is{" "}
                  {span(i ? "A_action" : "A_accuracy", version, i ? 1 : 100)}
                  {i ? "" : " percentage points"}. It reflects variation across
                  customer groups on these dates. December results appear in
                  Cart review.
                </p>
              </details>
            </div>
          );
        })}
      </div>
    </section>
  );
}
function RetailTests() {
  const [store, setStore] = useState("ga4");
  const [data, setData] = useState<any>();
  const [error, setError] = useState("");
  const [raw, showRaw] = useState(false);
  useEffect(() => {
    api("retail-tests")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);
  if (!data) return <p>{error || "Loading retail tests…"}</p>;
  const d = data[store],
    m = d.models.Context,
    c = d.models.Core,
    google = store === "ga4",
    evidence = d.availability[google ? "purchase" : "cart"];
  const pct2 = (v: number) => (v * 100).toFixed(2) + "%";
  const diff = (v: number) => (v > 0 ? "+" : "") + (100 * v).toFixed(2);
  const names: any = {
    Context: "Context Transformer",
    Core: "Core actions only",
    GRU: "GRU with context",
    Order: "Event order only",
    Majority: "Most frequent class",
    Markov: "Markov chain",
    Logistic: "Logistic regression",
  };
  const measures = (a: any) => [a.accuracy, a.macro, a.cart, a.classes[2].f1];
  return (
    <>
      <div className="intro" style={{ marginTop: 0 }}>
        <p>
          <b>Can richer interactions improve the next forecast?</b> We retrained
          and tested the models separately at each store. Each forecast covers four
          outcomes, including seven days of inactivity. These stores are
          separate from the marketplace in Journeys.
        </p>
        <a href="/study/retail" target="_blank" rel="noreferrer">
          Study report <ArrowUpRight size={16} />
        </a>
      </div>
      <div className="chips">
        {[
          ["ga4", "Google Merchandise Store"],
          ["cosmetics", "Cosmetics store"],
        ].map(([key, label]) => (
          <button
            key={key}
            className={store === key ? "active" : ""}
            onClick={() => setStore(key)}
          >
            {label}
          </button>
        ))}
        <p>
          {google ? "January 1–23, 2021" : "February 1–21, 2020"} · {fmt(d.n)}{" "}
          forecasts
        </p>
      </div>
      <div className="stats">
        {["Accuracy", "Macro F1", "Cart F1", "Purchase F1"].map((label, i) => (
          <section key={label}>
            <p>{label}</p>
            <strong>{pct2(measures(m)[i])}</strong>
            <p>{diff(measures(m)[i] - measures(c)[i])} pts vs. core</p>
          </section>
        ))}
      </div>
      <Panel
        title={
          m.passes ? "Both scores exceeded 90%" : "The 90% goal remains unmet"
        }
        sub={
          google
            ? "Google’s obfuscated sample includes searches, selections, checkout steps, engagement, device and traffic source. It can contain inconsistent identifiers."
            : "The cosmetics store records cart removals and individual items. We derived recent removal counts and a basket estimate. There is no verified live basket snapshot."
        }
      >
        <Table
          cols={[
            "Model",
            "Accuracy",
            "Macro F1",
            "Cart F1",
            "Purchase F1",
            "False carts",
          ]}
          rows={Object.keys(names).map((k) => {
            const alt = raw && d.models[k + " raw"];
            const r = alt || d.models[k];
            return [names[k], ...measures(r).map(pct2), fmt(r.classes[1].fp)];
          })}
        />
        <div className="toolbar mt-4">
          <button onClick={() => showRaw(!raw)}>
            {raw ? "Show adjusted scores" : "Show raw scores"}
          </button>
          <p>
            {raw ? "Highest model score" : "Validation-adjusted decisions"} ·
            Majority and Markov stay fixed
          </p>
        </div>
        <p className="hint">
          The cards show the adjusted Context Transformer. Its macro F1 changed
          by {diff(m.macro - c.macro)} points against the matched control. The
          95% interval was {diff(d.intervals.Core.macro[0])} to{" "}
          {diff(d.intervals.Core.macro[1])} points.
        </p>
      </Panel>
      <Panel
        title="Where the forecasts went wrong"
        className="mt-5"
        sub="Adjusted Context Transformer · Each class contributes a quarter of macro F1."
      >
        <Table
          cols={[
            "Class",
            "Recorded",
            "Precision",
            "Recall",
            "F1",
            "False alerts",
            "Missed",
          ]}
          rows={m.classes.map((v) => [
            v.label,
            fmt(v.support),
            pct2(v.precision),
            pct2(v.recall),
            pct2(v.f1),
            fmt(v.fp),
            fmt(v.fn),
          ])}
        />
        <p className="hint">
          {fmt(m.matrix[1][0])} cart additions were mistaken for views.{" "}
          {fmt(m.matrix[0][1])} views triggered a false cart alert. The model
          identified {fmt(m.classes[2].tp)} of {fmt(m.classes[2].support)} purchases.
        </p>
      </Panel>
      <Panel
        className="mt-5"
        title="What was known at forecast time?"
        sub="Validation period · Signals that arrived later were excluded from the model."
      >
        <p>
          {google
            ? `Of ${fmt(evidence.n)} next purchases, ${fmt(evidence.earlier)} had an earlier checkout, shipping or payment step. In ${fmt(evidence.later_only)}, the first such step came after the forecast. The next data to test are delivery fees and stock information already shown to shoppers.`
            : `Of ${fmt(evidence.n)} next cart additions, ${fmt(evidence.earlier)} had an earlier removal. Only ${fmt(evidence.recent)} had one in the previous 30 minutes. Recording the actual basket and selected variant could help test whether an item is being reconsidered.`}
        </p>
      </Panel>
      <div className="grid2 mt-5">
        <Panel
          title="Why timestamps matter"
          sub="At the forecast time we used only the current action and earlier history. The primary label is the first core action at a later timestamp."
        >
          <Table
            cols={["Next action", "Accuracy", "Macro F1"]}
            rows={[
              ["Strictly later", pct2(m.accuracy), pct2(m.macro)],
              [
                "By file order",
                pct2(d.timing.old_order.accuracy),
                pct2(d.timing.old_order.macro),
              ],
            ]}
          />
          <p className="hint">
            File order changes {fmt(d.changed)} outcomes. Both rows use the same
            predictions.
          </p>
        </Panel>
        <Panel
          title="How the test was protected"
          sub={
            fmt(d.features.counts.train) +
            " training decisions · " +
            fmt(d.features.counts.validation) +
            " validation decisions"
          }
        >
          <p>
            Each split includes a full week of follow-up. We froze the model
            weights and class adjustments before evaluating either test period.
            We verified every label and replayed {fmt(d.verified.replayed)}{" "}
            histories at this store.
          </p>
          <a href="/export/retail" className="mt-5 inline-flex gap-2">
            <ArrowDownToLine size={16} />
            Download class results
          </a>
        </Panel>
      </div>
    </>
  );
}

function JanuaryResults() {
  const [report, update] = useState<any>();
  const [error, fail] = useState("");
  const [reference, choose] = useState("Control");
  const [showAll, show] = useState(false);
  useEffect(() => {
    api("january")
      .then(update)
      .catch((e) => fail(e.message));
  }, []);
  if (!report) return <p>{error || "Loading the January study…"}</p>;
  const all = report.models,
    current = all.Expanded,
    base = all[reference];
  const pp = (x: number) => (x * 100).toFixed(2) + "%";
  const points = (x: number) => (x > 0 ? "+" : "") + (x * 100).toFixed(2);
  const names: any = {
    Control: "Without extra history",
    "Control raw": "Without extra history · raw",
    Expanded: "With extra history",
    "Expanded raw": "With extra history · raw",
    "Previous Transformer": "Earlier retrained Transformer",
    "Previous GRU": "Earlier retrained GRU",
    "A-v6": "Report standard · v6",
    "A-majority": "Always View",
    "A-linear": "Logistic regression",
    "A-gru": "Original GRU",
    "A-markov": "Markov chain",
    "A-order": "Event-order Transformer",
    "A-full": "Original context Transformer",
  };
  const rows = showAll
    ? Object.keys(all)
    : [
        "Expanded",
        "Expanded raw",
        "Control",
        "Previous Transformer",
        "Previous GRU",
        "A-v6",
        "A-majority",
      ];
  const stats = (m: any) => [m.accuracy, m.macro, m.cart, m.classes[2].f1];
  const tg = report.intervals[reference];
  return (
    <>
      <div className="intro" style={{ marginTop: 0 }}>
        <p>
          <b>January 22–23, 2020</b> · {fmt(report.n)} decisions. We trained on
          November and December, then froze both models before scoring January.
          Each prediction covers the next seven days. Journeys still uses the
          earlier model.
        </p>
        <a href="/study/january" target="_blank" rel="noreferrer">
          January report <ArrowUpRight size={16} />
        </a>
      </div>
      <div className="toolbar">
        <h2>
          {current.passes
            ? "Both scores exceeded 90%"
            : "The model fell short of the 90% goal"}
        </h2>
        <label>
          Compare with{" "}
          <select
            aria-label="January reference"
            value={reference}
            onChange={(e) => choose(e.target.value)}
          >
            {Object.keys(report.intervals).map((k) => (
              <option key={k} value={k}>
                {names[k]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="stats">
        {["Accuracy", "Macro F1", "Cart F1", "Purchase F1"].map((key, i) => (
          <section key={key}>
            <p>{key}</p>
            <strong>{pp(stats(current)[i])}</strong>
            <p>
              {points(stats(current)[i] - stats(base)[i])} percentage points
            </p>
          </section>
        ))}
      </div>
      <Panel
        title="How much did the extra history help?"
        sub="The control uses the same architecture and training data with 40 new inputs switched off. The other models used earlier training periods."
      >
        <Table
          cols={[
            "Model or rule",
            "Accuracy",
            "Macro F1",
            "Cart F1",
            "Purchase F1",
            "False carts",
          ]}
          rows={rows.map((k) => [
            names[k] || k,
            ...stats(all[k]).map(pp),
            fmt(all[k].classes[1].fp),
          ])}
        />
        <div className="toolbar mt-4">
          <button onClick={() => show(!showAll)}>
            {showAll
              ? "Show key comparisons"
              : "Show all " + Object.keys(all).length + " comparisons"}
          </button>
        </div>
        <p className="hint">
          Compared with {names[reference]}, the 95% interval for the change in
          macro F1 runs from {points(tg.macro[0])} to {points(tg.macro[1])}{" "}
          percentage points. We resampled groups of shoppers 2,000 times. Raw
          uses the highest model score. Adjustments were chosen on December
          data.
        </p>
      </Panel>
      <Panel
        className="mt-5"
        title="Which outcomes were missed?"
        sub="We kept all four outcomes. Each has the same weight in macro F1."
      >
        <Table
          cols={[
            "Outcome",
            "Recorded",
            "Precision",
            "Recall",
            "F1",
            "False alerts",
            "Missed",
          ]}
          rows={current.classes.map((c) => [
            c.label,
            fmt(c.support),
            pp(c.precision),
            pp(c.recall),
            pp(c.f1),
            fmt(c.fp),
            fmt(c.fn),
          ])}
        />
        <p className="hint">
          {fmt(current.matrix[1][0])} cart additions were mistaken for views. In
          the opposite direction, {fmt(current.matrix[0][1])} views triggered a
          cart alert.
        </p>
      </Panel>
      <div className="grid2 mt-5">
        <Panel
          title="Who had a prior history?"
          sub="A customer counts as returning if the same identifier was present in December."
        >
          <Table
            cols={["Group", "Decisions", "Macro F1", "Control F1"]}
            rows={["previous month", "no previous month"].map((k, i) => {
              const g = report.groups[k];
              return [
                i ? "No match" : "Returning",
                fmt(g.Expanded.classes.reduce((v, c) => v + c.support, 0)),
                pp(g.Expanded.macro),
                pp(g.Control.macro),
              ];
            })}
          />
        </Panel>
        <Panel
          title="What to collect next"
          sub="Test earlier product selections, open cart contents, checkout steps, stock and shipping fees. Use only values recorded before the prediction. No improvement is guaranteed."
        >
          <a href="/export/signals">
            <ArrowDownToLine size={16} /> Data collection checklist
          </a>
        </Panel>
      </div>
    </>
  );
}

function RefitResults() {
  const [data, setData] = useState<any>(null);
  const [period, setPeriod] = useState("Dec 13–14");
  const [error, setError] = useState("");
  useEffect(() => {
    api("refit")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);
  if (!data) return <p>{error || "Loading the retraining study…"}</p>;
  const windowData = data[period],
    rows = windowData.models;
  const refit = rows.Transformer,
    base = rows["A-v6"];
  const percent = (v: number) => (v * 100).toFixed(2) + "%";
  const change = (v: number) => (v > 0 ? "+" : "") + (100 * v).toFixed(2);
  const countChange = (field: string) => {
    const n = refit.classes[1][field] - base.classes[1][field];
    return n === 0
      ? "the same number of"
      : fmt(Math.abs(n)) + (n < 0 ? " fewer" : " more");
  };
  const candidates = [
    ["Transformer", "Retrained Transformer · adjusted"],
    ["Transformer raw", "Retrained Transformer · raw"],
    ["GRU", "Retrained GRU · adjusted"],
    ["GRU raw", "Retrained GRU · raw"],
    ["Joint", "Earlier joint rule"],
    ["A-v6", "Report · standard"],
    ["cart_rule", "Report · cart review"],
    ["A-majority", "Always predict View"],
    ["A-markov", "Markov chain"],
    ["A-linear", "Logistic regression"],
    ["A-gru", "Original GRU"],
    ["A-order", "Event-order Transformer"],
    ["A-full", "Original Context Transformer"],
    ["A-v3", "Transformer v3"],
    ["A-v3_gru", "GRU v3"],
    ["A-v4", "Transformer v4"],
    ["A-v4_gru", "GRU v4"],
    ["A-v6_gru", "GRU v6"],
  ].filter(([key]) => rows[key]);
  return (
    <>
      <div className="intro" style={{ marginTop: 0 }}>
        <p>
          <b>Next action within seven days.</b> We retrained both networks with
          more recent November examples. Each forecast counts, including seven
          days without activity. Individual forecasts in Journeys still use the
          original model.
        </p>
        <a href="/study/updated" target="_blank" rel="noreferrer">
          Updated report <ArrowUpRight size={16} />
        </a>
      </div>
      <div className="chips">
        {Object.keys(data).map((p) => (
          <button
            key={p}
            className={p === period ? "active" : ""}
            onClick={() => setPeriod(p)}
          >
            {p}
          </button>
        ))}
        <p>
          {fmt(windowData.n)} decisions ·{" "}
          {period === "Dec 13–14"
            ? "New evaluation window"
            : "Repeated benchmark"}{" "}
          · 2019
        </p>
      </div>
      <div className="stats">
        {[
          ["Accuracy", refit.accuracy, base.accuracy],
          ["Macro F1", refit.macro, base.macro],
          ["Cart F1", refit.cart, base.cart],
          ["Purchase F1", refit.classes[2].f1, base.classes[2].f1],
        ].map(([label, now, prev]) => (
          <section key={label}>
            <p>{label}</p>
            <strong>{percent(now)}</strong>
            <p>{change(now - prev)} pts vs. standard</p>
          </section>
        ))}
      </div>
      <Panel
        title="Did both scores reach 90%?"
        sub={
          (refit.met ? "Yes. " : "No. ") +
          "The main result uses the adjusted Transformer. We chose the score adjustments on separate November shoppers. Raw predictions use the highest model score."
        }
      >
        <Table
          cols={[
            "Decision rule",
            "Accuracy",
            "Macro F1",
            "Cart F1",
            "False cart alerts",
          ]}
          rows={candidates.map(([id, title]) => {
            const v = rows[id];
            return [
              title,
              percent(v.accuracy),
              percent(v.macro),
              percent(v.cart),
              fmt(v.classes[1].fp),
            ];
          })}
        />
      </Panel>
      <Panel
        className="mt-5"
        title="Where the retrained Transformer made mistakes"
        sub="Each class contributes one quarter of macro F1. A false alert means the shopper’s recorded outcome differed from the prediction."
      >
        <Table
          cols={[
            "Class",
            "Recorded",
            "Precision",
            "Recall",
            "F1",
            "False alerts",
            "Missed",
          ]}
          rows={refit.classes.map((c) => [
            c.label,
            fmt(c.support),
            percent(c.precision),
            percent(c.recall),
            percent(c.f1),
            fmt(c.fp),
            fmt(c.fn),
          ])}
        />
        <p className="hint">
          Compared with the report standard, the retrained model raised{" "}
          <b>{countChange("fp")} false cart alerts</b> and caught{" "}
          <b>{countChange("tp")} genuine cart additions</b>. Of its{" "}
          {fmt(refit.classes[1].fp)} false alerts, {fmt(refit.matrix[0][1])}{" "}
          were followed by views, {fmt(refit.matrix[2][1])} by purchases and{" "}
          {fmt(refit.matrix[3][1])} by seven days of inactivity.
        </p>
        <a href="/export/refit" className="inline-flex items-center gap-2">
          <ArrowDownToLine size={16} /> Download all comparisons (CSV)
        </a>
      </Panel>
    </>
  );
}

function Results({ d, tab, T }: any) {
  const [model, M] = useState(d.selected.A),
    [head, H] = useState("action");
  const r = d.metrics.find((z: any) => z.name === model),
    m = r[head],
    s = r.switch,
    full = d.metrics.find((z: any) => z.name === d.selected.B);
  const [operating, O] = useState("balanced");
  const real = d.metrics.find((z: any) => z.name === d.selected.A);
  const [track, chooseTrack] = useState("A");
  const [compare, compareTo] = useState("v4");
  const [classId, showClass] = useState(3);
  const [sortKey, sort] = useState("action");
  const oldReal = d.metrics.find((z: any) => z.name === "A-" + compare);
  const oldB = d.metrics.find((z: any) => z.name === "B-" + compare);
  const titles: any = {
    majority: "Most common class",
    markov: "Markov chain",
    linear: "Logistic regression",
    gru: "GRU",
    order: "Event order only",
    full: "Original Transformer",
    v3: "Transformer v3",
    v3_gru: "GRU v3",
    v2: "Earlier candidate",
    v4: "Transformer v4",
    v4_gru: "GRU v4",
    v6: "Current Transformer",
    v5: "Second candidate",
  };
  const name = (k: string) => {
    let v = k.slice(2);
    if (k === d.selected[k[0]]) return "Current Transformer";
    if (k === d.selected[k[0]] + "_gru") return "Matched GRU";
    if (v.includes("_") && !v.endsWith("_gru"))
      return (
        "Without " +
        ({
          behavior: "customer history",
          profiles: "extended histories",
          identity: "ID bands and related groups",
          time: "timing",
          channel: "channel history",
          promo: "offers",
          inventory: "inventory",
        }[v.split("_")[1]] || v)
      );
    return titles[v] || v;
  };
  const current = track === "A" ? real : full,
    previous = track === "A" ? oldReal : oldB;

  const reportClass = (m: any) => {
    let cm = m.action.confusion;
    const correct = cm[classId][classId],
      actual = cm[classId].reduce((a, b) => a + b, 0),
      called = cm.reduce((a, row) => a + row[classId], 0);
    return [
      name(m.name),
      fmt(actual),
      fmt(correct),
      fmt(called - correct),
      pct(correct / Math.max(called, 1)),
      pct(correct / actual),
      fix(m.action.per_class[classId]),
    ];
  };
  const cut = (v: any) =>
    operating === "balanced"
      ? v.at_balanced
      : operating === "half"
        ? v.at_half
        : v;
  const changes =
    track === "A"
      ? ([
          ["Accuracy", real.action.accuracy, oldReal.action.accuracy],
          ["Action F1", real.action.macro_f1, oldReal.action.macro_f1],
          [
            "Purchase F1",
            real.action.per_class[2],
            oldReal.action.per_class[2],
          ],
          [
            "Adjusted F1",
            real.action_policy.macro_f1,
            oldReal.action_policy.macro_f1,
          ],
        ] as const)
      : ([
          ["Channel F1", full.channel.macro_f1, oldB.channel.macro_f1],
          ["Switch F1", full.switch.all.f1, oldB.switch.all.f1],
          ["Switch AP", full.switch.all.ap, oldB.switch.all.ap],
          [
            "Online to store F1",
            full.switch.online_store.f1,
            oldB.switch.online_store.f1,
          ],
        ] as const);
  const delta = (v: number) => (v > 0 ? "+" : "") + fix(v);
  const candidates = d.metrics.filter(
    (r: any) => !r.name.includes("_") || r.name.endsWith("_gru"),
  );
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
        {[
          "Comparison",
          "Ablations",
          "Switches",
          "Calibration",
          "Training",
          "Retraining",
          "January test",
          "New stores",
        ].map((s, i) => (
          <button
            key={s}
            className={tab === i ? "active" : ""}
            onClick={() => T(i)}
          >
            {s}
          </button>
        ))}
      </div>
      {(tab === 0 || tab === 6) && (
        <div className="intro" style={{ marginTop: 0 }}>
          <p>
            <b>January 8–14, 2020</b> · Explore the separate seven-day benchmark
            covering 2,308,236 marketplace decisions. Compare V3, V4, LightGBM
            and their blend at six confidence thresholds.
          </p>
          <a href="/hybrid-study.html" target="_blank" rel="noreferrer">
            Open benchmark <ArrowUpRight size={16} />
          </a>
        </div>
      )}
      {tab === 7 && <RetailTests />}
      {tab === 6 && <JanuaryResults />}
      {tab === 5 && <RefitResults />}
      {tab === 0 && (
        <>
          <div className="toolbar">
            <div className="chips">
              {["A", "B"].map((key) => (
                <button
                  key={key}
                  className={track === key ? "active" : ""}
                  onClick={() => {
                    chooseTrack(key);
                    M(d.selected[key]);
                    H(key === "A" ? "action" : "channel");
                    sort(key === "A" ? "action" : "ap");
                  }}
                >
                  {key === "A" ? "Observed actions" : "Simulated channels"}
                </button>
              ))}
            </div>
            <label>
              Compare with{" "}
              <select
                aria-label="Reference model"
                value={compare}
                onChange={(e) => compareTo(e.target.value)}
              >
                <option value="v4">Transformer v4</option>
                <option value="v3">Transformer v3</option>
                <option value="full">Original Transformer</option>
                <option value="gru">Original GRU</option>
                <option value={d.selected.A.slice(2) + "_gru"}>
                  Matched GRU
                </option>
                <option value="v4_gru">GRU v4</option>
                <option value="v3_gru">GRU v3</option>
                <option value="linear">Logistic regression</option>
                <option value="majority">Most common class</option>
                <option value="markov">Markov chain</option>
                <option value="order">Event order only</option>
              </select>
            </label>
          </div>
          {track === "A" && <Benchmarks d={d} />}
          <p className="mb-4">
            {track === "A"
              ? "The test covers " +
                fmt(real.action.n) +
                " forecasts from 22 and 23 November. Changes below are relative to " +
                name(previous.name) +
                "."
              : "The source doesn’t identify channels. These scores cover " +
                fmt(full.channel.n) +
                " simulated visits where another event occurred."}
          </p>
          <div className="stats">
            {changes.map(([label, v, prev]) => (
              <section key={label}>
                <p>{label}</p>
                <strong>
                  {label === "Accuracy" ? (100 * v).toFixed(2) + "%" : fix(v)}
                </strong>
                <p
                  className={v > prev ? "increase" : v < prev ? "decrease" : ""}
                >
                  {v === prev
                    ? "Unchanged"
                    : label === "Accuracy"
                      ? (v > prev ? "+" : "") +
                        ((v - prev) * 100).toFixed(2) +
                        " points"
                      : delta(v - prev)}
                </p>
              </section>
            ))}
          </div>
          <Panel
            title={
              track === "A"
                ? "How often did each model get it right?"
                : "Where did shoppers go next?"
            }
            sub={
              track === "A"
                ? "Accuracy counts every decision equally. Macro F1 gives each action equal weight, including purchases and inactivity."
                : "Average precision (AP) measures how well the model ranks switches across cutoffs. Store F1 covers only moves from the website or app to a store."
            }
          >
            <div className="chips">
              <p>Sort by</p>
              {(track === "A"
                ? [
                    ["action", "Action F1"],
                    ["accuracy", "Accuracy"],
                    ["adjusted", "Adjusted F1"],
                  ]
                : [
                    ["action", "Action F1"],
                    ["channel", "Channel F1"],
                    ["ap", "Switch AP"],
                  ]
              ).map(([k, text]) => (
                <button
                  key={k}
                  className={sortKey === k ? "active" : ""}
                  onClick={() => sort(k)}
                >
                  {text}
                </button>
              ))}
            </div>
            <Table
              cols={
                track === "A"
                  ? [
                      "Model",
                      "Accuracy",
                      "Action F1",
                      "Cart F1",
                      "Purchase F1",
                      "Inactivity F1",
                      "Adjusted F1",
                    ]
                  : [
                      "Model",
                      "Action F1",
                      "Channel F1",
                      "Switch F1",
                      "Switch AP",
                      "Store F1",
                    ]
              }
              rows={candidates
                .filter((r) => r.name[0] === track)
                .sort((x, y) => {
                  const score = (r) =>
                    ({
                      action: r.action.macro_f1,
                      accuracy: r.action.accuracy,
                      adjusted: r.action_policy.macro_f1,
                      channel: r.channel?.macro_f1,
                      ap: r.switch?.all.ap,
                    })[sortKey];
                  return score(y) - score(x);
                })
                .map((r) => [
                  <span className={current.name === r.name ? "highlight" : ""}>
                    {name(r.name)}
                  </span>,
                  ...(track === "A"
                    ? [
                        (100 * r.action.accuracy).toFixed(2) + "%",
                        fix(r.action.macro_f1),
                        ...r.action.per_class.slice(1).map(fix),
                        fix(r.action_policy.macro_f1),
                      ]
                    : [
                        fix(r.action.macro_f1),
                        fix(r.channel.macro_f1),
                        fix(r.switch.all.f1),
                        fix(r.switch.all.ap),
                        fix(r.switch.online_store.f1),
                      ]),
                ])}
            />
            <div className="hint">
              {track === "A" ? (
                <>
                  Compared with {name(previous.name)}, the current model
                  correctly predicted{" "}
                  {new Intl.ListFormat("en").format(
                    act.map((label, i) => {
                      const diff =
                        current.action.confusion[i][i] -
                        previous.action.confusion[i][i];
                      return (
                        fmt(Math.abs(diff)) +
                        " " +
                        (diff < 0 ? "fewer" : "more") +
                        " " +
                        [
                          "views",
                          "cart additions",
                          "purchases",
                          "periods of inactivity",
                        ][i]
                      );
                    }),
                  )}
                  .
                </>
              ) : (
                <>
                  The 95% interval for the change in switch F1 against{" "}
                  {name(previous.name)} is{" "}
                  {d.intervals.B_all[compare]
                    .filter((_: number, i: number) => i !== 1)
                    .map((v: number) => (v > 0 ? "+" : "") + v.toFixed(6))
                    .join(" to ")}
                  .{" "}
                  {d.intervals.B_all[compare][0] <= 0 &&
                  d.intervals.B_all[compare][2] >= 0
                    ? "That range includes zero, so the difference may be due to chance."
                    : ""}{" "}
                  Each model uses its own cutoff chosen on validation data. The
                  current GRU and Transformer share the same channel model, so
                  their switching scores match.
                </>
              )}
            </div>
            <details className="footnote mt-4">
              <summary>How we compared the models</summary>
              <p>
                We used the same decisions and follow-up periods for each model.
                Standard F1 uses the most likely label. Adjusted F1 uses a rule
                fitted on separate validation dates. The original study used
                these test dates too. Open Cart review to compare the same
                models on December 22–23.
              </p>
            </details>
          </Panel>
          <Panel
            className="mt-5"
            title="Which actions were hardest to predict?"
            sub="Choose an action to see how often each model found it and how many times it raised a false alarm."
          >
            <div className="chips">
              {act.map((a, i) => (
                <button
                  key={a}
                  className={classId === i ? "active" : ""}
                  onClick={() => showClass(i)}
                >
                  {a}
                </button>
              ))}
            </div>
            <Table
              cols={[
                "Model",
                "Recorded",
                "Correct",
                "False alarms",
                "Precision",
                "Recall",
                "F1",
              ]}
              rows={[previous, current].map(reportClass)}
            />
            <div className="hint">
              The 95% interval for the change in overall action F1 is{" "}
              {d.intervals[track + "_action"][compare]
                .filter((_: number, i: number) => i !== 1)
                .map(delta)
                .join(" to ")}
              . We resampled groups of customers together to keep each history
              intact.
            </div>
          </Panel>
          {track === "A" && (
            <Panel
              className="mt-5"
              title="Does a longer history help?"
              sub="A first event means the first one we saw in November. Some shoppers may have visited before the month began."
            >
              <Table
                cols={[
                  "History at prediction",
                  "Forecasts",
                  "Correct",
                  "Accuracy",
                  "No return within a week",
                ]}
                rows={Object.entries(d.slices[d.selected.A])
                  .slice(0, 3)
                  .map(([k, v]: any) => [
                    k,
                    fmt(v.count),
                    fmt(v.correct),
                    pct(v.accuracy),
                    pct(v.inactive_rate),
                  ])}
              />
              <p className="mt-3">
                The groups include different shoppers and actions. Differences
                here don’t tell us what would happen if we collected more
                history.
              </p>
            </Panel>
          )}
        </>
      )}
      {tab === 1 && (
        <Panel
          title="Which features made a difference?"
          sub="Each row shows what changed when we refitted the affected part of the model without those inputs. Negative values mean a lower score. The ID comparison also removes group averages based on ID bands."
        >
          <Table
            cols={[
              "Variant",
              "Accuracy Δ",
              "Action Δ",
              "Channel Δ",
              "Switch AP Δ",
              "Switch F1 Δ",
              "Online to store Δ",
            ]}
            rows={d.metrics
              .filter(
                (r: any) =>
                  r.name.startsWith(d.selected.B + "_") &&
                  !r.name.endsWith("_gru"),
              )
              .map((r: any) => [
                name(r.name),
                delta(r.action.accuracy - full.action.accuracy),
                delta(r.action.macro_f1 - full.action.macro_f1),
                delta(r.channel.macro_f1 - full.channel.macro_f1),
                delta(r.switch.all.ap - full.switch.all.ap),
                delta(r.switch.all.f1 - full.switch.all.f1),
                delta(r.switch.online_store.f1 - full.switch.online_store.f1),
              ])}
          />
        </Panel>
      )}
      {tab === 2 && (
        <>
          <Panel
            title="Simulated channel changes"
            sub="These 487,375 decisions had a follow-up event. Try each alert rule to see how many switches it misses and how many false alarms it raises."
          >
            <div className="chips">
              {[
                ["balanced", "Balanced accuracy"],
                ["f1", "Maximum F1"],
                ["half", "Fixed 0.50"],
              ].map(([k, t]) => (
                <button
                  key={k}
                  className={operating === k ? "active" : ""}
                  onClick={() => O(k)}
                >
                  {t}
                </button>
              ))}
            </div>
            <div className="switchTotals">
              {[
                ["Alerts", cut(full.switch.all).predicted],
                [
                  "Correct alerts",
                  Math.round(
                    cut(full.switch.all).precision *
                      cut(full.switch.all).predicted,
                  ),
                ],
                [
                  "False alerts",
                  cut(full.switch.all).predicted -
                    Math.round(
                      cut(full.switch.all).precision *
                        cut(full.switch.all).predicted,
                    ),
                ],
              ].map(([k, v]) => (
                <div key={k}>
                  <strong>{fmt(v)}</strong>
                  <p>{k}</p>
                </div>
              ))}
            </div>
            <Table
              cols={[
                "Model",
                "Cutoff",
                "Alerts",
                "False alerts",
                "Precision",
                "Recall",
                "F1",
                "Balanced",
                "AP",
              ]}
              rows={candidates
                .filter((m: any) => m.switch)
                .map((m: any) => {
                  const a = cut(m.switch.all);
                  return [
                    name(m.name),
                    pct(a.threshold),
                    pct(a.alert_rate),
                    fmt(a.predicted - Math.round(a.precision * a.predicted)),
                    pct(a.precision),
                    pct(a.recall),
                    fix(a.f1),
                    pct(a.balanced),
                    fix(m.switch.all.ap),
                  ];
                })}
            />
            <div className="hint">
              At a {pct(cut(full.switch.all).threshold)} cutoff, the model
              misses{" "}
              {fmt(
                cut(full.switch.all).positive -
                  Math.round(
                    cut(full.switch.all).precision *
                      cut(full.switch.all).predicted,
                  ),
              )}{" "}
              simulated switches. For every 100 alerts, about{" "}
              {Math.round(cut(full.switch.all).precision * 100)} correctly
              identify a simulated switch. The customer view uses the balanced
              cutoff. Trying other rules here leaves individual forecasts
              unchanged.
            </div>
          </Panel>
          <Panel
            title="By direction"
            className="mt-5"
            sub="A store visit can mean browsing or buying. Each row counts shoppers who started in the named channel."
          >
            <Table
              cols={[
                "Direction",
                "Actual",
                "Cutoff",
                "Alerts",
                "Precision",
                "Recall",
                "F1",
                "AP",
              ]}
              rows={Object.entries(full.switch).map(([k, v]: any) => {
                const a = cut(v);
                return [
                  {
                    all: "Any switch",
                    online_store: "Online to store",
                    web_store: "Website to store",
                    app_store: "App to store",
                    web_app: "Website to app",
                    app_web: "App to website",
                    store_online: "Store to online",
                  }[k] || k,
                  fmt(v.positive),
                  pct(a.threshold),
                  fmt(a.predicted),
                  pct(a.precision),
                  pct(a.recall),
                  fix(a.f1),
                  fix(v.ap),
                ];
              })}
            />
          </Panel>
        </>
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
                <option key={r.name} value={r.name}>
                  {r.name[0] === "A" ? "Observed" : "Simulated"} /{" "}
                  {name(r.name)}
                </option>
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
              sub="If a prediction has 70% confidence, it should be right about seven times in ten. Green shows the calibrated scores. Orange shows the original scores."
            >
              <Lines cal data={cal} keys={["before", "after"]} />
              <Table
                cols={["Metric", "Before", "After"]}
                rows={["ece", "logloss", "brier"].map((k) => [
                  {
                    ece: "Calibration error",
                    logloss: "Log loss",
                    brier: "Brier score",
                  }[k] || k,
                  fix(m.before[k]),
                  fix(m[k]),
                ])}
              />
            </Panel>
            <Panel
              title="Confusion matrix"
              sub="Read across a row to see how the model classified that outcome."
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
          sub="Each epoch includes every training example. The new channel model fits the active examples separately, so its fit has no action training curve."
        >
          <Table
            cols={[
              "Model",
              "Epoch",
              "Loss",
              "Validation loss",
              "Action F1",
              "Channel F1",
              "Switch AP",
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
                fix(v.switch_ap),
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
function ForecastComparison({ id }: any) {
  const [rows, update] = useState<any>(null),
    [error, fail] = useState(false);
  return (
    <details
      className="footnote mt-4"
      onToggle={async (e) => {
        if (!e.currentTarget.open || rows) return;
        try {
          update(await api("customers/" + id + "/forecasts"));
          fail(false);
        } catch {
          fail(true);
        }
      }}
    >
      <summary>Compare earlier forecasts</summary>
      <p>
        Here’s how three versions read the same shopping history. Each row shows
        its top prediction and the chance it gives that outcome.
      </p>
      {rows ? (
        <Table
          cols={["Version", "Prediction", "Chance"]}
          rows={rows.map((r: any, i: number) => [
            i === 2 ? "Current" : r.model.slice(2),
            r.prediction,
            pct(r.action[r.prediction]),
          ])}
        />
      ) : (
        <p>
          {error
            ? "Couldn’t load the forecasts. Reopen to retry."
            : "Loading forecasts…"}
        </p>
      )}
    </details>
  );
}
function Outcome({ id, p }: any) {
  const [result, show] = useState<any>(null),
    [err, fail] = useState(false);
  const reveal = async () => {
    try {
      show(await api("customers/" + id + "/outcome"));
    } catch {
      fail(true);
    }
  };
  if (!result)
    return (
      <div className="outcome">
        <button className="link" onClick={reveal}>
          See what happened <ArrowRight size={16} />
        </button>
        {err && <p>Follow-up unavailable. Try again.</p>}
      </div>
    );
  return (
    <div className="outcome" aria-live="polite">
      <p className="eyebrow">Recorded follow-up</p>
      <h2>
        {result.action === "Inactive"
          ? "No activity for seven days"
          : ({
              Cart: "An item went into the cart",
              Purchase: "The shopper made a purchase",
              View: "The shopper viewed a product",
            }[result.action] || result.action) +
            " " +
            when(result.seconds) +
            "."}
      </h2>
      <p>
        {result.action === p.action_label
          ? "The most likely action matched the record."
          : "The top prediction was different. The model gave this outcome " +
            pct(p.action[result.action]) +
            "."}
      </p>
      <p className="mt-2">
        The cart review rule chose {p.cart_review.label}.{" "}
        {p.cart_review.flag
          ? result.action === "Cart"
            ? "It caught this addition."
            : "This was a false cart alert."
          : result.action === "Cart"
            ? "It missed this addition."
            : "No cart alert was raised."}
      </p>
      {p.simulated && result.simulated_channel && (
        <p className="mt-2">
          The simulation assigned this event to the{" "}
          {result.simulated_channel.toLowerCase()}. The source only records the
          action.
        </p>
      )}
      <button className="link" onClick={() => show(null)}>
        Hide follow-up
      </button>
    </div>
  );
}
function Customer({
  initialFocus,
  study,
  users,
  id,
  set,
  tab,
  mode,
  E,
  go,
}: any) {
  const [q, Q] = useState(""),
    [d, D] = useState<any>(),
    [cfg, C] = useState<any>(),
    [res, R] = useState<any>(),
    [err, F] = useState(""),
    [busy, L] = useState(false);
  const [refresh, bump] = useState(0);
  const [focus, pickFocus] = useState(initialFocus);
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
      tab === 3
        ? api("explain", {
            ...req,
            target: experiment === "A" && focus === "store" ? "action" : focus,
          })
        : null,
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
  }, [id, experiment, tab, refresh, focus]);
  const opts = users.filter(
    (v: any) =>
      v.id.includes(q.toLowerCase()) ||
      v.brand?.toLowerCase().includes(q.toLowerCase()),
  );
  const { j, p, e } = d || {};
  const counts = (i: number, noun: string) => {
    const n = j.events.filter((v: any) => v.action === i).length;
    return n + " " + noun + (n === 1 ? "" : "s");
  };
  const band =
    p &&
    study.November.cart_bands.find(
      (b: any) =>
        b.lo <= p.cart_review.score &&
        (p.cart_review.score < b.hi || b.hi === 1),
    );
  const exact = (score: number) => (100 * score).toFixed(2) + "%";

  const verb = ["Viewed", "Added to cart", "Purchased"];
  const match = opts.findIndex((v: any) => v.id === id);
  const next = () => {
    if (opts.length) set(opts[(match + 1) % opts.length].id);
  };
  const reason =
    e &&
    (Object.entries(e.features).sort(
      (a: any, b: any) => Math.abs(b[1]) - Math.abs(a[1]),
    )[0] as any);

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
          placeholder="Find an ID or brand"
          onKeyDown={(e) => {
            if (e.key === "Enter" && opts.length) set(opts[0].id);
          }}
          value={q}
          onChange={(e) => Q(e.target.value)}
        />
        <select
          disabled={busy}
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
        <button
          onClick={next}
          disabled={busy || !opts.length}
          aria-label="Next shopper"
        >
          Next shopper <ChevronRight size={14} />
        </button>
        <p>
          {opts.length
            ? opts.length + (opts.length === 1 ? " match" : " matches")
            : "No matches. Try another brand."}
        </p>
        {tab !== 4 &&
          ["A", "B"].map((k, i) => (
            <button
              className={mode === k ? "active" : ""}
              key={k}
              onClick={() => {
                if (k === "A" && focus === "store") pickFocus("action");
                E(k);
              }}
            >
              {i ? "B · Simulated" : "A · Observed"}
            </button>
          ))}
      </div>
      <p className="mb-5">
        Shopper {id} · Eight most recent events.{" "}
        {experiment === "B" ? "Channels, stock and offers are simulated." : ""}
      </p>
      {tab === 3 && (
        <div className="chips">
          <p>Explain</p>
          <button
            className={focus === "action" ? "active" : ""}
            onClick={() => pickFocus("action")}
          >
            Next action
          </button>
          <button
            className={focus === "cart" ? "active" : ""}
            onClick={() => pickFocus("cart")}
          >
            Cart score
          </button>
          {mode === "B" && (
            <button
              className={focus === "store" ? "active" : ""}
              onClick={() => pickFocus("store")}
            >
              Store visit
            </button>
          )}
        </div>
      )}
      {err && <section role="alert">{err}</section>}
      {!d && !err && <p>Scoring history…</p>}
      {p && tab === 2 && (
        <div className="grid2">
          <Panel
            title="Shopping history"
            sub="Earlier events come first. Open a row for details. All times are UTC."
          >
            <div className="trail">
              {j.events.map((v: any, i: number) => (
                <details key={i} className={"step step" + v.action}>
                  <summary>
                    <span className="stepicon">
                      {React.createElement(
                        [Eye, ShoppingCart, ShoppingBag][v.action],
                        { size: 16 },
                      )}
                    </span>
                    <span className="steptext">
                      <b>{verb[v.action]}</b> · {v.brand || "Item " + v.product}
                      <small>
                        {displayTime(v.epoch)}{" "}
                        {p.simulated && " · " + ch[v.sim_channel]}
                      </small>
                    </span>
                    <ChevronRight size={14} />
                  </summary>
                  <p>
                    Product {v.product} ·{" "}
                    {v.category?.replaceAll(".", " / ") || "No category"} ·
                    Price {fmt(v.price)}
                  </p>
                </details>
              ))}
            </div>
            <ForecastComparison key={id} id={id} />
            <Outcome key={id + experiment} id={id} p={p} />
          </Panel>
          <Panel
            title="Next action"
            sub="What might this shopper do within seven days?"
          >
            <div className="forecast">
              <strong>{pct(p.action[p.action_label])}</strong>
              <span>
                confidence the shopper will {describe(p.action_label)}.
              </span>
            </div>
            <Bars prob values={p.action} />
            <p className="mt-4">
              {p.action_uncertain
                ? "There’s no clear favourite. Treat this forecast with caution."
                : "This forecast clears the confidence threshold."}
            </p>
            <details className="footnote">
              <summary>How to read this forecast</summary>
              <p>
                The bars show model estimates after temperature scaling. They
                can still be overconfident. A separate rule adjusts the scores
                to balance the four actions. It picks{" "}
                <b>{p.action_policy_label}</b> here. Both rules use the same
                history.
              </p>
            </details>
            <div className="hint">
              <div className="eyebrow">Retail decision · observed history</div>
              {p.guidance}
              <p className="mt-2">
                The separate cart score is {exact(p.cart_review.score)}. It{" "}
                {p.cart_review.flag ? "reaches" : "falls below"} the{" "}
                {pct(p.cart_review.cutoff)} review cutoff. This score accounts
                for the last action, so it can differ from the Cart bar.
              </p>
            </div>
            <button className="link" onClick={() => go(3)}>
              Why this prediction? <ArrowUpRight size={15} />
            </button>
            {p.simulated && (
              <>
                <h2 className="mt-6">Next channel · simulation only</h2>
                <p>
                  If another event occurs, the simulation gives a{" "}
                  {pct(p.switch)} chance they’ll switch from the{" "}
                  {p.current.toLowerCase()}.
                </p>
                <Bars prob values={p.channel} />
                <p className="mt-4">
                  {p.switch_flag ? "This crosses" : "This falls below"} the{" "}
                  {pct(p.switch_cutoff)} alert threshold.{" "}
                  {p.online_store != null &&
                    "The simulated store score is " + pct(p.online_store) + "."}
                </p>
                <div className="hint">{p.recommendation}</div>
                <button className="link" onClick={() => go(4)}>
                  Try a different offer <ArrowRight size={16} />
                </button>
              </>
            )}
          </Panel>
        </div>
      )}
      {e && tab === 3 && (
        <div className="grid2">
          <Panel
            className="full-span"
            title={
              e.head === "cart"
                ? "Why this cart score?"
                : e.head === "action"
                  ? "What shaped the action forecast?"
                  : "What shaped the simulated store score?"
            }
          >
            <div className="eyebrow">
              {e.simulated ? "Simulation only" : "Observed history"} ·{" "}
              {e.target}
            </div>
            <div className="scoreline">
              <div>
                <p>Reference score</p>
                <strong>{exact(e.reference)}</strong>
              </div>
              <div>
                <p>All contributions</p>
                <strong>
                  {e.net > 0 ? "+" : ""}
                  {(100 * e.net).toFixed(2)} pp
                </strong>
              </div>
              <div>
                <p>Model score</p>
                <strong>{exact(e.score)}</strong>
              </div>
            </div>
            <p>
              {e.head === "cart"
                ? "After a " +
                  (p.cart_review.stage === "Cart"
                    ? "cart addition"
                    : p.cart_review.stage.toLowerCase()) +
                  ", the score " +
                  (p.cart_review.flag ? "reaches" : "falls below") +
                  " the " +
                  pct(p.cart_review.cutoff) +
                  " cutoff. The review rule predicts " +
                  p.cart_review.label +
                  ". The standard forecast is " +
                  p.action_label +
                  ". "
                : null}
              {e.simulated
                ? "This is a hypothetical destination conditional on another event."
                : p.guidance}
            </p>
            {!e.simulated && (
              <p className="mt-2">
                The last eight events include {counts(0, "product view")},{" "}
                {counts(1, "cart addition")} and {counts(2, "purchase")}.
              </p>
            )}
            <div className="examples">
              {e.drivers.map((v: any) => (
                <div key={v.name}>
                  <h2>{v.name}</h2>
                  <b className={v.contribution < 0 ? "decrease" : "increase"}>
                    {v.contribution > 0 ? "+" : ""}
                    {(100 * v.contribution).toFixed(2)} pp
                  </b>
                  <p className="mt-2">{v.meaning}</p>
                </div>
              ))}
            </div>
            {e.head === "cart" && (
              <>
                <p className="mt-4">
                  Among {fmt(band.n)} November decisions in this score range (
                  {pct(band.lo)} to {pct(band.hi)}), {pct(band.rate)} led to a
                  cart addition. The last action sets the calibration curve. The
                  signed contributions use percentage points (pp).
                </p>
                <Outcome key={id} id={id} p={p} />
              </>
            )}
          </Panel>
          <Panel
            title="What influenced the estimate?"
            sub={
              (e.head === "channel"
                ? "This explains the chance of a store visit if the shopper returns."
                : e.head === "cart"
                  ? "This explains the cart score used for review."
                  : "This explains the top action prediction (" +
                    e.target.toLowerCase() +
                    ").") + " Orange lowers the estimate and green raises it."
            }
          >
            <p className="hint mb-4">
              <b>{reason[0]}</b> had the largest contribution. It{" "}
              {reason[1] > 0 ? "raised" : "lowered"} the score by{" "}
              {Math.abs(reason[1] * 100).toFixed(2)} percentage points relative
              to the model’s zero reference.
            </p>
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
            title="Which moments mattered?"
            sub="Read from the oldest event to the most recent."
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
              Captum Integrated Gradients uses {e.steps} steps from zero input
              activations with padding fixed. The final event also carries the
              history summaries. Integration residual{" "}
              {e.residual.toExponential(2)}. These contributions describe the
              prediction. They cannot establish what caused the shopper’s
              choice.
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
                  disabled={busy}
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
                  disabled={k === "pickup" && (!cfg.near || !cfg.stock)}
                  checked={
                    k === "pickup"
                      ? !!(cfg[k] && cfg.near && cfg.stock)
                      : cfg[k]
                  }
                  onChange={(e) => {
                    C({ ...cfg, [k]: e.target.checked });
                    R(null);
                  }}
                />
                {
                  [
                    "Nearby store available",
                    "Offer eligible",
                    cfg.near && cfg.stock
                      ? "Pickup enabled"
                      : "Pickup requires nearby stock",
                  ][i]
                }
              </label>
            ))}
            <div className="chips">
              <button
                onClick={() => {
                  C({ ...cfg, stock: 0, pickup: false });
                  R(null);
                }}
              >
                Out of stock
              </button>
              <button
                onClick={() => {
                  C({
                    ...cfg,
                    stock: 20,
                    near: true,
                    pickup: true,
                    eligible: true,
                    discount: 30,
                  });
                  R(null);
                }}
              >
                Pickup with 30% off
              </button>
            </div>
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
            {!res && (
              <>
                <Bars prob values={p.channel} />
                <div className="hint">
                  Change the stock or offer, then compare the estimate with the
                  current {pct(p.channel.Store)}.
                </div>
              </>
            )}
            {res && (
              <>
                <div className="hint">
                  {res.absolute < 0.00005
                    ? "The estimate hardly changed."
                    : "The store estimate " +
                      (res.difference > 0 ? "rose" : "fell") +
                      " by " +
                      (100 * res.absolute).toFixed(2) +
                      " percentage points."}{" "}
                  {res.changed
                    ? "The most likely channel is now the " +
                      res.modified.channel_label.toLowerCase() +
                      "."
                    : "The " +
                      p.channel_label.toLowerCase() +
                      " is still the most likely channel."}
                </div>
                <Bars prob values={res.modified.channel} />
                <p className="mt-4">{res.modified.recommendation}</p>
              </>
            )}
            <p className="mt-5">
              These estimates use simulated conditions. A real offer may have a
              different effect.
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
  const [page, at] = useState(0);
  useEffect(() => at(0), [search, only]);
  return (
    <Panel
      title="Store snapshots"
      sub="These store and offer details are simulated. Choose a shopper to try a different offer."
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
          rows={list.slice(page * 30, page * 30 + 30).map((v) => [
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
      <div className="chips mt-4">
        <button disabled={!page} onClick={() => at(page - 1)}>
          Previous
        </button>
        <p>
          Page {page + 1} of {Math.max(1, Math.ceil(list.length / 30))}
        </p>
        <button
          disabled={(page + 1) * 30 >= list.length}
          onClick={() => at(page + 1)}
        >
          Next
        </button>
      </div>
    </Panel>
  );
}
function FollowUp({ study, open }: any) {
  const [month, choose] = useState("December"),
    [rule, select] = useState("cart_rule"),
    [kind, setKind] = useState(1);
  const m = study[month],
    raw = m.models["A-v6"],
    next = m.models.cart_rule,
    view = m.models[rule],
    c = view.classes[kind],
    cutoff = study.rule.cutoff;
  const names = [
    "Majority",
    "Markov chain",
    "Logistic regression",
    "Original GRU",
    "Event order only",
    "Original Transformer",
    "Transformer v3",
    "GRU v3",
    "Transformer v4",
    "GRU v4",
    "Matched GRU",
    "Transformer v6",
    "v6 · Cart review",
  ];

  const band = (v: any) => pct(v.lo) + " – " + pct(v.hi);
  const active = next.classes[1],
    prev = raw.classes[1];
  const pp = (v: number) => (100 * v).toFixed(2) + "%";
  return (
    <>
      <div className="intro">
        <div>
          <p>
            We used November data to fit the model and choose the cart cutoff.
            For <b>22–23 December</b> we scored {fmt(study.December.n)}{" "}
            decisions with a full week to observe the next action. Both months
            use recorded events only.
          </p>
        </div>
        <button
          onClick={() =>
            document
              .querySelector(".all-models")
              ?.scrollIntoView({ block: "start" })
          }
        >
          Compare all models <ArrowRight size={16} />
        </button>
      </div>
      <div className="chips">
        {["November", "December"].map((k) => (
          <button
            key={k}
            className={k === month ? "active" : ""}
            onClick={() => choose(k)}
          >
            {k}
          </button>
        ))}
        <p>
          {fmt(m.n)} decisions ·{" "}
          {month === "November" ? "Repeated benchmark" : "Later month"} ·{" "}
          {pct(active.support / m.n)} led to a cart addition
        </p>
      </div>
      <div className="stats">
        {[
          ["Cart F1", fix(next.cart), fix(raw.cart)],
          ["Cart recall", pct(active.recall), pct(prev.recall)],
          ["Action macro F1", fix(next.macro), fix(raw.macro)],
          ["Accuracy", pp(next.accuracy), pp(raw.accuracy)],
        ].map(([title, score, before]) => (
          <section key={title}>
            <p>{title}</p>
            <strong>{score}</strong>
            <p>Standard {before}</p>
          </section>
        ))}
      </div>
      <div className="grid2">
        <Panel
          title="What does the cart rule change?"
          sub="Each comparison uses the same histories and weights."
        >
          <Table
            cols={["Decision", "Standard", "Cart review"]}
            rows={[
              ["Correct alerts", fmt(prev.tp), fmt(active.tp)],
              ["False alerts", fmt(prev.fp), fmt(active.fp)],
              ["Missed carts", fmt(prev.fn), fmt(active.fn)],
              ["Precision", pct(prev.precision), pct(active.precision)],
              ["Average precision", fix(m.original_cart_ap), fix(m.cart_ap)],
            ]}
          />
          <p className="hint">
            The rule caught <b>{fmt(active.tp - prev.tp)} more carts</b> and
            raised{" "}
            <b>
              {fmt(Math.abs(active.fp - prev.fp))}{" "}
              {active.fp > prev.fp ? "more" : "fewer"} false alerts
            </b>
            . Only {Math.round(100 * active.precision)} of every 100 flagged
            decisions led to a cart addition.
          </p>
          <details className="footnote">
            <summary>How we chose the cutoff</summary>
            <p>
              We used November 13–14 to rescale the cart score separately after
              a view, a cart addition and a purchase. At {pct(cutoff)} or above
              we flag Cart. Otherwise we take the highest remaining score. This
              cutoff maximised validation cart F1 while preserving validation
              accuracy and macro F1. The 95% interval for the change in {month}{" "}
              cart F1 is {m.interval.cart.map(fix).join(" to ")} across 2,000
              paired resamples of customer groups.
            </p>
          </details>
        </Panel>
        <Panel
          title="Where does it work?"
          sub="Each row starts with a recorded action. Read across to compare how many of the following carts each rule caught."
        >
          <Table
            cols={["After", "Actual carts", "Standard hits", "Review hits"]}
            rows={act.slice(0, 3).map((a) => {
              let v = m.by_start_or_day[a];
              return [
                a,
                fmt(v.raw.classes[1].support),
                fmt(v.raw.classes[1].tp),
                fmt(v.rule.classes[1].tp),
              ];
            })}
          />
          <p className="mt-4">
            The rule caught {fmt(m.by_start_or_day.Cart.rule.classes[1].tp)} of{" "}
            {fmt(m.by_start_or_day.Cart.raw.classes[1].support)} repeat
            additions. Keep the standard forecast visible when the last event
            was a cart addition.
          </p>
          <p className="mt-4">
            After a view, false alerts rose from{" "}
            {fmt(m.by_start_or_day.View.raw.classes[1].fp)} to{" "}
            {fmt(m.by_start_or_day.View.rule.classes[1].fp)}. Try a clearer
            basket link in a controlled test. Measure completed checkouts and
            dismissals before expanding it. A flag alone is weak evidence for a
            paid offer.
          </p>
        </Panel>
      </div>
      <Panel
        title="Which actions get confused?"
        sub="Choose a rule and an action to follow errors in both directions."
      >
        <div className="chips mt-4">
          {[
            ["A-v6", "Standard"],
            ["cart_rule", "Cart review"],
          ].map(([k, label]) => (
            <button
              key={k}
              onClick={() => select(k)}
              className={k === rule ? "active" : ""}
            >
              {label}
            </button>
          ))}
          <select
            value={kind}
            aria-label="Inspect errors for"
            onChange={(e) => setKind(+e.target.value)}
          >
            {act.map((a, i) => (
              <option value={i} key={a}>
                {a}
              </option>
            ))}
          </select>
        </div>
        <Table
          cols={[
            "Action",
            "Actual",
            "Precision",
            "Recall",
            "F1",
            "False positives",
            "Missed",
          ]}
          rows={view.classes.map((v: any, i: number) => [
            i === kind ? <b className="highlight">{v.label}</b> : v.label,
            fmt(v.support),
            pct(v.precision),
            pct(v.recall),
            fix(v.f1),
            fmt(v.fp),
            fmt(v.fn),
          ])}
        />
        <div className="benchmarkRows">
          {["False positives", "Missed cases"].map((t, i) => (
            <div key={t}>
              <h2>
                {t} · {fmt(i ? c.fn : c.fp)}
              </h2>
              <p>
                {i
                  ? "The log showed " + c.label + ". What did we predict?"
                  : "We predicted " + c.label + ". What happened instead?"}
              </p>
              <Bars
                values={Object.fromEntries(
                  act.flatMap((a, j) =>
                    j === kind
                      ? []
                      : [[a, i ? view.matrix[kind][j] : view.matrix[j][kind]]],
                  ),
                )}
              />
            </div>
          ))}
        </div>
      </Panel>
      <div className="grid2 mt-5">
        <Panel
          title="Can we trust the cart score?"
          sub="Compare the mean score with the share that actually added an item."
        >
          <Table
            cols={["Cart score", "Decisions", "Mean", "Actual"]}
            rows={m.cart_bands.map((v: any) => [
              band(v),
              fmt(v.n),
              pct(v.mean),
              pct(v.rate),
            ])}
          />
          <p className="mt-4">
            A score is an estimate. The cutoff determines what gets reviewed,
            even when another action has a higher score.
          </p>
        </Panel>
        <Panel
          title="When should we wait?"
          sub="Standard forecasts grouped by confidence in the top action."
        >
          <Table
            cols={["Top score", "Decisions", "Mean", "Correct"]}
            rows={m.confidence.map((v: any) => [
              band(v),
              fmt(v.n),
              pct(v.mean),
              pct(v.rate),
            ])}
          />
          <p className="mt-4">
            Below 55% confidence, only {pct(m.confidence[0].rate)} of the top
            predictions matched the log. Wait for another event before changing
            the experience.
          </p>
        </Panel>
      </div>
      <Panel
        title="Three November journeys"
        sub="These examples were chosen after scoring to illustrate a hit, a false alert and a miss. Open one to see the history and the factors behind the score."
      >
        <div className="examples">
          {study.cases.map((v: any) => (
            <div key={v.id}>
              <p className="eyebrow">{v.type}</p>
              <h2>{pct(v.review.score)} cart score</h2>
              <p>
                After{" "}
                {v.review.stage.toLowerCase() === "purchase"
                  ? "a purchase"
                  : v.review.stage === "View"
                    ? "a view"
                    : "a cart addition"}
                , the next action was{" "}
                {v.actual === "View" ? "a view" : "a cart addition"}{" "}
                {when(v.seconds)}.
              </p>
              <button className="link" onClick={() => open(v.id)}>
                Explain score <ArrowUpRight size={15} />
              </button>
            </div>
          ))}
        </div>
      </Panel>
      <Panel
        className="mt-5 all-models"
        title="All models across both months"
        sub="Every row except the last uses the most likely class. Cart review is a separate decision rule for the same Transformer."
      >
        <Table
          cols={[
            "Model",
            "Nov cart F1",
            "Dec cart F1",
            "Nov macro F1",
            "Dec macro F1",
            "Nov accuracy",
            "Dec accuracy",
          ]}
          rows={Object.keys(study.November.models).map((k, i) => {
            const a = study.November.models[k],
              b = study.December.models[k];
            return [
              names[i],
              fix(a.cart),
              fix(b.cart),
              fix(a.macro),
              fix(b.macro),
              pp(a.accuracy),
              pp(b.accuracy),
            ];
          })}
        />
        <p className="mt-4">
          Histories start on the first of each month. Shoppers can return across
          months. Two days cannot represent an entire season or a new retailer.
          The files contain no verified channel transitions.
        </p>
      </Panel>
    </>
  );
}

function App() {
  const [resultsTab, setResultsTab] = useState(
    location.hash === "#stores"
      ? 7
      : location.hash === "#january"
        ? 6
        : location.hash === "#retraining"
          ? 5
          : 0,
  );
  const [initialFocus, setFocus] = useState("action");
  const [mode, E] = useState("A");
  const [tab, T] = useState(
      ["#retraining", "#january", "#stores"].includes(location.hash) ? 6 : 0,
    ),
    [dark, B] = useState(() => localStorage.getItem("theme") === "dark"),
    [data, D] = useState<any>(),
    [id, I] = useState(""),
    [error, F] = useState("");
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [tab]);
  useEffect(() => {
    localStorage.setItem("theme", dark ? "dark" : "light");
  }, [dark]);
  useEffect(() => {
    Promise.all(
      ["analytics", "model/metrics", "customers", "study-transfer"].map((k) =>
        api(k),
      ),
    )
      .then(([a, m, u, study]) => {
        I(
          u.find((v: any) => v.sim_channel !== 2 && v.action === 1)?.id ||
            u[0].id,
        );
        D({ a, m, u, study });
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
                onClick={() => {
                  setFocus("action");
                  T(i);
                }}
                className={tab === i ? "selected" : ""}
              >
                <Icon size={18} />
                {s}
              </button>
            );
          })}
        </nav>
        <a href="/presentation.html" target="_blank" rel="noreferrer" aria-label="Project slides" title="Project slides">
          <Presentation size={18} />
          <span>Project slides</span>
        </a>
        <a
          href={
            tab === 6 && resultsTab === 7
              ? "/study/retail"
              : tab === 6 && resultsTab === 6
                ? "/study/january"
                : "/study/updated"
          }
          target="_blank" rel="noreferrer" aria-label="Read the report" title="Read the report"
        >
          <FileText size={18} />
          <span>Read the report</span>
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
            Retail study <span> / </span>{" "}
            {tab === 6 && resultsTab === 7
              ? "Independent stores"
              : tab === 6 && resultsTab === 6
                ? "January 2020"
                : tab === 7 || (tab === 6 && resultsTab === 5)
                  ? "Nov–Dec 2019"
                  : "November 2019"}
          </p>
          <div className="flex gap-2">
            <a
              href={
                tab === 7
                  ? "/export/transfer"
                  : tab === 6 && resultsTab === 7
                    ? "/export/retail"
                    : tab === 6 && resultsTab === 6
                      ? "/export/history"
                      : tab === 6 && resultsTab === 5
                        ? "/export/refit"
                        : "/export"
              }
            >
              <ArrowDownToLine size={16} />
              Export CSV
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
              <Customer
                initialFocus={initialFocus}
                study={data.study}
                users={data.u}
                id={id}
                set={I}
                tab={tab}
                mode={mode}
                E={E}
                go={T}
              />
            ) : tab === 5 ? (
              <Retail go={T} set={I} />
            ) : tab === 6 ? (
              <Results d={data.m} tab={resultsTab} T={setResultsTab} />
            ) : (
              <FollowUp
                study={data.study}
                open={(key: string) => {
                  I(key);
                  E("A");
                  setFocus("cart");
                  T(3);
                }}
              />
            )}
          </div>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
