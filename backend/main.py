from common import *
from database.store import rows, write
from backend.service import assets, predict, explain, scenario, ctx, adjust
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
import logging

app = FastAPI(
    title="Journey Lab",
    version="6.1",
    description="A uses observed interactions. B simulates all channels and retail context. Channel probabilities condition on another event.",
)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern="^[0-9a-f]{12}$")
    experiment: Literal["A", "B"] = "B"


class ExplanationRequest(Request):
    target: Literal["action", "cart", "store"] | None = None


class Batch(BaseModel):
    customers: list[Request] = Field(min_length=1, max_length=64)


class WhatIf(Request):
    experiment: Literal["B"] = "B"
    stock: int = Field(ge=0, le=20)
    near: bool
    pickup: bool
    discount: int = Field(ge=0, le=30)
    eligible: bool


def get(key):
    r = rows(
        "SELECT features,extra FROM journeys JOIN journey_context USING(customer) WHERE customer=:key",
        key=key,
    )
    if not r:
        raise HTTPException(404, "Customer outside the serving gallery")
    other = rows(
        "SELECT * FROM inventory WHERE customer=:key AND NOT preferred", key=key
    )
    x = r[0]["features"]
    overrides = rows("SELECT sim_override FROM scenarios WHERE customer=:key", key=key)
    if overrides:
        x = adjust(x, overrides[0]["sim_override"])
    return x, other[0] if other else None, r[0]["extra"]


@app.get("/health")
def health():
    for e in "AB":
        assets(e)
    return dict(
        status="ready", customers=rows("SELECT count(*) n FROM customers")[0]["n"]
    )


@app.get("/customers")
def customers(q: str = Query("", max_length=12)):
    return rows(
        "SELECT id,brand,action,sim_channel FROM customers JOIN events ON customer=id AND ordinal=7 WHERE strpos(id,:q)>0 ORDER BY id",
        q=q.lower(),
    )


@app.get("/customers/{id}/journey")
def journey(id: str):
    x, other, _ = get(id)
    return dict(
        events=rows(
            "SELECT * FROM events WHERE customer=:key ORDER BY ordinal", key=id
        ),
        sim_context=ctx(x),
        sim_alternative=other,
    )


@app.post("/predict")
def one(r: Request):
    x, other, extra = get(r.id)
    p = predict(x, extra, r.experiment, other)
    write(
        "WITH new AS (INSERT INTO predictions(customer,model,result) VALUES(:key,:model,CAST(:result AS jsonb)) RETURNING id) INSERT INTO recommendations SELECT id,:reason FROM new",
        key=r.id,
        model=assets(r.experiment)[1]["name"],
        result=json.dumps(p),
        reason=p.get("recommendation"),
    )
    return p


@app.post("/predict/batch")
def batch(b: Batch):
    return [one(r) for r in b.customers]


@app.post("/explain")
def explanation(r: ExplanationRequest):
    if r.target == "store" and r.experiment == "A":
        raise HTTPException(422, "Store forecasts require the channel simulation.")
    x, _, extra = get(r.id)
    z = explain(x, extra, r.experiment, r.target)
    write(
        "INSERT INTO explanations(customer,model,result) VALUES (:key,:model,CAST(:result AS jsonb))",
        key=r.id,
        model=assets(r.experiment)[1]["name"],
        result=json.dumps(z),
    )
    return z


@app.post("/counterfactual")
def change(r: WhatIf):
    x, o, extra = get(r.id)
    return scenario(x, extra, r.model_dump(exclude={"id", "experiment"}), o)


@app.get("/recommendations/{id}")
def recommendations(id: str):
    return one(Request(id=id))


@app.get("/inventory")
def inventory():
    data = rows("SELECT * FROM inventory ORDER BY customer,preferred DESC")
    changes = {
        v["customer"]: v["sim_override"] for v in rows("SELECT * FROM scenarios")
    }
    for v in data:
        if v["preferred"] and v["customer"] in changes:
            c = changes[v["customer"]]
            v.update(
                sim_stock=c["stock"],
                sim_pickup=c["pickup"],
                sim_near=c["near"],
                override=True,
            )
    return data


@app.put("/inventory/scenario")
def manage(r: WhatIf):
    x, _, _ = get(r.id)
    change = ctx(adjust(x, r.model_dump(exclude={"id", "experiment"})))
    write(
        "INSERT INTO scenarios VALUES (:key,CAST(:value AS jsonb)) ON CONFLICT (customer) DO UPDATE SET sim_override=EXCLUDED.sim_override",
        key=r.id,
        value=json.dumps(change),
    )
    return change


@app.delete("/inventory/scenario/{id}")
def restore(id: str):
    get(id)
    write("DELETE FROM scenarios WHERE customer=:key", key=id)
    return ctx(get(id)[0])


@app.get("/promotions")
def promotions():
    data = rows("SELECT * FROM promotions ORDER BY customer")
    changes = {
        v["customer"]: v["sim_override"] for v in rows("SELECT * FROM scenarios")
    }
    for v in data:
        if v["customer"] in changes:
            c = changes[v["customer"]]
            v.update(sim_eligible=c["eligible"], sim_discount=c["discount"])
    return data


@app.get("/customers/{id}/forecasts")
def compare(id: str):
    from backend.service import compare_actions

    x, _, extra = get(id)
    return compare_actions(x, extra)


@app.get("/customers/{id}/outcome")
def outcome(id: str):
    v = read("reports/outcomes.json").get(id)
    if v is None:
        raise HTTPException(404, "No recorded follow-up for this customer")
    return v


@app.get("/study/{document}")
def study(
    document: Literal[
        "paper", "report", "presentation", "updated", "january", "retail"
    ],
):
    return FileResponse(f"docs/{document}.pdf", media_type="application/pdf")


@app.get("/retail-tests")
def retail_tests():
    stores = read("reports/retail.json")
    availability = read("reports/retail_availability.json")
    for name, store in stores.items():
        store["availability"] = availability[name]
    return stores


@app.get("/export/retail")
def retail_export():
    return FileResponse("reports/retail.csv", filename="Independent-stores.csv")


@app.get("/january")
def january_results():
    return read("reports/history.json")


@app.get("/export/history")
def history_export():
    return FileResponse("reports/history.csv", filename="January-results.csv")


@app.get("/export/signals")
def required_signals():
    return FileResponse(
        "docs/history/retail_signals.csv", filename="Retail-signals.csv"
    )


@app.get("/refit")
def refit():
    return read("reports/refit.json")


@app.get("/export/refit")
def export_refit():
    return FileResponse("reports/refit.csv", filename="Action-comparison.csv")


@app.get("/analytics")
def analytics():
    a = read("reports/audit.json")
    for k in ["categories", "brands"]:
        a[k] = dict(sorted(a[k].items(), key=lambda x: -x[1])[:12])
    return a


@app.get("/model/comparison")
@app.get("/model/metrics")
def metrics():
    return dict(
        metrics=read("reports/metrics.json"),
        selected=read("reports/selection.json"),
        slices=read("reports/slices.json"),
        intervals=read("reports/intervals.json"),
        training={
            p.stem: read(p)
            for p in sorted(Path("experiments").glob("[AB]-*.json"))
            if "-no_" not in p.stem
        },
    )


@app.get("/study-transfer")
def transfer():
    return dict(**read("reports/transfer.json"), cases=read("reports/cases.json"))


@app.get("/export/transfer")
def transfer_export():
    return FileResponse("reports/transfer.csv", filename="Observed-actions-Nov-Dec.csv")


@app.get("/export")
def export():
    return FileResponse("reports/comparison.csv", filename="November-results.csv")


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True))
