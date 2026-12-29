from common import *
import os, random
from sqlalchemy import create_engine, text, URL
from functools import lru_cache


@lru_cache
def engine():
    url = os.getenv("DATABASE_URL") or URL.create(
        "postgresql+psycopg",
        username="journey",
        database="postgres",
        query={"host": Path(".local/socket").read_text().strip()},
    )
    return create_engine(url, pool_pre_ping=True, pool_size=4)


def rows(sql, **args):
    with engine().connect() as c:
        return [dict(r) for r in c.execute(text(sql), args).mappings()]


def write(sql, **args):
    with engine().begin() as c:
        c.execute(text(sql), args)


def populate():
    import psycopg

    data = {
        t: []
        for t in [
            "customers",
            "products",
            "sessions",
            "events",
            "stores",
            "inventory",
            "promotions",
            "journeys",
            "versions",
        ]
    }
    data["stores"] = [(j, f"Simulated outlet {j:02}") for j in range(1, 13)]
    for f in sorted(Path("data/features").glob("*/gallery.json")):
        for row in read(f):
            key = row["id"]
            store = row["store"]
            x = row["x"]
            last = x[-1]
            data["customers"].append((key,))
            data["journeys"].append((key, json.dumps(x)))
            for j, e in enumerate(row["events"]):
                data["products"].append((e["product"],))
                data["sessions"].append((key, e["session"]))
                data["events"].append(
                    (
                        key,
                        e["session"],
                        j,
                        e["time"],
                        e["action"],
                        e["product"],
                        e["price"],
                        e["brand"],
                        e["category"],
                        e["channel"],
                    )
                )
            data["inventory"].append(
                (
                    key,
                    store,
                    e["product"],
                    round(last[12] * 20),
                    round(last[15] * 20),
                    bool(last[13]),
                    bool(last[14]),
                    True,
                )
            )
            r = random.Random(key)
            data["inventory"].append(
                (
                    key,
                    store % 12 + 1,
                    e["product"],
                    r.randint(0, 12),
                    r.randint(4, 12),
                    True,
                    True,
                    False,
                )
            )
            data["promotions"].append((key, round(last[16] * 30), bool(last[17])))
    history = read("data/features/gallery-v4.json")
    recency = read("data/features/gallery-v6.json")
    data["journey_context"] = [
        (k, json.dumps(v + history[k] + recency[k]))
        for k, v in read("data/features/gallery-v2.json").items()
    ]
    assert len(data["journey_context"]) == len(data["customers"])
    for m in read("reports/metrics.json"):
        data["versions"].append((m["name"], m["name"][0], json.dumps(m)))
    with engine().begin() as c:
        for stmt in Path("database/schema.sql").read_text().split(";"):
            if stmt.strip():
                c.exec_driver_sql(stmt)
        for table, values in data.items():
            q = (
                "INSERT INTO "
                + table
                + " VALUES ("
                + ",".join(["%s"] * len(values[0]))
                + ") ON CONFLICT DO NOTHING"
            )
            if table == "journey_context":
                q = q.replace(
                    "DO NOTHING", "(customer) DO UPDATE SET extra=EXCLUDED.extra"
                )
            if table == "versions":
                q = q.replace(
                    "DO NOTHING", "(id) DO UPDATE SET metrics=EXCLUDED.metrics"
                )
            with c.connection.driver_connection.cursor() as cur:
                cur.executemany(q, values)
    print("Serving cohort:", len(data["customers"]))


if __name__ == "__main__":
    populate()
