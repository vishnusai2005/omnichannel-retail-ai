from pathlib import Path
import json

ACTIONS = ["View", "Cart", "Purchase", "Inactive"]
CHANNELS = ["Website", "App", "Store"]
K = 8
START = 1572566400
DAY = 86400
H = 7 * DAY
SPLITS = ["train", "val", "test"]
FIELDS = [
    "Action",
    "Product",
    "Category",
    "Brand",
    "Channel",
    "Price",
    "Gap / recency",
    "Hour sin",
    "Hour cos",
    "Weekday",
    "Weekend",
    "Session duration",
    "Stock",
    "Nearby",
    "Pickup",
    "Distance",
    "Discount",
    "Eligible",
    "Frequency",
    "Views",
    "Carts",
    "Purchases",
    "Visits",
    "Spend",
    "Avg spend",
    "Conversion",
    "Abandoned visits",
    "Product affinity",
    "Category affinity",
    "Brand affinity",
    "Relative price",
    "Recent carts",
    "Customer tenure",
    "Month progress",
    "Prior switches",
]


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())
