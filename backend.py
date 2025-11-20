# backend.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import pickle, os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import uvicorn
import uuid
from data_loader import DF_PATH, TFIDF_PATH, build_artifacts, load_csv, make_doc_text

ARTIFACT_DIR = "rag_artifacts"
CSV_PATH = "cmo_locations.csv"

# simple in-memory DB for orders
ORDERS = {}  # order_id -> order dict
RANGES = {}  # demo storage for rake plans

# Load artifacts or build
def ensure_artifacts():
    if not (os.path.exists(DF_PATH) and os.path.exists(TFIDF_PATH)):
        print("Artifacts not found, building from CSV...")
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"{CSV_PATH} not found. Put your CSV in this path or run data_loader.build_artifacts manually.")
        build_artifacts(CSV_PATH)
    with open(DF_PATH, 'rb') as f:
        df = pickle.load(f)
    with open(TFIDF_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    X = vectorizer.transform(df['doc_text'])
    return df, vectorizer, X

df, vectorizer, X = ensure_artifacts()

app = FastAPI(title="SAIL RAG Backend Prototype")

# Helper search functions
def semantic_search(query: str, k: int = 5):
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, X).flatten()
    idx = np.argsort(-sims)[:k]
    results = []
    for i in idx:
        row = df.iloc[i].to_dict()
        results.append({"score": float(sims[i]), "row": row})
    return results

def search_by_region(region: str):
    mask = df['region'].str.lower() == region.lower()
    return df[mask].to_dict(orient='records')

def lookup_station(station: str):
    mask = df['nearest_station'].str.lower().str.contains(station.lower())
    return df[mask].to_dict(orient='records')

# Simple Greedy Rake formation (toy model)
# We simulate wagons: assume default wagon types and capacities (tonnes)
DEFAULT_WAGONS = [
    {"wagon_type":"BOXN","capacity":60,"count":60},
    {"wagon_type":"BRN","capacity":32,"count":40},
    {"wagon_type":"BCNA","capacity":20,"count":20}
]

def get_wagon_pool():
    pool = []
    for wt in DEFAULT_WAGONS:
        for i in range(wt['count']):
            pool.append({"id": f"{wt['wagon_type']}_{i+1}", "type": wt['wagon_type'], "capacity": wt['capacity'], "used": 0.0, "orders": []})
    return pool

# Order model
class OrderIn(BaseModel):
    customer_name: str
    product: str
    qty_tonnes: float
    destination_station: str  # nearest_station text from CMO
    priority: int = 1

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/search")
def api_search(q: str, k: int = 6):
    res = semantic_search(q, k)
    return {"query": q, "results": res}

@app.get("/region/{region}")
def api_region(region: str):
    return {"region": region, "results": search_by_region(region)}

@app.get("/station/{station}")
def api_station(station: str):
    return {"station": station, "results": lookup_station(station)}

@app.post("/order/create")
def create_order(order: OrderIn):
    oid = str(uuid.uuid4())[:8]
    ORDERS[oid] = order.dict()
    ORDERS[oid].update({"order_id": oid, "status": "created"})
    return {"order_id": oid, "order": ORDERS[oid]}

@app.get("/order/{order_id}")
def get_order(order_id: str):
    if order_id not in ORDERS:
        raise HTTPException(status_code=404, detail="order not found")
    return ORDERS[order_id]

@app.get("/orders")
def list_orders():
    return list(ORDERS.values())

# Form rake endpoint: accept list of order_ids and produce rake plan (greedy)
class RakeRequest(BaseModel):
    order_ids: List[str]
    max_wagons_per_rake: int = 58

@app.post("/rake/form")
def form_rake(req: RakeRequest):
    orders = []
    for oid in req.order_ids:
        if oid not in ORDERS:
            raise HTTPException(status_code=404, detail=f"order {oid} not found")
        orders.append(ORDERS[oid])
    # Simple packing: split orders into bundles that fit wagons. We allocate wagons until all tonnes assigned.
    wagon_pool = get_wagon_pool()
    wagons_used = []
    # Sort orders by priority desc, qty desc
    orders_sorted = sorted(orders, key=lambda x: (-x.get("priority",1), -x["qty_tonnes"]))
    # For each order, assign to wagons greedy best-fit
    for order in orders_sorted:
        qty = order['qty_tonnes']
        # pack into available wagons
        while qty > 0:
            # find wagon with largest remaining capacity that can accept this (simple)
            candidates = [w for w in wagon_pool if w['capacity'] - w['used'] > 0]
            if not candidates:
                raise HTTPException(status_code=500, detail="No wagons left in pool (increase counts)")
            # choose candidate with max free space
            best = max(candidates, key=lambda w: (w['capacity'] - w['used']))
            space = best['capacity'] - best['used']
            load = min(space, qty)
            best['used'] += load
            best['orders'].append({"order_id": order['order_id'], "load": load, "product": order['product'], "destination_station": order['destination_station']})
            qty -= load
    # group wagons into rakes sequentially
    wagons_filled = [w for w in wagon_pool if w['used'] > 0]
    rakes = []
    current = []
    for w in wagons_filled:
        current.append(w)
        if len(current) >= req.max_wagons_per_rake:
            rakes.append(current)
            current = []
    if current:
        rakes.append(current)
    # build plan summary
    plan = []
    for i, rk in enumerate(rakes, start=1):
        total_load = sum(sum(o['load'] for o in w['orders']) for w in rk)
        plan.append({
            "rake_no": i,
            "wagons": [{"id": w['id'], "type":w['type'], "loaded_tonnes": round(w['used'],3), "orders": w['orders']} for w in rk],
            "total_loaded_tonnes": round(total_load,3),
            "num_wagons": len(rk)
        })
    plan_id = str(uuid.uuid4())[:8]
    RANGES[plan_id] = plan
    return {"plan_id": plan_id, "num_rakes": len(plan), "plan": plan}

if __name__ == "__main__":
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
