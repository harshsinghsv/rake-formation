# streamlit_app.py
import streamlit as st
import requests
import json

# API_BASE = st.secrets.get("API_BASE", "http://localhost:8000")

API_BASE = "http://localhost:8000"


st.set_page_config(page_title="SAIL RAG UI (Prototype)", layout="wide")

st.title("SAIL — CMO RAG & Rake Formation (Prototype)")

# Left column: Search & CMO list
col1, col2 = st.columns([1,2])

with col1:
    st.header("Search Warehouses")
    q = st.text_input("Search (e.g., 'Kolkata', 'Howrah', 'Chennai warehouse')", value="Kolkata")
    if st.button("Search"):
        resp = requests.get(f"{API_BASE}/search", params={"q": q, "k": 10})
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            for r in results:
                row = r['row']
                st.write(f"**{row.get('branch_office')}** — {row.get('warehouse_name')}")
                st.write(f"Nearest station: {row.get('nearest_station')}  |  Contact: {row.get('contact')}")
                st.markdown("---")
        else:
            st.error("Search error")

    st.markdown("---")
    st.header("Filter by region")
    region = st.selectbox("Region", options=["", "Northern","Western","Eastern","Southern","Central"])
    if region:
        resp = requests.get(f"{API_BASE}/region/{region}")
        if resp.status_code == 200:
            res = resp.json().get("results", [])
            for row in res:
                st.write(f"**{row.get('branch_office')}** — {row.get('warehouse_name')}")
                st.write(f"Nearest station: {row.get('nearest_station')}  |  Contact: {row.get('contact')}")
                st.markdown("---")

with col2:
    st.header("Cart & Orders")
    st.write("Add an order to cart (this simulates an order that will be used for rake formation).")
    with st.form("order_form"):
        cust = st.text_input("Customer name", "DemoCustomer")
        product = st.selectbox("Product (choose)", ["HR Coils","CR Coils","Plates","Slabs","GP Sheets","GC Sheets"])
        qty = st.number_input("Quantity (tonnes)", min_value=0.1, value=20.0, step=1.0)
        dest_station = st.text_input("Destination nearest_station (exact text from CMO list)", "Dankuni")
        priority = st.selectbox("Priority", [1,2,3])
        submitted = st.form_submit_button("Create Order")
        if submitted:
            payload = {"customer_name": cust, "product": product, "qty_tonnes": float(qty), "destination_station": dest_station, "priority": int(priority)}
            resp = requests.post(f"{API_BASE}/order/create", json=payload)
            if resp.status_code == 200:
                st.success(f"Order created: {resp.json().get('order_id')}")
            else:
                st.error("Order creation failed")

    st.markdown("---")
    st.header("Existing Orders")
    if st.button("List Orders"):
        resp = requests.get(f"{API_BASE}/orders")
        if resp.status_code == 200:
            orders = resp.json()
            st.write(orders)
        else:
            st.error("Could not fetch orders")

    st.markdown("---")
    st.header("Form Rake")
    st.write("Pick orders to include in rake formation (use order IDs shown above).")
    order_ids_text = st.text_area("Order IDs (comma separated)", value="", height=60)
    max_wagons = st.number_input("Max wagons per rake", min_value=10, max_value=100, value=58)
    if st.button("Form Rake"):
        if not order_ids_text.strip():
            st.warning("Add order ids first")
        else:
            ids = [s.strip() for s in order_ids_text.split(",") if s.strip()]
            payload = {"order_ids": ids, "max_wagons_per_rake": int(max_wagons)}
            resp = requests.post(f"{API_BASE}/rake/form", json=payload)
            if resp.status_code == 200:
                plan = resp.json().get("plan", [])
                st.success(f"Created {len(plan)} rake(s)")
                for p in plan:
                    st.subheader(f"Rake {p['rake_no']} — {p['num_wagons']} wagons — {p['total_loaded_tonnes']} tonnes")
                    for w in p['wagons']:
                        st.write(f"{w['id']} ({w['type']}): {w['loaded_tonnes']}t — orders: {w['orders']}")
            else:
                st.error(f"Rake formation failed: {resp.text}")
