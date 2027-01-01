import pandas as pd
import requests
import streamlit as st
import os

API = os.getenv("API_URL", "http://127.0.0.1:8000")


def get(path):
    response = requests.get(API + path, timeout=30)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="FactoryGuard AI", layout="wide")
st.title("FactoryGuard AI")

risk = pd.DataFrame(get("/machines/risk"))
tickets = get("/maintenance/tickets")

a, b, c = st.columns(3)
a.metric("Total machines", len(risk))
b.metric("High-risk machines", int((risk["risk_level"] == "HIGH").sum()))
c.metric("Awaiting approval",
         sum(t["status"] == "PENDING_APPROVAL" for t in tickets))

st.subheader("Machine risk")
st.dataframe(risk, hide_index=True)

machine = st.selectbox("Sensor history", risk["machine_id"])
history = pd.DataFrame(get(f"/machines/{machine}/readings")).set_index("recorded_at")
for column in history.columns:
    st.caption(column)
    st.line_chart(history[column])

st.subheader("Spare parts")
st.dataframe(pd.DataFrame(get("/inventory")), hide_index=True)

st.subheader("Maintenance tickets")
if st.button(f"Draft ticket for {machine}"):
    requests.post(f"{API}/maintenance/tickets", timeout=30, params={
        "machine_id": machine,
        "description": "Inspect machine and review sensor trends"}).raise_for_status()
    st.rerun()

for t in tickets:
    st.write(f"#{t['id']} | {t['machine_id']} | {t['description']} | {t['status']}")
    if t["status"] == "PENDING_APPROVAL":
        if st.button("Approve", key=f"approve_{t['id']}"):
            requests.post(f"{API}/maintenance/tickets/{t['id']}/approve",
                          timeout=30).raise_for_status()
            st.rerun()

st.subheader("AI Assistant")
question = st.chat_input("Ask about your machines")
if question:
    st.chat_message("user").write(question)
    with st.spinner("Thinking..."):
        response = requests.post(f"{API}/chat", params={"question": question},
                                 timeout=600)
        response.raise_for_status()
    st.chat_message("assistant").markdown(response.json()["answer"])            