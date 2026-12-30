import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="MUD", page_icon="🌾")
st.title("🌾 MUD")
st.caption("Multiclass Underground Decision-maker: predicts suitable crops from soil and climate "
           "readings and answers questions using agricultural guides (TNAU, FAO, ICAR, NHB).")

if "history" not in st.session_state:
    st.session_state.history = []      # each item: {"role", "text", "tools"}
if "pending" not in st.session_state:
    st.session_state.pending = None

with st.sidebar:
    st.header("Soil and climate readings")
    N = st.number_input("Nitrogen (N)", 0.0, 300.0, 90.0)
    P = st.number_input("Phosphorus (P)", 0.0, 300.0, 42.0)
    K = st.number_input("Potassium (K)", 0.0, 300.0, 43.0)
    temp = st.number_input("Temperature (°C)", -10.0, 60.0, 21.0)
    hum = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    rain = st.number_input("Rainfall (mm)", 0.0, 1000.0, 203.0)
    if st.button("Get recommendation", type="primary"):
        st.session_state.pending = (
            f"My soil has N {N}, P {P}, K {K}, temperature {temp} C, humidity {hum}%, "
            f"pH {ph} and rainfall {rain} mm. What should I grow and how should I plant it?")
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

for turn in st.session_state.history:
    with st.chat_message("user" if turn["role"] == "user" else "assistant"):
        st.markdown(turn["text"])
        if turn.get("tools"):
            with st.expander("Tools used"):
                st.json(turn["tools"])

prompt = st.chat_input("Ask about crops, soil, planting... (say 'save the plan' to store it)")
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

if prompt:
    sent_history = [{"role": h["role"], "text": h["text"]} for h in st.session_state.history]
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{API}/chat", timeout=180,
                                  json={"message": prompt, "history": sent_history})
                r.raise_for_status()
                data = r.json()
                reply, tools = data["reply"], data["tool_calls"]
            except Exception as e:
                reply, tools = f"Could not reach the advisor service: {e}", []
        st.markdown(reply)
        if tools:
            with st.expander("Tools used"):
                st.json(tools)
    st.session_state.history.append({"role": "user", "text": prompt, "tools": []})
    st.session_state.history.append({"role": "model", "text": reply, "tools": tools})