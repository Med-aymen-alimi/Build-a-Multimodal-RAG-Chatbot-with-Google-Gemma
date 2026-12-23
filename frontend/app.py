"""Streamlit entry point:  streamlit run frontend/app.py"""

import streamlit as st
from components.chat import render_chat
from components.common import load_styles
from components.knowledge import render_knowledge
from components.sidebar import VIEWS, render_sidebar

st.set_page_config(page_title="Lumen · Knowledge Assistant", page_icon="🔷", layout="wide")
load_styles()

st.session_state.setdefault("conversation_id", None)
st.session_state.setdefault("view", VIEWS[0])
st.session_state.setdefault("mode", "knowledge")

render_sidebar()
if st.session_state.view == VIEWS[0]:
    render_chat()
else:
    render_knowledge()
