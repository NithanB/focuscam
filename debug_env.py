import streamlit as st
import sys
import os

st.title("Debug Environment")
st.write(f"Python Executable: {sys.executable}")
st.write(f"Python Version: {sys.version}")
st.write("sys.path:")
st.write(sys.path)

try:
    import plotly
    st.success(f"Plotly imported! Version: {plotly.__version__}")
except ImportError as e:
    st.error(f"Plotly import failed: {e}")

try:
    import plotly.express as px
    st.success("Plotly Express imported!")
except ImportError as e:
    st.error(f"Plotly Express import failed: {e}")
