# utils/data_loader.py
import pandas as pd
import numpy as np
import streamlit as st
import os

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sustainability_master_dataset.csv")

@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        st.error(f"Dataset not found at {DATA_PATH}. Please run generate_data.py first.")
        st.stop()
    return df
