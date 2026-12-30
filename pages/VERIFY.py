import streamlit as st
import os 
import yaml


from src.fe.support_functions import setup_sidebar
from src.fe.styles import HIDE_SIDEBAR_NAV

################
# --- SET UP ---
################

st.set_page_config(page_title="VERIFY", layout="wide")
st.markdown(HIDE_SIDEBAR_NAV, unsafe_allow_html=True)

with open(f"{os.getcwd()}/src/fe/config.yaml", "r") as config_file:
    config = yaml.safe_load(config_file)

selected_page = setup_sidebar(
    pages=config['pages'],
    main_page=config['main_page'])

if selected_page == "HOME":
    st.switch_page("HOME.py")
elif selected_page == "TRANSLATE":
    st.switch_page("pages/TRANSLATE.py")
elif selected_page == "VERIFY":
    pass




