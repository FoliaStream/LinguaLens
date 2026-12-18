import streamlit as st
import os 
import yaml

from src.fe.support_functions import setup_sidebar
from src.fe.styles import HIDE_SIDEBAR_NAV

################
# --- SET UP ---
################

# --- PAGE CONFIG --- 
st.set_page_config(page_title="HOME", layout="wide")

# --- STYLES ---
st.markdown(HIDE_SIDEBAR_NAV, unsafe_allow_html=True)

# --- CONFIG ---
with open(f"{os.getcwd()}/src/fe/config.yaml", "r") as config_file:
    config = yaml.safe_load(config_file)

# --- SIDEBAR & TITLE ---
selected_page = setup_sidebar(
    pages=config['pages'],
    main_page=config['main_page'])

# Navigation on click
if selected_page == "HOME":
    pass
elif selected_page == "TRANSLATE":
    st.switch_page("pages/TRANSLATE.py")
elif selected_page == "VERIFY":
    st.switch_page("pages/VERIFY.py")

# --- LOGO-TITLE ---
col1,col2,col3 = st.columns([1,2,1])
with col2:
    st.image(f"{os.getcwd()}/input/images/lingualenslogo_white.jpeg")

    # --- DESCRIPTION ---
col1, col2 = st.columns([1,1])
with col1:
    st.header("Welcome to LinguaLens!")
    st.info("""
            This interactive web application aims to use AI to support the translation of documents

            Get started by exploring the pages!
            """)
    
with col2: 
    st.header("PAGES:")
    with st.expander("**TRANSLATE**"):
        st.subheader("First Translation")
        st.info("Translate documents using AI")

        if st.button(label="EXPLORE", key='translate_explore'):
            st.session_state.selected_page = "TRANSLATE"
            selected_page = "TRANSLATE"
            st.switch_page("pages/TRANSLATE.py")
        
    with st.expander("**VERIFY**"):
        st.subheader("Translation Assessment")
        st.info("Verify translation quality")

        if st.button(label="VERIFY", key="verify_explore"):
            st.session_state.selected_page = "VERIFY"
            selected_page = "VERIFY"
            st.switch_page("pages/VERIFY.py")

# --- FOOTER ---
st.markdown("#")
st.divider()

col1, col2, col3 = st.columns([1,1,1])
with col1:
    st.markdown("**Mail**")
    st.caption("📩 foliastream+lingualens@gmail.com")
with col2:
    st.markdown("**Link**")
    st.caption("🌐 https://lingualens.streamlit.app")
with col3:
    st.markdown("**GitHub**")
    st.caption("</>  https://github.com/FoliaStream/LingaLens")