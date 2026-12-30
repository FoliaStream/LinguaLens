import os
import streamlit as st


def setup_sidebar(pages, main_page):
    with st.sidebar:
        col1, col2, col3 = st.columns([0.2, 2.4, 0.2])
        with col2:
            st.image(f"{os.getcwd()}/input/images/lingualenslogo_grey.jpeg", use_container_width=True)

        if "selected_page" not in st.session_state:
            st.session_state.selected_page = main_page

        for page in pages:
            is_active = page == st.session_state.selected_page
            if st.button(
                page,
                key=f"nav_{page}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.selected_page = page
                st.rerun()

    return st.session_state.selected_page

