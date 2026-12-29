"""Backward-compatible launcher forwarding to `app.dashboard.streamlit_app`."""

from app.dashboard.streamlit_app import main

if __name__ == "__main__":
    main()
