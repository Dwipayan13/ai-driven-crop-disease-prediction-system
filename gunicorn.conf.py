import os

port = os.environ.get("PORT", "").strip() or "7860"
bind = f"0.0.0.0:{port}"
workers = 1
threads = 4
timeout = 120
