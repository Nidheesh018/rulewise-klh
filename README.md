# Rulewise KLH

Run with Python 3.13. Install requirements.txt using pip and start with python -m streamlit run app.py. For Render use render.yaml. Health endpoint is /_stcore/health.

The public service runs BM25 handbook search with cited local excerpts by default. It contains no provider credentials. Configure RULEWISE_PROVIDER and the corresponding GROQ_API_KEY or GEMINI_API_KEY only in private hosting settings if enabling AI. Public usage may incur charges.

Run python -m unittest and python evaluate.py for the offline checks.
