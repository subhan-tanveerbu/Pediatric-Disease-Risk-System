# Run from the project root in PowerShell.
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.data_download
python -m src.audit
python -m src.train
python -m src.evaluate_report
python -m src.explainability
streamlit run app.py
