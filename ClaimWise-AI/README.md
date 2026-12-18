# ClaimWise AI – Smart Warranty Claim Assistant

Single-file Agentic AI app (Streamlit + Gemini + PyMuPDF + SQLite).

## Setup
**Windows (PowerShell)**
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
**macOS / Linux**
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Get a key at https://aistudio.google.com/apikey and put it in `.env` as `GEMINI_API_KEY=...`

## Run
```
streamlit run app.py
```
Or press F5 in VS Code (select the "ClaimWise AI (Streamlit)" configuration).

## Try it
Upload the PDFs in `sample_documents/` on the Document Upload page.
The VS Code interpreter path in `.vscode/settings.json` is for macOS/Linux; on Windows select the interpreter via
Ctrl+Shift+P -> "Python: Select Interpreter".
