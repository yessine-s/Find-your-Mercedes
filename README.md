# Find Your Best Mercedes-Benz

A web catalogue and RAG chatbot for Mercedes-Benz models available in Tunisia. Explore model versions, prices, equipment, and technical specifications. The chatbot retrieves relevant vehicle data and can link back to the source fiche on Automobile.tn.

## Features

- Scrape Mercedes-Benz model, version, price, and fiche data from Automobile.tn.
- Prepare vehicle records for retrieval augmented generation (RAG).
- Browse models and versions in a responsive frontend catalogue.
- Ask the chatbot questions about vehicle features and specifications.
- Return source fiche links with chatbot answers.

## Requirements

- Python 3.11 or newer
- A Gemini API key for chatbot answers

## Setup

From the project root, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

Create a key at https://aistudio.google.com/api-keys. The default model is `gemini-3.5-flash-lite`. Set `GEMINI_MODEL` to override it.

Set the Gemini key in the PowerShell session used to start the backend. Do not commit the key or put it in source code:

```powershell
$env:GEMINI_API_KEY = "your_gemini_api_key"
```

Start the API from the project root:

```powershell
python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

In a second PowerShell session, serve the frontend:

```powershell
python -m http.server 5173 --directory frontend
```

Open <http://localhost:5173>. The API reads `backend/sectionn.json` by default. To use another file, set `RAG_DATA_PATH` before starting the backend.

## Scraper

Run from the project root:

```powershell
python backend/scrapper.py --delay 1 --out automobile_tn_mercedes
```

The scraper writes JSON and CSV exports. Local CSV/Excel exports and intermediate RAG artifacts are excluded by `.gitignore`; the processed runtime dataset `backend/sectionn.json` is kept in the repository.

## Project layout

```text
backend/
  api.py                 FastAPI endpoints for the catalogue and chatbot
  rag_system.py          Retrieval and Gemini answer generation
  scrapper.py            Automobile.tn Mercedes-Benz scraper
  pre-process.ipynb      Data preparation notebook
frontend/
  index.html              Catalogue and chatbot page
  app.js                  Frontend behavior and API requests
  styles.css              Responsive dark theme
backend/sectionn.json     Processed vehicle records used by the API
```

Vehicle listings and fiche information are sourced from Automobile.tn. Check the source site for current prices and availability.
"# Find-your-Mercedes" 
"# Find-your-Mercedes" 
"# Find-your-Mercedes" 

