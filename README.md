# Resume Analyzer

An AI-powered PDF resume parser, ATS compatibility scorer, and career-role recommender built with **FastAPI**, **LangChain**, **Groq (`llama-3.3-70b-versatile`)**, and **PyPDF**.

![Resume Analyzer Score & ATS Report](assets/resume-results.webp)

![Resume Analyzer Upload Interface](assets/resume-upload.webp)

---

## Features

- **ATS & Role Fit Scoring (`POST /analyze`)** — Extracts PDF text via `PyPDF` and evaluates alignment against a target job role, returning an overall match score, ATS score, strengths, weaknesses, missing keywords, and a top actionable improvement.
- **AI Career Role Suggestions (`POST /suggest-roles`)** — Analyzes skills and background from an uploaded resume to recommend best-fit roles with match percentages, rationale, and expected INR salary bands.
- **Editorial Web UI (`GET /`)** — Single-page drag-and-drop interface with animated score gauges, keyword pills, and role recommendation cards.

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Python
- **LLM & Parsing:** LangChain (`langchain-groq`, `langchain-core`), Groq Llama-3.3-70B, PyPDF
- **Frontend:** Vanilla HTML/CSS/JavaScript (`index.html`)

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/mohithvulisi/resume-analyzer.git
   cd resume-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Add your Groq API key to .env: GROQ_API_KEY=your_key_here
   ```

4. **Run the server**
   ```bash
   uvicorn api:app --reload
   ```
   Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## API Endpoints

| Method | Endpoint | Inputs | Description |
|---|---|---|---|
| `GET` | `/` | — | Serves the web interface (`index.html`) |
| `POST` | `/analyze` | `file` (PDF), `job_role` (form field) | Returns match score, ATS score, strengths, gaps, and missing keywords |
| `POST` | `/suggest-roles` | `file` (PDF) | Extracts top skills and recommends 4 matching job roles |

---

## License

MIT — see [LICENSE](LICENSE).
