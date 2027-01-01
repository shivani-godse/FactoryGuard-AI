# FactoryGuard AI

A local AI assistant for predictive maintenance. It predicts machine failure risk, searches a maintenance manual, checks spare parts and drafts tickets that a human approves.

> Portfolio prototype. Machine histories, inventory and the manual are **simulated**. It is not a substitute for certified safety procedures or engineering judgement.

## How it works

Streamlit dashboard → FastAPI → LLM supervisor → LangGraph workflow → MCP tools → PostgreSQL

- **Failure prediction:** XGBoost with calibrated probabilities
- **Manual search:** bge-small-en-v1.5 embeddings in Qdrant
- **Explanations:** Qwen 3.5 (4B) running locally in Ollama
- **Tools:** three MCP servers (machine, inventory, maintenance), currently run in-process
- **Safety:** the lockout/tagout message and tool wear limits are fixed in code

## Results

Trained on the synthetic [AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

| Model | Cross-validation PR-AUC |
|---|---|
| Logistic Regression | 0.441 |
| Random Forest | 0.770 |
| XGBoost | 0.779 |

XGBoost on the held-out test set (2,000 rows, 68 failures, cut-off 0.5): PR-AUC 0.848, precision 0.889, recall 0.706.

The app uses a cut-off of **0.3**, chosen by cross-validation on the training data (precision 0.741, recall 0.771).

An Isolation Forest baseline performed poorly at finding failures (precision 0.109, recall 0.088) and is not used in the app.

## Setup

Needs Python, PostgreSQL and Ollama. Commands are for Windows PowerShell.

1. Create the environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Create a PostgreSQL database named `factoryguard`.
3. Create `.env` in the project root containing `DB_PASSWORD='your_password'`.
4. Prepare data, model and search index:
   ```powershell
   ollama pull qwen3.5:4b
   python ml/load_data.py
   python ml/train.py
   python database/setup_db.py   # resets the tables
   python rag/ingest.py
   ```
5. Start the backend and dashboard in two terminals:
   ```powershell
   uvicorn main:app --app-dir backend
   streamlit run frontend/app.py
   ```

## Limitations

- The LLM supervisor routed 10/10 untuned test questions correctly (20/20 on the questions used to tune it). This is a small, hand-written test set.
- Small synthetic manuals (13 sections). Retrieval scored 11/12 top-1 and 12/12 top-2 on hand-written questions. Answer faithfulness has not been evaluated.
- Only four core tests so far (`python -m pytest`).

## Run with Docker

Needs Docker Desktop, Ollama with `qwen3.5:4b`, and `DB_PASSWORD` in `.env`.

```powershell
docker compose build
docker compose run --rm backend sh -c "python ml/load_data.py && python ml/train.py && python database/setup_db.py && python rag/ingest.py"
docker compose up
```

Open http://localhost:8501.

## Next steps

Tests, a larger manual with RAG evaluation
