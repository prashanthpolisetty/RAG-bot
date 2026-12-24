# Document RAG Chatbot

[Open the Streamlit demo](https://ragbotq.streamlit.app/) · [Run locally](#run-locally) · [Tests](#tests)

Upload documents, ask a question and open **Supporting passages** to check the answer against quoted text. This README describes the code on this branch. The hosted demo may run an earlier version.

## Ask about your files

1. Select one or more TXT, PDF, DOCX, PNG, JPG or JPEG files in the sidebar.
2. Click **Build Vector Index**. Check the filenames and any skipped-page warnings.
3. Ask a question or choose a starter. Chat becomes available once the index and Gemini key are ready.
4. Check the quoted passages and PDF page numbers. Ask for a specific filename if several files discuss similar subjects.

| Starter | What it does |
| --- | --- |
| Summarize | Gives a brief overview of the available excerpts from each file. |
| Key points | Highlights important facts or ideas. |
| Explain simply | Restates the main information in plain language. |

Each build replaces the current selection and chat. Select all files you want to compare in one build. **Clear Chat History** keeps the current index. A new browser session starts without documents.

## Run locally

Use Python 3.11 and run these commands from a terminal.

~~~bash
git clone https://github.com/prashanthpolisetty/RAG-bot.git
cd RAG-bot/rag-bot
python -m venv .venv
~~~

Activate with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the existing dependencies.

~~~bash
python -m pip install -r requirements.txt
~~~

Create a private `rag-bot/.env` file with the following variable. Fill it locally with a key from [Google AI Studio](https://aistudio.google.com/). Never commit credentials. On Streamlit Cloud use a top-level secret with the same name.

~~~dotenv
GEMINI_API_KEY=
~~~

~~~bash
python -m streamlit run app.py
~~~

The first build may download the embedding model. If a page has no readable text, check the OCR configuration and try a clearer scan.

## How answers are produced

- **Extraction** uses PyMuPDF for individual PDF pages, python-docx for paragraphs and tables, and Gemini OCR for images and image-only PDF pages.
- **Indexing** uses LangChain to split text into chunks of up to 1,000 characters with 200 characters of overlap. Sentence Transformers runs all-MiniLM-L6-v2 locally on CPU. ChromaDB stores vectors.
- **Search** retrieves up to eight passages for a typed question. Starters sample up to twelve chunks across files. Large collections can omit files or details. For full coverage, use smaller batches.
- **Generation** sends the question and selected excerpts to Gemini. If generation fails, the existing local Ollama fallback can be used when available. Repeated successful questions reuse the answer within the same session and index.
- **Citations** require a valid passage ID and a matching quote. Missing evidence produces a refusal. A matching quote does not guarantee that every claim follows from it. Verify important details against the original document.

## Privacy and limitations

The web app uses temporary upload files and a separate in-memory Chroma collection per session. Cleanup depends on session release. The app sends selected text and filenames to the generation provider and may send images or scanned pages for OCR. Use documents you are authorized to share. Chat history is displayed but previous turns are not included in retrieval.

## Command line

From `rag-bot/`, place files in `data/` and run the commands below. The CLI maintains a separate persistent local index in `vectordb/`. Rebuild older indexes to populate page metadata.

~~~bash
python index.py
python query.py --query "What dates appear in the document?"
~~~

## Tests

Run `python -m unittest -v` from `rag-bot/`. The tests use synthetic files and simulated model replies. They do not require a live API key. For a live check, upload two documents with different values, compare them, inspect the cited pages and ask about an absent fact. Check that a refusal shows no sources.


## Informal retrieval check

Approximately 30–40 queries were tested, with results judged against the content retrieved from the vector store for each query. Exact paired counts and scoring criteria are not documented here, so this is not a reproducible accuracy benchmark.
