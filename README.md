# Local RAG

Ask questions across your own PDFs, fully offline, with file and page citations.

## Requirements

- Python 3.14+ and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) running locally
- Tesseract and Ghostscript (only needed for scanned PDFs / OCR)

## Setup

1. Clone the repo and install dependencies:

   ```powershell
   git clone https://github.com/Nodal-leaf/Local-RAG.git
   cd Local-RAG
   uv sync
   ```

2. Pull the required Ollama models:

   ```powershell
   ollama pull bge-m3
   ollama pull qwen3:1.7b
   ```

   *(Optional, for scanned PDFs on Windows: `winget install UB-Mannheim.TesseractOCR` and `winget install ArtifexSoftware.GhostScript`, then restart your terminal.)*

## Run

Start the web app:

```powershell
uv run uvicorn src.server:app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser to upload PDFs, select documents, and ask questions.

> First run downloads the reranker model (`BAAI/bge-reranker-v2-m3`) automatically.
