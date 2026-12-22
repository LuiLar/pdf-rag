# PDF RAG with source citations

A terminal app that answers questions about one or more PDFs. It finds the most relevant pages, sends them to a local LLM, and answers using only those pages. It is meant to say "I don't know" when the answer is not in the documents.

## Problem

Asking a chat model about a long manual gives answers that may be invented or come from general knowledge. This project keeps the model grounded in the PDF text and shows which pages it used.

## Architecture

```
docs/*.pdf --pypdf--> pages {source, page, text}
                          |
                          v
                 embeddings (nomic-embed-text, via Ollama)   <- computed at startup, kept in memory
                          |
question ----------> embedding
                          |
                          v
          cosine similarity against every page -> top 5 pages
                          |
                          v
   prompt = instructions + pages labeled [file.pdf, p. N] + question
                          |
                          v
        chat model (qwen2.5:7b, via Ollama) -> streamed answer
```

- **Chunk = one PDF page.** It gives the page number for free.
- **No vector database.** Embeddings live in a Python list. Cosine similarity is written in pure Python.
- **Ollama, locally and for free.** The `openai` SDK talks to Ollama's OpenAI-compatible API. Changing provider means editing `.env`.

## How to run

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/).

```
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
uv sync
```

Create a `.env` file in the project root:

```
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
MODEL=qwen2.5:7b
EMBED_MODEL=nomic-embed-text
```

Put your PDFs in `docs/`, then run:

```
uv run --env-file .env rag.py
```

Type a question and press Enter. Type `exit` to quit.

## Results

Test document: the PlayStation 5 instruction manual (`docs/`, not included in the repo). Model: `qwen2.5:7b`, `temperature=0`, top 5 pages.

| Question | Answer (summary) | Pages sent |
|---|---|---|
| How do I update the system software? | Update over the internet; if that is not possible, use a game disc or USB drive. Quotes p. 15 almost word for word. | 14, 50, 15, 32, 9 |
| How I do update the system software? | Same content, quotes p. 15. | 14, 9, 50, 15, 32 |
| What is the price of the PS5? | "I don't know." | 8, 14, 9, 16, 18 |
| Who won the 2022 World Cup? | "I don't know." | 56, 20, 19, 53, 1 |

Notes on these results:

- Page 15 (the "System software" section) is in the top 5 for all three phrasings of the update question. With top 3, it was missed for one phrasing, so the top k was raised to 5.
- With `llama3.2` (3B), the model invented menu steps that are not in the manual. With `qwen2.5:7b` and `temperature=0`, the two update answers above did not. Two runs is not a proof; it is a sign.
- The model does not always write the `[file.pdf, p. N]` citation. The program therefore also prints the list of pages it sent to the model.
- Scores are close (about 0.47 to 0.51 for the update question), so the ranking is not very sharp.

## Limitations

- One PDF, one language mix: the manual has English and Spanish pages, and both can match a question.
- Embeddings are recomputed at every start (56 calls to Ollama, about 20 seconds in total on a MacBook M1 Pro).
- No automated evaluation yet. The answers above were checked by hand against the PDF text.
- The citation format is not enforced by the code.
