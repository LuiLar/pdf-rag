import math
import os
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

client = OpenAI()
embedding_model = os.environ["EMBED_MODEL"]

pdf_files = sorted(Path("docs").glob("*.pdf"))
print(f"Found {len(pdf_files)} PDF(s)")

pages = []
for pdf_path in pdf_files:
    reader = PdfReader(pdf_path)

    for number, page in enumerate(reader.pages, start=1):
        pages.append(
            {"source": pdf_path.name, "page": number, "text": page.extract_text()}
        )

print(f"Loaded {len(pages)} page(s)")

empty = [p["page"] for p in pages if not p["text"].strip()]

print(f"Empty pages: {empty}")

for page in pages:
    response = client.embeddings.create(model=embedding_model, input=page["text"])
    page["embedding"] = response.data[0].embedding

print(f"Embedded {len(pages)} page(s), vector length {len(pages[0]['embedding'])}")


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    return dot / (norm_a * norm_b)


while True:
    question = input("Question: ")

    if question == "exit":
        break

    q_response = client.embeddings.create(model=embedding_model, input=question)
    q_vector = q_response.data[0].embedding

    scored = [(cosine(q_vector, p["embedding"]), p) for p in pages]
    scored.sort(key=lambda item: item[0], reverse=True)

    for score, p in scored[:5]:
        print(f"[{p['source']}, p. {p['page']}] score {score:.3f}")

    context = ""
    for score, p in scored[:5]:
        context += f"[{p['source']}, p. {p['page']}]\n{p['text']}\n\n"

    instructions = (
        "Answer using ONLY the context below. Do not add any step or fact that is not in the context. "
        "After each fact, cite its source exactly like [file.pdf, p. N]. "
        "If the answer is not in the context, say: I don't know."
    )

    prompt = f"{instructions}\n\nContext:\n{context}\nQuestion: {question}"

    stream = client.chat.completions.create(
        model=os.environ["MODEL"],
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        temperature=0,
    )

    for chunk in stream:
        print(chunk.choices[0].delta.content or "", end="", flush=True)

    print()

    print(
        "Pages sent to the model:",
        ", ".join(f"[{p['source']}, p. {p['page']}]" for _, p in scored[:5]),
    )

    print()
