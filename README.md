# Domain-Specific Q&A Chatbot (TF-IDF + Cosine Similarity)

## Files
- `qa_dataset.csv` — 30 Q&A pairs covering AI/ML/data science basics
- `main.py` — single script: preprocessing, TF-IDF vectorization, cosine similarity matching, CLI

## Run
```bash
pip install pandas scikit-learn
python main.py
```

## Example
```
You: what is AI
Bot: AI is artificial intelligence, the simulation of human intelligence by machines.

You: explain python
Bot: Python is a popular, easy-to-read programming language.
```

## Important Limitation
This chatbot is **retrieval-based**, not generative:
- It does NOT generate new answers.
- It only finds the question in `qa_dataset.csv` that is most similar (by TF-IDF +
  cosine similarity) to what the user typed, and returns that question's pre-written answer.
- If the user asks something outside the dataset's topics, it will still return the
  *closest* match rather than admitting it doesn't know — there is no similarity threshold
  or "I don't understand" fallback in this version, so answers can be irrelevant if the
  query is far outside the domain covered by `qa_dataset.csv`.

No bonus features included (no similarity threshold, multi-domain data, n-grams, Streamlit UI,
or matched-question highlighting) per request — this is the core TF-IDF + cosine similarity
retrieval pipeline only.
