import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


def load_data(path="qa_dataset.csv"):
    df = pd.read_csv(path)
    df["clean_question"] = df["question"].apply(preprocess)
    return df


def build_vectorizer(df):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df["clean_question"])
    return vectorizer, X


def chatbot(query, df, vectorizer, X):
    query = preprocess(query)
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, X)
    index = similarity.argmax()
    return df.iloc[index]["answer"]


def run_cli():
    df = load_data()
    vectorizer, X = build_vectorizer(df)

    print("Q&A Chatbot ready. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue
        print("Bot:", chatbot(user_input, df, vectorizer, X))


if __name__ == "__main__":
    run_cli()
