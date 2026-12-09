import pandas as pd
from sentence_transformers import SentenceTransformer
from nltk import tokenize
from rank_bm25 import BM25Okapi
import numpy as np

user_file = "../../in/users.csv"
content_file = "../../in/content.csv"

users_df = pd.read_csv(user_file)
content_df = pd.read_csv(content_file)


questions = [
        "I have difficulty concentrating on what people are saying to me even when they are speaking to me directly.",
        "I leave my seat in meetings or other situations in which I am expected to remain seated.",
        "I have difficulty unwinding and relaxing when I have time to myself.",
        "When I'm in a conversation, I find myself finishing the sentences of the people I'm talking to before they can finish them themselves.",
        "I put things off until the last minute.",
        "I depend on others to keep my life in order and attend to details."
    ]


tokenized_questions = [sentence.split(" ") for sentence in questions]

st_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
question_embeddings = st_model.encode(questions, convert_to_tensor=True)

user_similarities = []

user_adhd_sample = users_df[users_df["has_ADHD"] == True].sample(n=250, random_state=22) 
user_control_sample = users_df[users_df["has_ADHD"] == False].sample(n=250, random_state=22)

for user in user_adhd_sample["id"].tolist() + user_control_sample["id"].tolist():
    user_data = {
        "user": user,
        "has_ADHD" : users_df.loc[users_df["id"] == user, "has_ADHD"].values[0],
    }

    user_text = ". ".join(content_df[content_df["user"] == user]["text"].dropna().tolist()).strip() #junta los textos
    user_sentences = tokenize.sent_tokenize(user_text) #convierte en frases
    

    for i, tokenized_query in enumerate(tokenized_questions):
        corpus = [sentence.split(" ") for sentence in user_sentences] #creo una lista de listas de palabras para cada frase del usuario
        bm25 = BM25Okapi(corpus)

        top_n_results = bm25.get_top_n(tokenized_query, user_sentences, n=100)

        user_embeddings = st_model.encode(top_n_results, convert_to_tensor=True)

        similarity_scores = st_model.similarity(question_embeddings[i], user_embeddings) 

        user_data[f"similarity_q{i+1}"] = similarity_scores
        scores = similarity_scores[0].detach().cpu().numpy()
        user_data[f"similarity_q{i+1}"] = scores
        user_data[f"similarity_median_q{i+1}"] = float(np.median(scores)) if scores.size > 0 else None

    user_similarities.append(user_data)



pd.DataFrame(user_similarities).to_csv("../../out/asrs-5_similarities.csv")