import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

st.title("Medical AI Assistant")

# 🔥 Debug line
st.write("App started ")

@st.cache_resource
def load_system():
    try:
        # Load FAISS
        index = faiss.read_index("faiss_index.bin")

        # Load answers
        with open("answers.pkl", "rb") as f:
            answers = pickle.load(f)

        # Load embedding model
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Load LLM (small for speed)
        llm = pipeline("text2text-generation", model="google/flan-t5-small")

        return embed_model, index, answers, llm

    except Exception as e:
        st.error(f"Error loading system: {e}")
        return None, None, None, None

# 🔥 Spinner (IMPORTANT)
with st.spinner("Loading AI system..."):
    embed_model, index, answers, llm = load_system()

if embed_model is not None:
    st.success("System ready ")

    def retrieve(query, k=3):
        query_vec = embed_model.encode([query])
        _, indices = index.search(np.array(query_vec), k)
        return [answers[i] for i in indices[0]]

    query = st.text_input("Ask your medical question:")

    if st.button("Get Answer"):
        if query.strip() == "":
            st.warning("Please enter a question")
        else:
            retrieved = retrieve(query)
            context = " ".join(retrieved)

            prompt = f"""
            Answer using only this context:
            {context}
            Question: {query}
            """

            result = llm(prompt)

            st.subheader("Answer")
            st.write(result[0]['generated_text'])

            st.subheader(" Retrieved Context")
            for r in retrieved:
                st.write("-", r)