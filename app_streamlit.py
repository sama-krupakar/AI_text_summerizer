import streamlit as st
from transformers import pipeline

# Load summarizer (T5 small)
summarizer = pipeline("summarization", model="t5-small")

st.title("📝 AI Text Summarizer")
st.write("Summarize single articles OR multiple files in batch")

# Option selection
mode = st.radio("Choose Mode:", ["Single Text Input", "Batch File Upload"])

# ---------- SINGLE TEXT MODE ----------
if mode == "Single Text Input":
    text_input = st.text_area("Enter text to summarize:", height=200)
    if st.button("Summarize"):
        if text_input.strip():
            summary = summarizer(text_input, max_length=150, min_length=40, do_sample=False)[0]["summary_text"]
            st.subheader("Summary:")
            st.write(summary)
        else:
            st.warning("⚠️ Please enter some text.")

# ---------- BATCH MODE ----------
elif mode == "Batch File Upload":
    uploaded_files = st.file_uploader("Upload multiple text files", type=["txt"], accept_multiple_files=True)
    if uploaded_files and st.button("Summarize All"):
        summaries = []
        for file in uploaded_files:
            text = file.read().decode("utf-8")
            summary = summarizer(text, max_length=150, min_length=40, do_sample=False)[0]["summary_text"]
            summaries.append((file.name, summary))

        st.subheader("Batch Summaries")
        for filename, summary in summaries:
            st.markdown(f"**📄 {filename}**")
            st.write(summary)
            st.markdown("---")
