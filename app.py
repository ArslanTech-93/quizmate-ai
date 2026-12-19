import io
import json
import os
import re

import requests
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Agar aik model available na ho to app khud doosra model try karegi.
MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]

st.set_page_config(page_title="QuizMate AI", page_icon="🎓", layout="wide")
st.title("🎓 QuizMate AI")
st.caption("Quiz, Answer Key and Auto Score from Your PDF — RAG Based")
st.write(
    "Upload a book or notes PDF. The app first finds the most relevant "
    "sections of the PDF (Retrieval), then generates a quiz from those "
    "sections only (Generation), and checks the student's score automatically."
)


def get_api_key() -> str:
    """Key sirf Streamlit Secrets ya environment se aayegi, code se nahi."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return (key or os.environ.get("GROQ_API_KEY", "")).strip()


def extract_pages(pdf_bytes: bytes) -> list[dict]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": number, "text": text})
    return pages


def make_chunks(pages: list[dict], size: int = 900, overlap: int = 150) -> list[dict]:
    chunks = []
    for item in pages:
        text = re.sub(r"\s+", " ", item["text"])
        start = 0
        while start < len(text):
            piece = text[start : start + size].strip()
            if len(piece) > 80:
                chunks.append({"page": item["page"], "text": piece})
            start += max(size - overlap, 1)
    return chunks


def retrieve_chunks(chunks: list[dict], topic: str, limit: int = 8) -> list[dict]:
    """Topic se sab se zyada milte-julte PDF hisse wapas karein (RAG retrieval)."""
    if len(chunks) <= limit:
        return chunks

    if not topic.strip():
        # Topic na ho to poori PDF se barabar hisse lein.
        step = len(chunks) / limit
        return [chunks[int(i * step)] for i in range(limit)]

    texts = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [topic])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    best = scores.argsort()[::-1][:limit]
    return [chunks[i] for i in sorted(best)]


def call_groq(api_key: str, prompt: str) -> str:
    last_error = ""
    for model in MODELS:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an expert teacher. You make quizzes only "
                            "from the material given to you and you reply with "
                            "valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
            },
            timeout=90,
        )
        if response.ok:
            return response.json()["choices"][0]["message"]["content"]
        last_error = response.text
    raise RuntimeError(last_error)


def parse_questions(raw: str) -> list[dict]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("AI ka jawab JSON mein nahi aaya.")

    data = json.loads(cleaned[start : end + 1])
    questions = data.get("questions", [])

    valid = []
    for item in questions:
        options = item.get("options", [])
        correct = item.get("correct_index")
        if (
            item.get("question")
            and isinstance(options, list)
            and len(options) == 4
            and isinstance(correct, int)
            and 0 <= correct < 4
        ):
            valid.append(item)

    if not valid:
        raise ValueError("AI ke jawab mein koi sahi sawal nahi mila.")
    return valid


with st.sidebar:
    st.header("Quiz Settings")
    class_level = st.selectbox(
        "Class / level",
        ["Class 9", "Class 10", "1st Year", "2nd Year", "BS / University", "General"],
    )
    num_questions = st.slider("Number of questions", 5, 15, 10)
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    teacher_mode = st.toggle("Teacher mode (show answer key)", value=False)
    st.caption(
        "The API key is stored in Streamlit Secrets. It is never "
        "written in the code."
    )

uploaded = st.file_uploader("Upload your book / notes PDF", type=["pdf"])
topic = st.text_input(
    "Topic (optional)",
    placeholder="Example: Photosynthesis — leave empty to use the whole PDF",
)

if uploaded is not None:
    st.success(f"PDF received: {uploaded.name}")

if st.button("Generate Quiz from PDF", type="primary"):
    api_key = get_api_key()

    if uploaded is None:
        st.error("Please upload a PDF first.")
    elif not api_key:
        st.error(
            "GROQ_API_KEY was not found in Streamlit Secrets. "
            "The team leader should add it in Settings > Secrets."
        )
    else:
        with st.spinner("Reading the PDF and generating your quiz..."):
            try:
                pages = extract_pages(uploaded.getvalue())
                if not pages:
                    raise ValueError(
                        "No text could be extracted from this PDF. It may be a "
                        "scanned PDF; please try a text-based PDF."
                    )

                chunks = make_chunks(pages)
                selected = retrieve_chunks(chunks, topic)
                context = "\n\n".join(
                    f"[Page {chunk['page']}]\n{chunk['text']}" for chunk in selected
                )

                prompt = f"""
Create exactly {num_questions} MCQs for {class_level} students.
Difficulty: {difficulty}
Topic focus: {topic or "the whole document"}

Use ONLY the document material below. Do not use outside knowledge.
If the material does not support a question, do not invent it.

DOCUMENT MATERIAL:
{context}

Reply with JSON only, in exactly this shape:
{{
  "questions": [
    {{
      "question": "Question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "One short line why this answer is correct.",
      "source_page": 1
    }}
  ]
}}

Rules:
- correct_index is 0, 1, 2 or 3.
- source_page must be the page number shown in the material.
- Make wrong options believable but clearly wrong.
"""

                raw = call_groq(api_key, prompt)
                st.session_state["questions"] = parse_questions(raw)
                st.session_state.pop("result", None)
                st.success(
                    f"Your quiz is ready! Read {len(pages)} pages and used "
                    f"{len(selected)} relevant sections."
                )
            except Exception as error:
                st.error("The quiz could not be generated. Please show the detail below to the team leader.")
                st.caption(str(error)[:600])

questions = st.session_state.get("questions", [])

if questions:
    st.subheader("Attempt the Quiz")

    with st.form("quiz_form"):
        answers = []
        for index, item in enumerate(questions, start=1):
            answer = st.radio(
                f"Q{index}. {item['question']}",
                item["options"],
                index=None,
                key=f"answer_{index}",
            )
            answers.append(answer)
        submitted = st.form_submit_button("Submit and See Your Score")

    if submitted:
        if any(answer is None for answer in answers):
            st.warning("Please answer all questions first.")
        else:
            score = sum(
                1
                for answer, item in zip(answers, questions)
                if answer == item["options"][item["correct_index"]]
            )
            st.session_state["result"] = {
                "score": score,
                "answers": answers,
            }

    result = st.session_state.get("result")
    if result:
        total = len(questions)
        score = result["score"]
        st.metric("Your score", f"{score} / {total}")
        st.progress(score / total)

        for index, (answer, item) in enumerate(
            zip(result["answers"], questions), start=1
        ):
            correct_answer = item["options"][item["correct_index"]]
            if answer == correct_answer:
                st.success(f"Q{index} is correct.")
            else:
                st.error(f"Q{index} is incorrect. Correct answer: {correct_answer}")
            if item.get("explanation"):
                st.caption(
                    f"Explanation: {item['explanation']} "
                    f"(Source: Page {item.get('source_page', '?')})"
                )

    if teacher_mode:
        st.subheader("Answer Key (Teacher Mode)")
        lines = []
        for index, item in enumerate(questions, start=1):
            correct_answer = item["options"][item["correct_index"]]
            line = (
                f"Q{index}. {item['question']}\n"
                f"Answer: {correct_answer}\n"
                f"Source page: {item.get('source_page', '?')}\n"
            )
            lines.append(line)
            st.write(line)

        st.download_button(
            "Download Answer Key (.txt)",
            data="\n".join(lines),
            file_name="quizmate-answer-key.txt",
            mime="text/plain",
        )
