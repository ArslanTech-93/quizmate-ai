"""QuizMate AI — PDF se Quiz, Answer Key aur Auto Score.

Mid Hackathon (PakAngel Cohort 12) — Education / EdTech
Teacher PDF upload karta hai, app usi PDF ke relevant hisso se MCQs banati hai,
student attempt karta hai aur score khud check ho jata hai.
"""
import io
import json
import re
from collections import Counter

import requests
import streamlit as st
from pypdf import PdfReader

MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]

st.set_page_config(page_title="QuizMate AI", page_icon="🎓", layout="centered")
st.title("🎓 QuizMate AI")
st.write("**PDF Se Quiz, Answer Key Aur Auto Score** — teacher PDF upload kare, "
         "app usi PDF se quiz banaye, student attempt kare aur score khud check ho jaye.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API Key", type="password",
                            help="Apni key yahan paste karein. Kisi ke sath share na karein.")
    st.caption("Key code mein save nahi hoti.")
    class_level = st.selectbox("Class / level",
                               ["Class 9", "Class 10", "1st Year", "2nd Year",
                                "BS / University", "General"])
    num_questions = st.slider("Sawalon ki tadad", 5, 20, 10)
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    language = st.selectbox("Quiz ki language", ["English", "Roman Urdu", "Urdu"])


def extract_pdf_text(uploaded) -> str:
    reader = PdfReader(io.BytesIO(uploaded.getvalue()))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[Page {i}]\n{text}")
    return "\n\n".join(pages)


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += max(size - overlap, 1)
    return chunks


def relevant_chunks(text: str, topic: str, top_k: int = 6) -> list[str]:
    """Lightweight retrieval: topic ke words se sab se relevant chunks chunein.
    Topic na ho to PDF ke mukhtalif hisso se chunks lein taake quiz poori PDF cover kare."""
    chunks = chunk_text(text)
    if not chunks:
        return []
    words = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > 2]
    if not words:
        step = max(len(chunks) // top_k, 1)
        return chunks[::step][:top_k]
    scored = []
    for chunk in chunks:
        counts = Counter(re.findall(r"[a-z0-9]+", chunk.lower()))
        scored.append((sum(counts[w] for w in words), chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    best = [c for score, c in scored[:top_k] if score > 0]
    return best or chunks[:top_k]


def call_groq(key: str, prompt: str) -> str:
    last_error = ""
    for model in MODELS:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json={"model": model,
                  "messages": [
                      {"role": "system",
                       "content": "You are an expert teacher. Reply with valid JSON only."},
                      {"role": "user", "content": prompt}],
                  "temperature": 0.5},
            timeout=90,
        )
        if response.ok:
            return response.json()["choices"][0]["message"]["content"]
        last_error = response.text
    raise RuntimeError(last_error)


def parse_questions(raw: str) -> list[dict]:
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("AI ka jawab JSON format mein nahi aaya. Dobara try karein.")
    data = json.loads(cleaned[start:end + 1])
    questions = []
    for item in data:
        options = [str(o) for o in item.get("options", [])][:4]
        answer = int(item.get("correct_index", 0))
        if item.get("question") and len(options) == 4 and 0 <= answer < 4:
            questions.append({"question": str(item["question"]),
                              "options": options, "correct_index": answer,
                              "source": str(item.get("source", ""))})
    if not questions:
        raise ValueError("Koi valid sawal nahi bana. Dobara try karein.")
    return questions


uploaded = st.file_uploader("Apni book / notes ki PDF upload karein", type=["pdf"])
topic = st.text_input("Topic (optional — khali chhorein to poori PDF se quiz banega)",
                      placeholder="Misal: Python loops")

if st.button("Quiz Banao", type="primary"):
    if not api_key.strip():
        st.error("Pehle left side mein apni Groq API key paste karein.")
    elif uploaded is None:
        st.error("Pehle PDF upload karein.")
    else:
        with st.spinner("PDF parh kar quiz ban raha hai..."):
            try:
                text = extract_pdf_text(uploaded)
                if len(text) < 200:
                    st.error("Is PDF se text nahi nikla — shayad ye scanned PDF hai. "
                             "Text wali PDF try karein.")
                else:
                    context = "\n\n---\n\n".join(relevant_chunks(text, topic))
                    prompt = f"""Create exactly {num_questions} MCQs for {class_level} students,
difficulty {difficulty}, language {language}, ONLY from the source text below.
Do not use outside knowledge. Each question must have exactly 4 options and one correct answer.
Reply with a JSON array only, in this exact shape:
[{{"question": "...", "options": ["A", "B", "C", "D"], "correct_index": 0, "source": "Page 3"}}]
correct_index is 0, 1, 2 or 3. source is the [Page N] the question came from.

SOURCE TEXT:
{context}"""
                    questions = parse_questions(call_groq(api_key.strip(), prompt))
                    st.session_state["questions"] = questions
                    st.session_state.pop("result", None)
                    st.success(f"Quiz tayyar hai — {len(questions)} sawal PDF se ban gaye!")
            except Exception as error:
                st.error("Quiz nahi ban saka. API key aur PDF check kar ke dobara try karein.")
                st.caption(str(error)[:500])

questions = st.session_state.get("questions")
if questions:
    st.subheader("📝 Student Attempt")
    answers = []
    for i, q in enumerate(questions):
        choice = st.radio(f"**Q{i + 1}. {q['question']}**", q["options"],
                          index=None, key=f"q{i}")
        answers.append(choice)

    if st.button("Submit — Score Check Karein", type="primary"):
        if any(a is None for a in answers):
            st.warning("Pehle tamam sawalon ke jawab dein.")
        else:
            score = sum(1 for a, q in zip(answers, questions)
                        if q["options"].index(a) == q["correct_index"])
            st.session_state["result"] = (score, answers)

    if "result" in st.session_state:
        score, answers = st.session_state["result"]
        total = len(questions)
        st.success(f"🏆 Score: {score} / {total}  ({round(score / total * 100)}%)")
        st.subheader("🔑 Answer Key")
        lines = []
        for i, (a, q) in enumerate(zip(answers, questions), start=1):
            correct = q["options"][q["correct_index"]]
            mark = "✅" if a == correct else "❌"
            src = f" ({q['source']})" if q["source"] else ""
            st.write(f"{mark} **Q{i}.** Sahi jawab: {correct}{src}")
            lines.append(f"Q{i}. {q['question']}\n   Sahi jawab: {correct}{src}")
        st.download_button("Answer Key Download Karein (.txt)",
                           data=f"QuizMate AI — Answer Key\nScore: {score}/{total}\n\n"
                                + "\n".join(lines),
                           file_name="quizmate-answer-key.txt", mime="text/plain")

st.caption("QuizMate AI — Education / EdTech · Streamlit + Groq · "
           "Sawal sirf upload ki gayi PDF se bante hain.")
