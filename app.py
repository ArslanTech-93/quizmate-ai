import io
import json
import os
from pathlib import Path
import re

import requests
import streamlit as st
from docx import Document
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from xml.sax.saxutils import escape
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# If one model is unavailable, the app automatically tries the next one.
MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]

# Marks for each question type.
MARKS = {"mcq": 1, "short": 2, "long": 8}

st.set_page_config(page_title="QuizMate AI", page_icon="🎓", layout="wide")
st.title("🎓 QuizMate AI")
st.caption("Practice Quiz and Auto Score from Your PDF — RAG Based")
st.write(
    "Upload your book or notes PDF and practise on your own. The app first "
    "finds the most relevant sections of the PDF (Retrieval), then generates "
    "questions from those sections only (Generation). Correct answers are "
    "shown only after you submit, along with your score."
)


def get_api_key() -> str:
    """The key comes only from Streamlit Secrets or the environment."""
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
    """Return the PDF sections most relevant to the topic (RAG retrieval)."""
    if len(chunks) <= limit:
        return chunks

    if not topic.strip():
        # No topic: take evenly spaced sections from the whole PDF.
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
    # JSON mode first so the reply is valid JSON; if a model rejects
    # JSON mode, fall back to a normal request for that model.
    attempts = [(model, True) for model in MODELS] + [
        (model, False) for model in MODELS
    ]
    for model, json_mode in attempts:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert teacher. You make quizzes only "
                        "from the material given to you, you mark written "
                        "answers fairly against the model answer, and you "
                        "reply with valid JSON only. Escape any quotes "
                        "inside strings."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=90,
        )
        if response.ok:
            return response.json()["choices"][0]["message"]["content"]
        last_error = response.text
    raise RuntimeError(last_error)


def parse_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("The AI reply was not in JSON format.")

    text = cleaned[start : end + 1]
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        # Repair the most common AI mistake: trailing commas.
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(repaired, strict=False)


def parse_questions(raw: str) -> list[dict]:
    data = parse_json(raw)
    questions = data.get("questions", [])

    type_names = {
        "mcq": "mcq",
        "mcqs": "mcq",
        "multiple choice": "mcq",
        "multiple_choice": "mcq",
        "short": "short",
        "short question": "short",
        "short_question": "short",
        "long": "long",
        "long question": "long",
        "long_question": "long",
    }

    valid = []
    for item in questions:
        if not isinstance(item, dict):
            continue
        qtype = type_names.get(str(item.get("type", "mcq")).strip().lower())
        if qtype not in MARKS or not item.get("question"):
            continue

        # Accept model_answer under a few common key names.
        if not item.get("model_answer"):
            item["model_answer"] = (
                item.get("correct_answer") or item.get("answer") or ""
            )

        if qtype == "mcq":
            options = item.get("options", [])
            if isinstance(options, dict):
                options = [options.get(letter, "") for letter in "ABCD"]
            correct = item.get("correct_index")
            if isinstance(correct, str):
                correct = (
                    "ABCD".index(correct.strip().upper())
                    if correct.strip().upper() in "ABCD"
                    and len(correct.strip()) == 1
                    else int(correct)
                    if correct.strip().isdigit()
                    else -1
                )
            if not (
                isinstance(options, list)
                and len(options) == 4
                and all(str(option).strip() for option in options)
                and isinstance(correct, int)
                and 0 <= correct < 4
            ):
                continue
            item["options"] = options
            item["correct_index"] = correct
        else:
            if not item.get("model_answer"):
                continue
            item["options"] = []
            item["correct_index"] = -1

        item["type"] = qtype
        item["marks"] = MARKS[qtype]
        valid.append(item)

    if not valid:
        raise ValueError("No valid questions were found in the AI reply.")
    return valid


def trim_to_counts(questions: list[dict], counts: dict) -> list[dict]:
    """Keep at most the requested number of each question type."""
    kept = []
    seen = {"mcq": 0, "short": 0, "long": 0}
    for item in questions:
        qtype = item["type"]
        if seen[qtype] < counts.get(qtype, 0):
            kept.append(item)
            seen[qtype] += 1
    return kept


def generate_questions(
    api_key: str, counts: dict, difficulty: str, topic: str, context: str
) -> tuple[list[dict], dict]:
    """Generate each question type separately so counts are honoured.

    Returns (questions, missing) where missing shows how many of each
    type could not be generated after retries.
    """
    type_labels = {
        "mcq": "MCQ questions (type: mcq)",
        "short": "short questions (type: short, 2-3 line answer)",
        "long": "long questions (type: long, detailed paragraph answer)",
    }
    all_questions = []
    missing = {}

    for qtype, wanted in counts.items():
        if wanted <= 0:
            continue

        prompt = f"""
Create exactly {wanted} {type_labels[qtype]} for a student to practise.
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
      "type": "{qtype}",
      "question": "Question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "model_answer": "",
      "explanation": "One short line why this answer is correct.",
      "source_page": 1
    }}
  ]
}}

Rules:
- Create exactly {wanted} questions, all of type "{qtype}". No other type.
- For mcq: exactly 4 options, correct_index is 0, 1, 2 or 3, model_answer empty.
- For short/long: options empty, correct_index -1, model_answer filled from
  the material, maximum 6 short lines. Keep every string short and escape
  quotes inside strings.
- source_page must be the page number shown in the material.
- Make wrong MCQ options believable but clearly wrong.
"""

        best = []
        for attempt in range(3):
            attempt_prompt = prompt
            if attempt:
                attempt_prompt += (
                    "\n\nIMPORTANT: Your previous reply did not contain "
                    f"exactly {wanted} valid {qtype} questions in valid "
                    "JSON. Reply again with valid JSON only, exactly "
                    f"{wanted} questions, shorter model answers, and "
                    "escaped quotes inside strings."
                )
            try:
                raw = call_groq(api_key, attempt_prompt)
                generated = trim_to_counts(
                    parse_questions(raw), {qtype: wanted}
                )
                generated = [q for q in generated if q["type"] == qtype]
                if len(generated) > len(best):
                    best = generated
                if len(best) >= wanted:
                    break
            except Exception:
                continue

        all_questions.extend(best)
        if len(best) < wanted:
            missing[qtype] = wanted - len(best)

    return all_questions, missing


def grade_written_answers(api_key: str, items: list[dict]) -> dict:
    """Ask the AI to mark short/long answers against the model answers.

    items: list of {index, question, model_answer, student_answer, marks}
    Returns {index: {"score": float, "feedback": str}}
    """
    prompt = f"""
Mark each student answer fairly against its model answer.
Mark on concept and technical correctness, NOT word by word:
accept the student's own wording, synonyms and different sentence
order if the meaning and key points are correct. Do not cut marks
for spelling or grammar if the meaning is clear.
Give partial marks where part of the answer is correct.
Do not give marks for facts that are not in the model answer.

ANSWERS TO MARK:
{json.dumps(items, ensure_ascii=False)}

Reply with JSON only, in exactly this shape:
{{
  "grades": [
    {{"index": 1, "score": 1.5, "feedback": "One short line of feedback."}}
  ]
}}

Rules:
- One grade object for every index given.
- score must be between 0 and that question's marks.
"""
    data = parse_json(call_groq(api_key, prompt))

    grades = {}
    marks_by_index = {item["index"]: item["marks"] for item in items}
    for grade in data.get("grades", []):
        index = grade.get("index")
        if index in marks_by_index:
            score = float(grade.get("score", 0))
            score = max(0.0, min(score, float(marks_by_index[index])))
            grades[index] = {
                "score": score,
                "feedback": str(grade.get("feedback", "")),
            }
    return grades


SECTION_TITLES = {
    "mcq": "MCQs",
    "short": "Short Questions",
    "long": "Long Questions",
}


def grouped_questions(questions: list[dict]):
    """Yield (type, section title with count and marks, questions)."""
    for qtype in ("mcq", "short", "long"):
        group = [item for item in questions if item["type"] == qtype]
        if group:
            marks = sum(item["marks"] for item in group)
            title = (
                f"{SECTION_TITLES[qtype]} "
                f"({len(group)} Question{'s' if len(group) > 1 else ''}, "
                f"{marks} Mark{'s' if marks > 1 else ''})"
            )
            yield qtype, title, group


def build_quiz_paper_text(questions: list[dict], title: str = "Quiz Paper") -> str:
    """Build a printable quiz paper with questions only, no answers."""
    total = sum(item["marks"] for item in questions)
    lines = [
        title,
        "Name: ____________________    Date: ____________________",
        f"Total marks: {total}",
        "Instructions: Attempt all questions. You can also write answers "
        "in your own words, and they must be technically correct.",
        "",
    ]
    index = 0
    for _qtype, title, group in grouped_questions(questions):
        lines.append(title)
        lines.append("-" * len(title))
        for item in group:
            index += 1
            lines.append(f"Q{index}. {item['question']}")
            if item["type"] == "mcq":
                for letter, option in zip("ABCD", item["options"]):
                    lines.append(f"   {letter}. {option}")
            lines.append("")
    return "\n".join(lines)


def build_answer_text(questions: list[dict]) -> str:
    """Simple text file: section headings, questions, correct answers."""
    lines = ["QuizMate AI - Questions and Correct Answers", ""]
    index = 0
    for _qtype, title, group in grouped_questions(questions):
        lines.append(title)
        lines.append("-" * len(title))
        for item in group:
            index += 1
            lines.append(f"Q{index}. {item['question']}")
            if item["type"] == "mcq":
                for letter, option in zip("ABCD", item["options"]):
                    lines.append(f"   {letter}. {option}")
                correct = item["options"][item["correct_index"]]
                lines.append(f"Correct answer: {correct}")
            else:
                lines.append(
                    f"Correct answer: {item.get('model_answer', '')}"
                )
            lines.append("")
    return "\n".join(lines)


def build_quiz_paper_pdf(questions: list[dict], title: str = "Quiz Paper") -> bytes:
    """Printable quiz paper as a PDF file (questions only, no answers)."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(
            "Name: ____________________&nbsp;&nbsp;&nbsp;&nbsp;"
            "Date: ____________________",
            styles["Normal"],
        ),
        Spacer(1, 4 * mm),
        Paragraph(
            f"Total marks: {sum(item['marks'] for item in questions)}",
            styles["Normal"],
        ),
        Paragraph(
            "Instructions: Attempt all questions. You can also write answers "
            "in your own words, and they must be technically correct.",
            styles["Normal"],
        ),
        Spacer(1, 6 * mm),
    ]
    index = 0
    for _qtype, title, group in grouped_questions(questions):
        story.append(Paragraph(escape(title), styles["Heading2"]))
        story.append(Spacer(1, 2 * mm))
        for item in group:
            index += 1
            story.append(
                Paragraph(
                    f"<b>Q{index}. {escape(item['question'])}</b>",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 2 * mm))
            if item["type"] == "mcq":
                for letter, option in zip("ABCD", item["options"]):
                    story.append(
                        Paragraph(
                            f"&nbsp;&nbsp;&nbsp;&nbsp;{letter}. "
                            f"{escape(option)}",
                            styles["Normal"],
                        )
                    )
            story.append(Spacer(1, 5 * mm))

    doc.build(story)
    return buffer.getvalue()


def build_quiz_paper_docx(questions: list[dict], title: str = "Quiz Paper") -> bytes:
    """Printable quiz paper as a Word file (questions only, no answers)."""
    document = Document()
    document.add_heading(title, level=0)
    document.add_paragraph(
        "Name: ____________________    Date: ____________________"
    )
    document.add_paragraph(
        f"Total marks: {sum(item['marks'] for item in questions)}"
    )
    document.add_paragraph(
        "Instructions: Attempt all questions. You can also write answers "
        "in your own words, and they must be technically correct."
    )
    document.add_paragraph("")

    index = 0
    for _qtype, title, group in grouped_questions(questions):
        document.add_heading(title, level=1)
        for item in group:
            index += 1
            document.add_paragraph(f"Q{index}. {item['question']}")
            if item["type"] == "mcq":
                for letter, option in zip("ABCD", item["options"]):
                    document.add_paragraph(f"    {letter}. {option}")
            document.add_paragraph("")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


with st.sidebar:
    st.header("Quiz Settings")
    st.write("How many questions of each type?")
    num_mcq = st.number_input("MCQs (1 mark each)", 0, 15, 5, step=1)
    num_short = st.number_input("Short questions (2 marks each)", 0, 10, 3, step=1)
    num_long = st.number_input("Long questions (8 marks each)", 0, 5, 2, step=1)
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    total_questions = int(num_mcq + num_short + num_long)
    total_marks = int(num_mcq * 1 + num_short * 2 + num_long * 8)
    st.caption(
        f"Total: {total_questions} questions, {total_marks} marks. "
        "Correct answers are shown only after you submit."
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

    if total_questions == 0:
        st.error("Please select at least one question (MCQ, short or long).")
    elif uploaded is None:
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

                counts = {
                    "mcq": int(num_mcq),
                    "short": int(num_short),
                    "long": int(num_long),
                }
                generated, missing = generate_questions(
                    api_key, counts, difficulty, topic, context
                )
                if not generated:
                    raise ValueError(
                        "No valid questions could be generated. "
                        "Please try again with fewer questions."
                    )
                st.session_state["questions"] = generated
                paper_title = topic.strip()
                if not paper_title and uploaded is not None:
                    paper_title = Path(uploaded.name).stem.replace(
                        "_", " "
                    ).replace("-", " ").strip()
                st.session_state["paper_title"] = (
                    paper_title.title() if paper_title else "Quiz Paper"
                )
                st.session_state.pop("result", None)
                if missing:
                    missing_text = ", ".join(
                        f"{count} {qtype}" for qtype, count in missing.items()
                    )
                    st.warning(
                        "Some questions could not be generated from this "
                        f"PDF: {missing_text} missing. The quiz below has "
                        f"{len(generated)} questions."
                    )
                st.success(
                    f"Your quiz is ready! Read {len(pages)} pages and used "
                    f"{len(selected)} relevant sections."
                )
            except Exception as error:
                st.error("The quiz could not be generated. Please show the detail below to the team leader.")
                st.caption(str(error)[:600])

questions = st.session_state.get("questions", [])

if questions:
    col_pdf, col_word = st.columns(2)
    with col_pdf:
        st.download_button(
            "Download Quiz Paper (PDF)",
            data=build_quiz_paper_pdf(questions, st.session_state.get("paper_title", "Quiz Paper")),
            file_name="quizmate-quiz-paper.pdf",
            mime="application/pdf",
        )
    with col_word:
        st.download_button(
            "Download Quiz Paper (Word)",
            data=build_quiz_paper_docx(questions, st.session_state.get("paper_title", "Quiz Paper")),
            file_name="quizmate-quiz-paper.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        )
    st.caption(
        "The quiz paper contains questions only, no answers. "
        "Print it and solve it on paper if you prefer."
    )
    st.subheader("Attempt the Quiz")

    with st.form("quiz_form"):
        answers = []
        for index, item in enumerate(questions, start=1):
            label = f"Q{index}. {item['question']} ({item['marks']} mark{'s' if item['marks'] > 1 else ''})"
            if item["type"] == "mcq":
                answer = st.radio(
                    label,
                    item["options"],
                    index=None,
                    key=f"answer_{index}",
                )
            elif item["type"] == "short":
                answer = st.text_area(label, height=100, key=f"answer_{index}")
            else:
                answer = st.text_area(label, height=200, key=f"answer_{index}")
            answers.append(answer)
        submitted = st.form_submit_button("Submit and See Your Score")

    if submitted:
        unanswered = [
            index
            for index, answer in enumerate(answers, start=1)
            if answer is None or (isinstance(answer, str) and not answer.strip())
        ]
        if unanswered:
            st.warning(
                "Please answer all questions first. "
                f"Missing: {', '.join('Q' + str(i) for i in unanswered)}"
            )
        else:
            grades = {}
            written = [
                {
                    "index": index,
                    "question": item["question"],
                    "model_answer": item.get("model_answer", ""),
                    "student_answer": answer,
                    "marks": item["marks"],
                }
                for index, (answer, item) in enumerate(
                    zip(answers, questions), start=1
                )
                if item["type"] in ("short", "long")
            ]

            grading_error = ""
            if written:
                with st.spinner("Checking your written answers..."):
                    try:
                        grades = grade_written_answers(get_api_key(), written)
                    except Exception as error:
                        grading_error = str(error)[:400]

            score = 0.0
            for index, (answer, item) in enumerate(
                zip(answers, questions), start=1
            ):
                if item["type"] == "mcq":
                    if answer == item["options"][item["correct_index"]]:
                        score += item["marks"]
                else:
                    score += grades.get(index, {}).get("score", 0.0)

            st.session_state["result"] = {
                "score": score,
                "answers": answers,
                "grades": grades,
                "grading_error": grading_error,
            }

    result = st.session_state.get("result")
    if result:
        total = sum(item["marks"] for item in questions)
        score = result["score"]
        score_text = f"{score:g} / {total}"
        st.metric("Your score", score_text)
        st.progress(score / total if total else 0)

        if result.get("grading_error"):
            st.warning(
                "Written answers could not be marked automatically. "
                "Compare your answers with the model answers below."
            )
            st.caption(result["grading_error"])

        for index, (answer, item) in enumerate(
            zip(result["answers"], questions), start=1
        ):
            if item["type"] == "mcq":
                correct_answer = item["options"][item["correct_index"]]
                if answer == correct_answer:
                    st.success(f"Q{index} is correct. ({item['marks']} mark)")
                else:
                    st.error(
                        f"Q{index} is incorrect. Correct answer: {correct_answer}"
                    )
            else:
                grade = result["grades"].get(index, {})
                earned = grade.get("score", 0.0)
                st.info(
                    f"Q{index}: {earned:g} / {item['marks']} marks. "
                    f"{grade.get('feedback', '')}"
                )
                st.write(f"**Model answer:** {item.get('model_answer', '')}")

            if item.get("explanation"):
                st.caption(
                    f"Explanation: {item['explanation']} "
                    f"(Source: Page {item.get('source_page', '?')})"
                )

        st.download_button(
            "Download Questions and Correct Answers (.txt)",
            data=build_answer_text(questions),
            file_name="quizmate-questions-and-correct-answers.txt",
            mime="text/plain",
        )
