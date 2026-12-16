"""
EcoVision AI — Streamlit application
------------------------------------
Place the three trained .h5 files in the same directory as this file.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Optional Google Drive CSV storage:
    Set the environment variable ECO_VISION_HISTORY to a CSV path inside
    a Google Drive-synced folder (or a mounted Google Drive folder).
    If it is not set, history is saved to ./data/waste_prediction_history.csv.
"""
from __future__ import annotations
import requests
import re
from xml.sax.saxutils import escape as xml_escape
import io
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Any

from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage,
    Table, TableStyle
)
from gtts import gTTS


# ============================================================
# 1. APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoVision AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_REPO_ID = "kavs777/EcoVisionAI-Models"

MODEL_PATHS = {
    "Model 1": "Waste_Classification.h5",
    "Model 2": "Waste_Classification_Model2.h5",
    "Model 3": "Waste_Classification_Model3.h5",
}

CLASS_NAMES = ["Non_Recyclable", "Organic", "Recyclable"]

# Set ECO_VISION_HISTORY to a path in a Google Drive-synced/mounted folder
# to store the CSV in Google Drive. Otherwise, a local data folder is used.
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_CSV = Path(
    os.environ.get(
        "ECO_VISION_HISTORY",
        str(DEFAULT_DATA_DIR / "waste_prediction_history.csv"),
    )
)
HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)

REPORT_DIR = BASE_DIR / "reports"
AUDIO_DIR = BASE_DIR / "audio"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_COLUMNS = [
    "Timestamp",
    "Image",
    "Model 1 Prediction",
    "Model 1 Confidence",
    "Model 2 Prediction",
    "Model 2 Confidence",
    "Model 3 Prediction",
    "Model 3 Confidence",
    "Final Prediction",
]

WASTE_INFO = {
    "Non_Recyclable": {
        "description": (
            "Waste that is not normally accepted by standard recycling "
            "systems. Acceptance depends on local facilities."
        ),
        "disposal": (
            "Use the designated residual-waste bin and follow your local "
            "municipal collection instructions."
        ),
        "recycling": (
            "Check whether a specialist collection or recovery facility "
            "accepts the material."
        ),
    },
    "Organic": {
        "description": (
            "Biodegradable material such as food scraps and suitable "
            "garden waste."
        ),
        "disposal": (
            "Keep it separate and place it in an approved organic-waste "
            "collection bin."
        ),
        "recycling": (
            "Compost suitable material or use an approved organic-waste "
            "processing service."
        ),
    },
    "Recyclable": {
        "description": (
            "Material that may be processed into new products when it is "
            "accepted by the local recycling system."
        ),
        "disposal": (
            "Separate it from general waste and follow local sorting rules."
        ),
        "recycling": (
            "Empty, clean and dry packaging where appropriate, then place "
            "it in the correct recycling stream."
        ),
    },
}


# ============================================================
# 2. STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main {background-color: #f7faf8;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #e5f5eb, #eef7ff);
        border: 1px solid #d9eadf;
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; color: #14532d;}
    .hero p {margin: .4rem 0 0 0; color: #355b46;}
    .result-card {
        padding: 1rem;
        border-radius: 12px;
        background: #eef8f0;
        border: 1px solid #cde8d2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Downloading and loading CNN models...")
def load_models() -> Dict[str, Any]:
    loaded = {}

    for model_name, filename in MODEL_PATHS.items():
        model_path = hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=filename,
            repo_type="model"
        )

        loaded[model_name] = tf.keras.models.load_model(
            model_path,
            compile=False
        )

    return loaded


def model_image_size(model) -> Tuple[int, int]:
    """Return (width, height) expected by the model."""
    shape = model.input_shape

    if isinstance(shape, list):
        shape = shape[0]

    if len(shape) != 4:
        raise ValueError(f"Unsupported model input shape: {shape}")

    height = int(shape[1]) if shape[1] is not None else 224
    width = int(shape[2]) if shape[2] is not None else 224
    channels = shape[3]

    if channels not in (None, 3):
        raise ValueError(
            f"Expected an RGB model input, but got {channels} channels."
        )

    return width, height


def preprocess_image(image: Image.Image, model) -> np.ndarray:
    """Match the preprocessing used in the supplied notebook."""
    image = image.convert("RGB")
    width, height = model_image_size(model)
    image = image.resize((width, height))

    array = np.asarray(image, dtype=np.float32)
    array = array / 255.0
    return np.expand_dims(array, axis=0)


# ============================================================
# 4. PREDICTION AND ENSEMBLE VOTING
# ============================================================

def get_probabilities(model, image: Image.Image) -> np.ndarray:
    processed = preprocess_image(image, model)
    raw = model.predict(processed, verbose=0)

    if isinstance(raw, (list, tuple)):
        raw = raw[0]

    scores = np.asarray(raw).reshape(-1).astype(np.float64)

    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {len(scores)} outputs; "
            f"expected {len(CLASS_NAMES)} classes."
        )

    # Preserve probabilities when the output already looks like probabilities.
    # Otherwise apply softmax (for logits).
    if (
        np.any(scores < 0)
        or np.any(scores > 1)
        or not np.isclose(scores.sum(), 1.0, atol=0.03)
    ):
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / exp_scores.sum()
    else:
        probabilities = scores / scores.sum()

    return probabilities


def predict_all(image: Image.Image):
    if image is None:
        raise ValueError("Please provide an image.")

    models = load_models()
    results = {}

    for model_name, model in models.items():
        probabilities = get_probabilities(model, image)
        predicted_index = int(np.argmax(probabilities))

        results[model_name] = {
            "class": CLASS_NAMES[predicted_index],
            "confidence": float(probabilities[predicted_index] * 100),
            "probabilities": probabilities,
        }

    votes = [results[name]["class"] for name in MODEL_PATHS]
    counts = {category: votes.count(category) for category in CLASS_NAMES}
    highest_count = max(counts.values())

    if highest_count >= 2:
        # Deterministic tie handling is not needed when at least two of
        # the three models agree.
        final_class = max(CLASS_NAMES, key=lambda c: counts[c])
        voting_message = "Majority voting: at least two models agree."
    else:
        mean_probabilities = np.mean(
            [results[name]["probabilities"] for name in MODEL_PATHS],
            axis=0,
        )
        final_class = CLASS_NAMES[int(np.argmax(mean_probabilities))]
        voting_message = (
            "No majority: selected using the average probabilities "
            "of all three models."
        )

    return results, final_class, voting_message


def comparison_dataframe(results: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Model": name,
                "Prediction": result["class"].replace("_", " "),
                "Confidence (%)": round(result["confidence"], 2),
            }
            for name, result in results.items()
        ]
    )


# ============================================================
# 5. CSV HISTORY — LOCAL OR GOOGLE DRIVE-SYNCED PATH
# ============================================================

def load_history() -> pd.DataFrame:
    if HISTORY_CSV.exists():
        try:
            df = pd.read_csv(HISTORY_CSV)
            for column in HISTORY_COLUMNS:
                if column not in df.columns:
                    df[column] = np.nan
            return df[HISTORY_COLUMNS]
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass

    return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(image_name: str, results: dict, final_class: str):
    row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Image": image_name,
        "Model 1 Prediction": results["Model 1"]["class"],
        "Model 1 Confidence": round(results["Model 1"]["confidence"], 2),
        "Model 2 Prediction": results["Model 2"]["class"],
        "Model 2 Confidence": round(results["Model 2"]["confidence"], 2),
        "Model 3 Prediction": results["Model 3"]["class"],
        "Model 3 Confidence": round(results["Model 3"]["confidence"], 2),
        "Final Prediction": final_class,
    }

    new_row = pd.DataFrame([row], columns=HISTORY_COLUMNS)
    existing = load_history()
    updated = pd.concat([existing, new_row], ignore_index=True)
    updated.to_csv(HISTORY_CSV, index=False)


# ============================================================
# 6. PDF REPORT
# ============================================================

def create_pdf_report(
    image: Image.Image,
    results: dict,
    final_class: str,
    voting_message: str,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("EcoVision AI — Waste Classification Report", styles["Title"]))
    story.append(Spacer(1, 5 * mm))
    story.append(
        Paragraph(
            "Generated: " + datetime.now().strftime("%d %b %Y, %H:%M:%S"),
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 5 * mm))

    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="JPEG")
    image_buffer.seek(0)
    story.append(PDFImage(image_buffer, width=65 * mm, height=65 * mm))
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("Individual CNN Model Results", styles["Heading2"]))
    table_data = [["Model", "Prediction", "Confidence"]]

    for name, result in results.items():
        table_data.append(
            [
                name,
                result["class"].replace("_", " "),
                f"{result['confidence']:.2f}%",
            ]
        )

    table = Table(table_data, colWidths=[45 * mm, 75 * mm, 45 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcefe2")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#174b2b")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("Final Ensemble Prediction", styles["Heading2"]))
    story.append(Paragraph(final_class.replace("_", " "), styles["Heading1"]))
    story.append(Paragraph(voting_message, styles["Normal"]))
    story.append(Spacer(1, 4 * mm))

    info = WASTE_INFO[final_class]
    story.append(Paragraph("Waste Information and Guidance", styles["Heading2"]))
    for heading, key in [
        ("Description", "description"),
        ("Disposal", "disposal"),
        ("Recycling", "recycling"),
    ]:
        story.append(Paragraph(f"<b>{heading}:</b> {info[key]}", styles["BodyText"]))
        story.append(Spacer(1, 2 * mm))

    doc.build(story)
    return buffer.getvalue()


# ============================================================
# 7. VOICE OUTPUT
# ============================================================

def create_voice_file(final_class: str):
    info = WASTE_INFO[final_class]
    speech = (
        f"The detected waste category is {final_class.replace('_', ' ')}. "
        f"{info['description']} "
        f"Disposal suggestion: {info['disposal']} "
        f"Recycling suggestion: {info['recycling']}"
    )

    filename = AUDIO_DIR / (
        "EcoVision_Voice_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".mp3"
    )

    try:
        gTTS(text=speech, lang="en").save(str(filename))
        return filename
    except Exception as exc:
        st.warning(f"Voice generation was unavailable: {exc}")
        return None


# ============================================================
# 8. GEMINI IMAGE ANALYSIS AND INDIA WASTE REPORT RAG
# ============================================================
PROJECT_GUIDE_PDF = BASE_DIR / "EcoVision_AI_Project_Guide.pdf"
INDIA_WASTE_REPORT_URL = (
    "https://sansad.in/getFile/annex/269/AS82_d8keTU.pdf?source=pqars"
)
INDIA_WASTE_REPORT_TITLE = (
    "Government of India — Rajya Sabha Starred Question No. 82, "
    "Strategy Followed for Urban Waste Management (8 December 2025)"
)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def get_gemini_api_key() -> str:
    """Read the Gemini key from Streamlit Secrets or environment variables."""
    try:
        return st.secrets.get("GEMINI_API_KEY", "") or os.environ.get(
            "GEMINI_API_KEY", ""
        )
    except Exception:
        return os.environ.get("GEMINI_API_KEY", "")


def analyse_waste_image_with_gemini(image: Image.Image) -> str:
    """Use Gemini vision to identify an item and suggest safe reuse options."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. Add GEMINI_API_KEY under "
            "Streamlit Cloud → App settings → Secrets."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="JPEG", quality=90)

    prompt = """
You are EcoVision AI, an educational waste-reuse assistant.
Inspect the supplied image and respond using these headings:
1. Likely item and material (state uncertainty if the image is unclear)
2. Possible useful reuse ideas (give 3 practical, age-appropriate ideas)
3. Recycling or composting option (only if suitable)
4. Preparation before reuse/recycling (ordinary, safe steps only)
5. What not to do (include relevant safety and hygiene cautions)

If the image shows food scraps, discuss suitable composting or other
ordinary food-waste reduction options. Do not recommend eating food that
may be spoiled. If the image shows a gas cylinder, chemical container,
battery, medical waste, sharp object, or other hazardous item, do not
suggest repurposing or handling it; advise keeping away and asking a
responsible adult or the relevant authorized collection service.
Do not claim that an item is recyclable everywhere. Keep suggestions
practical and explain that local rules vary.
"""
    image_part = types.Part.from_bytes(
        data=image_buffer.getvalue(),
        mime_type="image/jpeg",
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[prompt, image_part],
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini did not return a text response.")
    return answer


@st.cache_data(ttl=86400, show_spinner=False)
def load_india_waste_report():
    """Download the official Parliament PDF and extract page-wise text."""
    response = requests.get(
        INDIA_WASTE_REPORT_URL,
        headers={"User-Agent": "EcoVisionAI/1.0"},
        timeout=60,
    )
    response.raise_for_status()
    pdf_bytes = response.content
    if not pdf_bytes.startswith(b"%PDF"):
        raise ValueError(
            "The Government report URL did not return a PDF file. "
            "Please try again later."
        )

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            paragraphs = [
                part.strip()
                for part in re.split(r"\n\s*\n", page_text)
                if len(part.strip()) > 60
            ]
            if not paragraphs and page_text.strip():
                paragraphs = [page_text.strip()]
            for paragraph in paragraphs:
                pages.append(
                    {"page": page_number, "text": paragraph[:3500]}
                )

    if not pages:
        raise ValueError(
            "The PDF was downloaded, but no searchable text could be extracted."
        )
    return pdf_bytes, pages


def retrieve_report_chunks(question: str, page_chunks: list, top_k: int = 5):
    """Simple local keyword retrieval over text extracted from the official PDF."""
    stop_words = {
        "what", "when", "where", "which", "who", "why", "how", "the", "and",
        "for", "from", "with", "that", "this", "are", "was", "were", "is",
        "in", "on", "of", "to", "a", "an", "as", "by", "it", "about",
        "india", "please", "explain", "tell", "me", "give", "show",
    }
    query_terms = {
        word.lower()
        for word in re.findall(r"[A-Za-z0-9]+", question)
        if len(word) > 2 and word.lower() not in stop_words
    }
    if not query_terms:
        return []

    scored = []
    for chunk in page_chunks:
        words = [
            word.lower()
            for word in re.findall(r"[A-Za-z0-9]+", chunk["text"])
        ]
        word_set = set(words)
        overlap = len(query_terms & word_set)
        if overlap:
            score = overlap / (len(query_terms) ** 0.5)
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

@st.cache_data(ttl=86400, show_spinner=False)
def load_project_guide():
    """Load the EcoVision project guide and extract page-wise text."""

    if not PROJECT_GUIDE_PDF.exists():
        raise FileNotFoundError(
            "EcoVision_AI_Project_Guide.pdf is missing. "
            "Upload it to the same folder as app.py."
        )

    from pypdf import PdfReader

    reader = PdfReader(str(PROJECT_GUIDE_PDF))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            pages.append({
                "page": page_number,
                "text": page_text[:5000]
            })

    if not pages:
        raise ValueError("No searchable text found in the project PDF.")

    return pages


def answer_from_project_guide(question: str, retrieved_chunks: list) -> str:
    """Answer questions using only retrieved EcoVision project guide passages."""

    if not retrieved_chunks:
        return (
            "I could not find relevant information in the EcoVision "
            "project guide. Try asking about project features, CNN models, "
            "majority voting, Streamlit, Gemini, or RAG."
        )

    api_key = get_gemini_api_key()

    context = "\n\n".join(
        f"[Source page {item['page']}]\n{item['text']}"
        for item in retrieved_chunks
    )

    if not api_key:
        return (
            "Gemini is not configured. Here are the relevant passages "
            "from the EcoVision project guide:\n\n" + context
        )

    from google import genai

    prompt = f"""
You are the EcoVision AI project documentation assistant.

Answer the user's question using ONLY the project guide excerpts below.

Rules:
- Do not invent project features or implementation details.
- Do not use information from the Indian waste survey.
- If the answer is not in the excerpts, clearly say so.
- Explain technical concepts in beginner-friendly language.
- Cite relevant source pages using [Page X].

PROJECT GUIDE EXCERPTS:
{context}

USER QUESTION:
{question}
"""

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    answer = getattr(response, "text", None)

    if not answer:
        raise RuntimeError("Gemini did not return a project-based answer.")

    return answer


def answer_from_india_report(question: str, retrieved_chunks: list) -> str:
    """Generate a grounded answer using only retrieved report passages."""
    if not retrieved_chunks:
        return (
            "I could not find a relevant passage for this question in the "
            "loaded Government of India report. Try asking about waste "
            "generation, collection, processing, state-wise figures, or "
            "urban waste-management strategy."
        )

    api_key = get_gemini_api_key()
    if not api_key:
        excerpts = "\n\n".join(
            f"[Source page {item['page']}]\n{item['text']}"
            for item in retrieved_chunks
        )
        return (
            "Gemini is not configured, so here are the most relevant "
            "retrieved passages from the official report:\n\n" + excerpts
        )

    from google import genai

    context = "\n\n".join(
        f"[Source page {item['page']}]\n{item['text']}"
        for item in retrieved_chunks
    )
    prompt = f"""
Answer the user's question using ONLY the report excerpts below.
Do not add outside facts or invent figures. If the excerpts do not contain
the answer, clearly say that the report excerpts do not provide it.
Keep units and reporting years exactly as stated. Distinguish CPCB data
from Swachhatam portal data if both appear. Cite each factual point with
the page marker, such as [Page 2].

REPORT: {INDIA_WASTE_REPORT_TITLE}

EXCERPTS:
{context}

USER QUESTION:
{question}
"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini did not return a report-based answer.")
    return answer


def create_rag_answer_pdf(question: str, answer: str, retrieved_chunks: list) -> bytes:
    """Create a PDF containing the RAG answer and retrieved source excerpts."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("EcoVision AI — India Waste Survey Research", styles["Title"]),
        Spacer(1, 4 * mm),
        Paragraph(
            "Generated: " + datetime.now().strftime("%d %b %Y, %H:%M:%S"),
            styles["Normal"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("Question", styles["Heading2"]),
        Paragraph(xml_escape(question), styles["BodyText"]),
        Spacer(1, 4 * mm),
        Paragraph("Answer based on retrieved report passages", styles["Heading2"]),
    ]
    for paragraph in re.split(r"\n\s*\n", answer):
        cleaned = xml_escape(paragraph.strip()).replace("\n", "<br/>")
        if cleaned:
            story.append(Paragraph(cleaned, styles["BodyText"]))
            story.append(Spacer(1, 2 * mm))

    story.extend([
        Spacer(1, 4 * mm),
        Paragraph("Retrieved evidence", styles["Heading2"]),
        Paragraph(xml_escape(INDIA_WASTE_REPORT_TITLE), styles["Italic"]),
    ])
    for item in retrieved_chunks:
        excerpt = xml_escape(item["text"][:1800]).replace("\n", "<br/>")
        story.append(Spacer(1, 2 * mm))
        story.append(
            Paragraph(f"<b>Source page {item['page']}</b>", styles["Heading3"])
        )
        story.append(Paragraph(excerpt, styles["BodyText"]))

    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            "Source PDF: " + xml_escape(INDIA_WASTE_REPORT_URL),
            styles["Italic"],
        )
    )
    doc.build(story)
    return buffer.getvalue()


# ============================================================
# 8. SHARED DISPLAY HELPERS
# ============================================================

def show_prediction(image: Image.Image, image_name: str):
    results, final_class, voting_message = predict_all(image)
    info = WASTE_INFO[final_class]

    save_history(image_name, results, final_class)

    st.markdown(
        f"""
        <div class="result-card">
            <h2>♻️ {final_class.replace('_', ' ')}</h2>
            <p>{voting_message}</p>
            <p><b>Model agreement:</b>
            {sum(r['class'] == final_class for r in results.values())}/3</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Individual model comparison")
    comparison = comparison_dataframe(results)
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.subheader("Waste information")
    st.write("**Description:**", info["description"])
    st.write("**Disposal:**", info["disposal"])
    st.write("**Recycling:**", info["recycling"])

    st.subheader("Model confidence")
    confidence_frame = comparison.set_index("Model")[["Confidence (%)"]]
    st.bar_chart(confidence_frame)

    col1, col2 = st.columns(2)

    with col1:
        try:
            audio_path = create_voice_file(final_class)
            if audio_path and audio_path.exists():
                st.audio(str(audio_path))
        except Exception as exc:
            st.warning(f"Could not create voice output: {exc}")

    with col2:
        try:
            pdf_bytes = create_pdf_report(
                image, results, final_class, voting_message
            )
            st.download_button(
                "📄 Download PDF report",
                data=pdf_bytes,
                file_name=(
                    "EcoVision_Report_"
                    + datetime.now().strftime("%Y%m%d_%H%M%S")
                    + ".pdf"
                ),
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Could not generate PDF report: {exc}")

    st.success("Prediction saved to the history CSV.")
    st.caption(f"History CSV location: {HISTORY_CSV}")


# ============================================================
# 9. LIVE WEBCAM PROCESSOR
# ============================================================

# The video processor performs inference on webcam frames and draws the
# current ensemble result onto the returned video. This avoids trying to
# update Streamlit widgets directly from the video-processing thread.

try:
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    import av

    class WasteVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.last_result = "Waiting for camera..."
            self.last_comparison = ""
            self.frame_counter = 0

        def recv(self, frame):
            image = frame.to_image().convert("RGB")
            self.frame_counter += 1

            # Run inference every 8 frames to reduce CPU/GPU load.
            if self.frame_counter % 8 == 0:
                try:
                    results, final_class, _ = predict_all(image)
                    comparison = " | ".join(
                        f"{name}: {value['class'].replace('_', ' ')} "
                        f"({value['confidence']:.1f}%)"
                        for name, value in results.items()
                    )
                    with self.lock:
                        self.last_result = final_class.replace("_", " ")
                        self.last_comparison = comparison
                except Exception as exc:
                    with self.lock:
                        self.last_result = f"Prediction error: {str(exc)[:70]}"

            with self.lock:
                label = self.last_result
                comparison_text = self.last_comparison

            annotated = image.copy()
            draw = ImageDraw.Draw(annotated)
            draw.rectangle(
                [(0, 0), (annotated.width, 78)],
                fill=(12, 65, 39),
            )
            draw.text((12, 10), f"EcoVision AI: {label}", fill="white")
            draw.text(
                (12, 39),
                comparison_text[:150],
                fill=(220, 245, 225),
            )

            return av.VideoFrame.from_image(annotated)

except ImportError:
    VideoProcessorBase = None
    WebRtcMode = None
    webrtc_streamer = None


# ============================================================
# 10. APPLICATION HEADER AND SIDEBAR
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🌱 EcoVision AI</h1>
        <p>Smart Waste Classification and Recycling Assistant</p>
        <p>Three CNN models • Gemini image insights • India waste-report RAG • Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("♻️ EcoVision AI")
    st.caption("Waste classification dashboard")
    st.markdown("---")
    st.write("**Classification categories**")
    st.write("⚫ Non-Recyclable")
    st.write("🟢 Organic")
    st.write("🔵 Recyclable")
    st.markdown("---")
    st.caption("CNN models: 3")
    st.caption("Ensemble: Majority voting")
    st.caption("History: CSV")
    st.caption("AI: Gemini vision + RAG")


# Check model availability early and show a useful message.
try:
    loaded_models = load_models()
    st.sidebar.success("All 3 CNN models loaded")
except Exception as model_error:
    st.error(str(model_error))
    st.info(
        "Put all three model files in the same folder as app.py, "
        "then restart Streamlit."
    )
    st.stop()


# ============================================================
# 11. STREAMLIT TABS
# ============================================================

tab_home, tab_camera, tab_analytics, tab_guide, tab_project_rag, tab_rag, tab_about = st.tabs(
    [
        "🏠 Image Classification",
        "📷 Live Camera",
        "📊 Reports & Analytics",
        "♻️ Waste Guide",
        "🤖 Project RAG Chatbot",
        "🇮🇳 India Waste Survey",
        "ℹ️ About",
    ]
)

# -------------------- TAB 1: IMAGE CLASSIFICATION --------------------

with tab_home:
    st.header("Upload a waste image")
    st.write(
        "Upload a clear image of one waste item. All three CNN models "
        "will classify it and their results will be combined."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        key="waste_image_uploader",
    )

    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file).convert("RGB")
            left, right = st.columns([1, 1])

            with left:
                st.image(
                    uploaded_image,
                    caption="Uploaded waste image",
                    use_container_width=True,
                )

            with right:
                st.info("Image loaded successfully.")
                st.write(f"Image dimensions: {uploaded_image.width} × {uploaded_image.height}")
                if st.button(
                    "🔍 Classify Waste",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Running all three CNN models..."):
                        st.session_state["last_uploaded_image"] = uploaded_image
                        st.session_state["last_image_name"] = uploaded_file.name
                        try:
                            results, final_class, voting_message = predict_all(
                                uploaded_image
                            )
                            st.session_state["last_prediction"] = (
                                results, final_class, voting_message
                            )
                            save_history(
                                uploaded_file.name, results, final_class
                            )

                            # Automatically request reuse ideas after classification
                            # when a Gemini API key has been configured.
                            if get_gemini_api_key():
                                with st.spinner("Generating AI reuse suggestions..."):
                                    try:
                                        st.session_state["gemini_waste_analysis"] = (
                                            analyse_waste_image_with_gemini(uploaded_image)
                                        )
                                        st.session_state["gemini_analysis_image_name"] = uploaded_file.name
                                        st.session_state["gemini_analysis_error"] = ""
                                    except Exception as ai_exc:
                                        # Keep the CNN prediction even if Gemini is unavailable.
                                        st.session_state["gemini_waste_analysis"] = ""
                                        st.session_state["gemini_analysis_error"] = str(ai_exc)
                        except Exception as exc:
                            st.error(f"Classification failed: {exc}")

            if "last_prediction" in st.session_state:
                # Only display the stored prediction if it belongs to the
                # currently selected uploaded image.
                if st.session_state.get("last_image_name") == uploaded_file.name:
                    results, final_class, voting_message = st.session_state["last_prediction"]
                    info = WASTE_INFO[final_class]

                    st.markdown("---")
                    st.subheader(
                        f"Final prediction: {final_class.replace('_', ' ')}"
                    )
                    st.write(voting_message)
                    st.write(
                        "**Model agreement:** "
                        f"{sum(r['class'] == final_class for r in results.values())}/3"
                    )

                    comparison = comparison_dataframe(results)
                    st.dataframe(
                        comparison,
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.bar_chart(
                        comparison.set_index("Model")[["Confidence (%)"]]
                    )

                    st.subheader("Waste information")
                    st.write("**Description:**", info["description"])
                    st.write("**Disposal:**", info["disposal"])
                    st.write("**Recycling:**", info["recycling"])

                    st.markdown("---")
                    st.subheader("✨ AI reuse suggestions and image analysis")
                    st.write(
                        "When your Gemini API key is configured, suggestions are "
                        "generated automatically after classification. You can also "
                        "request a fresh analysis below."
                    )

                    if st.button(
                        "✨ Analyse image with Gemini",
                        key="gemini_image_analysis",
                        type="primary",
                    ):
                        with st.spinner("Gemini is analysing the image..."):
                            try:
                                st.session_state["gemini_waste_analysis"] = (
                                    analyse_waste_image_with_gemini(uploaded_image)
                                )
                                st.session_state["gemini_analysis_image_name"] = uploaded_file.name
                            except Exception as exc:
                                st.session_state["gemini_waste_analysis"] = ""
                                st.error(f"Gemini image analysis failed: {exc}")

                    if (
                        st.session_state.get("gemini_analysis_image_name") == uploaded_file.name
                        and st.session_state.get("gemini_waste_analysis")
                    ):
                        st.markdown("### AI analysis and useful suggestions")
                        st.markdown(st.session_state["gemini_waste_analysis"])

                    audio_col, pdf_col = st.columns(2)
                    with audio_col:
                        if st.button("🔊 Generate voice guidance"):
                            audio_path = create_voice_file(final_class)
                            if audio_path and audio_path.exists():
                                st.audio(str(audio_path))

                    with pdf_col:
                        pdf_bytes = create_pdf_report(
                            uploaded_image, results, final_class, voting_message
                        )
                        st.download_button(
                            "📄 Download PDF report",
                            data=pdf_bytes,
                            file_name="EcoVision_Waste_Report.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )

        except Exception as exc:
            st.error(f"Unable to read the uploaded image: {exc}")
    else:
        st.info("Upload an image to begin classification.")


# -------------------- TAB 2: LIVE CAMERA --------------------

with tab_camera:
    st.header("Live Image Capture")
    st.write("Capture a waste image and classify it using all three CNN models.")

    captured_image = st.camera_input("Take a picture")

    if captured_image is not None:
        image = Image.open(captured_image).convert("RGB")

        st.image(
            image,
            caption="Captured Waste Image",
            use_container_width=True
        )

        if st.button(
            "🔍 Classify Image",
            key="camera_classify",
            type="primary"
        ):
            with st.spinner("Running all three CNN models..."):
                try:
                    results, final_class, voting_message = predict_all(image)

                    # Save prediction to history
                    camera_filename = (
                        "Camera_"
                        + datetime.now().strftime("%Y%m%d_%H%M%S")
                        + ".jpg"
                    )
                    save_history(camera_filename, results, final_class)

                    # Store results so they remain visible after reruns
                    st.session_state["camera_prediction"] = (
                        results, final_class, voting_message
                    )
                    st.session_state["camera_prediction_image"] = (
                        captured_image.getvalue()
                    )

                except Exception as exc:
                    st.error(f"Classification failed: {exc}")

        # Display results for the currently captured image
        if (
            st.session_state.get("camera_prediction_image")
            == captured_image.getvalue()
            and "camera_prediction" in st.session_state
        ):
            results, final_class, voting_message = (
                st.session_state["camera_prediction"]
            )

            info = WASTE_INFO[final_class]

            st.markdown("---")
            st.subheader(
                f"Final prediction: {final_class.replace('_', ' ')}"
            )
            st.success(voting_message)

            st.write(
                "**Model agreement:** "
                f"{sum(r['class'] == final_class for r in results.values())}/3"
            )

            st.subheader("Individual CNN model predictions")
            comparison = comparison_dataframe(results)

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Model confidence")
            st.bar_chart(
                comparison.set_index("Model")[["Confidence (%)"]]
            )

            st.subheader("Waste information")
            st.write("**Description:**", info["description"])
            st.write("**Disposal:**", info["disposal"])
            st.write("**Recycling:**", info["recycling"])

            pdf_bytes = create_pdf_report(
                image, results, final_class, voting_message
            )

            st.download_button(
                "📄 Download Camera Prediction Report",
                data=pdf_bytes,
                file_name="EcoVision_Camera_Report.pdf",
                mime="application/pdf"
            )
# -------------------- TAB 3: HISTORY AND ANALYTICS --------------------

with tab_analytics:
    st.header("Prediction history and analytics")

    if st.button("🔄 Refresh history"):
        st.rerun()

    history_df = load_history()

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total predictions", len(history_df))

    if not history_df.empty:
        most_common = history_df["Final Prediction"].mode()
        metric2.metric(
            "Most common category",
            most_common.iloc[0].replace("_", " ") if not most_common.empty else "N/A",
        )
        metric3.metric(
            "Categories detected",
            history_df["Final Prediction"].nunique(),
        )

        st.subheader("Saved prediction history")
        st.dataframe(
            history_df.sort_values("Timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇️ Download prediction history CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="waste_prediction_history.csv",
            mime="text/csv",
        )

        st.subheader("Prediction count by category")
        category_counts = (
            history_df["Final Prediction"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
        )
        st.bar_chart(category_counts)

        st.subheader("CNN model comparison")
        model_rows = []
        for model_name in MODEL_PATHS:
            pred_col = f"{model_name} Prediction"
            conf_col = f"{model_name} Confidence"
            if pred_col in history_df.columns and conf_col in history_df.columns:
                valid_conf = pd.to_numeric(
                    history_df[conf_col], errors="coerce"
                ).dropna()
                model_rows.append(
                    {
                        "Model": model_name,
                        "Average confidence (%)": (
                            round(valid_conf.mean(), 2)
                            if not valid_conf.empty else 0
                        ),
                        "Predictions recorded": history_df[pred_col].notna().sum(),
                    }
                )

        if model_rows:
            model_comparison = pd.DataFrame(model_rows)
            st.dataframe(
                model_comparison,
                use_container_width=True,
                hide_index=True,
            )
            st.bar_chart(
                model_comparison.set_index("Model")[["Average confidence (%)"]]
            )

        st.caption(
            "Average confidence is not the same as model accuracy. "
            "Accuracy requires ground-truth labels for the images."
        )
    else:
        st.info("No predictions have been saved yet. Classify an image first.")

    st.caption(f"CSV storage path: {HISTORY_CSV}")


# -------------------- TAB 4: WASTE GUIDE --------------------

with tab_guide:
    st.header("Waste information and disposal guide")
    st.write(
        "These are general suggestions. Follow your local municipal rules "
        "because recycling acceptance varies by location."
    )

    guide_col1, guide_col2, guide_col3 = st.columns(3)

    with guide_col1:
        st.subheader("⚫ Non-Recyclable")
        st.write(WASTE_INFO["Non_Recyclable"]["description"])
        st.write("**Disposal**")
        st.write(WASTE_INFO["Non_Recyclable"]["disposal"])
        st.write("**Recycling / recovery**")
        st.write(WASTE_INFO["Non_Recyclable"]["recycling"])

    with guide_col2:
        st.subheader("🟢 Organic")
        st.write(WASTE_INFO["Organic"]["description"])
        st.write("**Disposal**")
        st.write(WASTE_INFO["Organic"]["disposal"])
        st.write("**Recycling / recovery**")
        st.write(WASTE_INFO["Organic"]["recycling"])

    with guide_col3:
        st.subheader("🔵 Recyclable")
        st.write(WASTE_INFO["Recyclable"]["description"])
        st.write("**Disposal**")
        st.write(WASTE_INFO["Recyclable"]["disposal"])
        st.write("**Recycling / recovery**")
        st.write(WASTE_INFO["Recyclable"]["recycling"])
# -------------------- PROJECT GUIDE RAG CHATBOT --------------------

with tab_project_rag:

    st.header("🤖 EcoVision AI — Project RAG Chatbot")

    st.write(
        "Ask questions about the EcoVision AI project. "
        "Answers are generated using the separate 10-page project guide."
    )

    if PROJECT_GUIDE_PDF.exists():
        st.download_button(
            "📘 Download EcoVision AI Project Guide",
            data=PROJECT_GUIDE_PDF.read_bytes(),
            file_name="EcoVision_AI_Project_Guide.pdf",
            mime="application/pdf"
        )
    else:
        st.error(
            "Project guide PDF not found. Upload it beside app.py."
        )

    if st.button("📥 Load Project Guide", key="load_project_guide"):
        with st.spinner("Loading EcoVision project guide..."):
            try:
                project_chunks = load_project_guide()

                st.session_state["project_guide_chunks"] = project_chunks

                st.success(
                    f"Project guide loaded successfully. "
                    f"{len(project_chunks)} pages indexed."
                )

            except Exception as exc:
                st.error(f"Could not load project guide: {exc}")

    if "project_guide_chunks" in st.session_state:

        st.markdown("---")
        st.subheader("Ask about EcoVision AI")

        project_question = st.text_area(
            "Enter your project-related question",
            placeholder=(
                "Example: How does majority voting work in EcoVision AI?"
            ),
            key="project_rag_question",
            height=100
        )

        if st.button(
            "🔎 Ask Project Chatbot",
            key="ask_project_rag"
        ):

            if not project_question.strip():
                st.warning("Please enter a question.")

            else:
                retrieved = retrieve_report_chunks(
                    project_question,
                    st.session_state["project_guide_chunks"],
                    top_k=5
                )

                st.session_state["project_rag_retrieved"] = retrieved

                with st.spinner("Generating answer from project guide..."):
                    try:
                        answer = answer_from_project_guide(
                            project_question,
                            retrieved
                        )

                        st.session_state["project_rag_answer"] = answer
                        st.session_state["project_rag_answer_question"] = (
                            project_question
                        )

                    except Exception as exc:
                        st.error(f"Could not generate answer: {exc}")

        if (
            st.session_state.get("project_rag_answer")
            and st.session_state.get("project_rag_answer_question")
            == project_question
        ):

            st.markdown("### 💡 Answer")

            st.markdown(
                st.session_state["project_rag_answer"]
            )

            retrieved = st.session_state.get(
                "project_rag_retrieved", []
            )

            if retrieved:
                with st.expander("View project guide source pages"):

                    for item in retrieved:
                        st.markdown(f"**Page {item['page']}**")
                        st.write(item["text"])
# -------------------- TAB 5: INDIA WASTE SURVEY — RAG --------------------

with tab_rag:
    st.header("🇮🇳 India Waste Survey — Ask the Report (RAG)")
    st.write(
        "Ask questions about India's urban waste-management data. EcoVision AI "
        "retrieves relevant passages from an official Government of India "
        "Parliament document and uses those passages to prepare an answer."
    )

    st.info(
        "Source: Rajya Sabha Starred Question No. 82, "
        "“Strategy Followed for Urban Waste Management”, answered "
        "8 December 2025. Figures in the document use different reporting "
        "systems and years; the answer will preserve those distinctions."
    )

    if st.button("📥 Load official India waste report", type="primary"):
        with st.spinner("Downloading and indexing the official report..."):
            try:
                pdf_bytes, page_chunks = load_india_waste_report()
                st.session_state["india_report_pdf"] = pdf_bytes
                st.session_state["india_report_chunks"] = page_chunks
                st.success(
                    f"Report loaded. Extracted {len(page_chunks)} searchable "
                    "text sections."
                )
            except Exception as exc:
                st.error(f"Could not load the Government report: {exc}")

    if "india_report_pdf" in st.session_state:
        st.download_button(
            "⬇️ Download official Government report PDF",
            data=st.session_state["india_report_pdf"],
            file_name="India_Urban_Waste_Management_Official_Report.pdf",
            mime="application/pdf",
        )
        st.caption(
            "The source PDF is an official parliamentary document. "
            "The app retrieves text from it locally for question answering."
        )

        st.markdown("---")
        st.subheader("Ask a question about the report")
        rag_question = st.text_area(
            "Your question",
            placeholder=(
                "Example: How much municipal solid waste was generated "
                "and processed in 2023–24?"
            ),
            height=100,
            key="india_rag_question",
        )

        if st.button("🔎 Retrieve information and generate answer"):
            if not rag_question.strip():
                st.warning("Please enter a question.")
            else:
                retrieved = retrieve_report_chunks(
                    rag_question,
                    st.session_state["india_report_chunks"],
                    top_k=5,
                )
                st.session_state["india_rag_retrieved"] = retrieved

                with st.spinner("Preparing an answer from the retrieved passages..."):
                    try:
                        answer = answer_from_india_report(rag_question, retrieved)
                        st.session_state["india_rag_answer"] = answer
                        st.session_state["india_rag_answer_question"] = rag_question
                    except Exception as exc:
                        st.error(f"Could not generate the report answer: {exc}")

        if (
            st.session_state.get("india_rag_answer")
            and st.session_state.get("india_rag_answer_question") == rag_question
        ):
            st.markdown("### Answer")
            st.markdown(st.session_state["india_rag_answer"])

            retrieved = st.session_state.get("india_rag_retrieved", [])
            if retrieved:
                with st.expander("View retrieved source passages"):
                    for item in retrieved:
                        st.markdown(f"**Source page {item['page']}**")
                        st.write(item["text"])

            answer_pdf = create_rag_answer_pdf(
                rag_question,
                st.session_state["india_rag_answer"],
                retrieved,
            )
            st.download_button(
                "📄 Download RAG answer as PDF",
                data=answer_pdf,
                file_name="EcoVision_India_Waste_RAG_Report.pdf",
                mime="application/pdf",
            )
    else:
        st.caption("Load the official report to enable retrieval and question answering.")


# -------------------- TAB 5: ABOUT --------------------

with tab_about:
    st.header("About EcoVision AI")
    st.write(
        "EcoVision AI is a waste classification assistant that combines "
        "the predictions of three independently trained CNN models."
    )

    st.subheader("Project features")
    feature_data = [
        ("AI", "Three CNN models with majority voting; Gemini image analysis"),
        ("Prediction", "Classification and confidence scores"),
        ("Camera", "Live webcam inference"),
        ("Accessibility", "Text-to-speech voice guidance"),
        ("Guidance", "Waste information, AI reuse ideas, disposal and recycling suggestions"),
        ("RAG", "Question answering grounded in an official India waste-management report"),
        ("Reports", "Downloadable PDF classification reports"),
        ("Storage", "CSV prediction history; configurable Google Drive path"),
        ("Analytics", "Prediction charts and model confidence comparison"),
        ("Interface", "Streamlit multi-tab dashboard"),
    ]
    st.table(
        pd.DataFrame(feature_data, columns=["Category", "Features"])
    )

    st.subheader("Technology stack")
    st.write(
        "Python • TensorFlow / Keras • Streamlit • Streamlit-WebRTC • "
        "NumPy • Pandas • Pillow • gTTS • ReportLab • Google Gen AI SDK • pypdf • Requests"
    )

    st.info(
        "The CNN models must be trained for the same three classes and "
        "must use the same RGB / 0–1 preprocessing convention used here. "
        "If your training pipeline used different preprocessing, update "
        "preprocess_image() to match it."
    )

st.markdown("---")
st.caption("EcoVision AI | Smart Waste Classification and Recycling Assistant")
