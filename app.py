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
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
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
# RECYCLING CENTER LOCATOR
# ============================================================



def find_recycling_centers(location):

    
    geolocator = Nominatim(
        user_agent="EcoVisionAI_Recycling_App_v1"
    )
    
    try:
        search_location = location.strip()
    
        place = geolocator.geocode(
            search_location,
            country_codes="in",
            addressdetails=True,
            exactly_one=True,
            timeout=20
        )
    
        print("SEARCH QUERY:", search_location)
        print("GEOCODING RESULT:", place)
    
        if place is None:
            return None, (
                "Location not found. Please enter a city or locality, "
                "for example: Madurai, Tamil Nadu."
            )
    
    except Exception as exc:
        print("GEOCODING ERROR:", repr(exc))
        return None, f"Location service error: {exc}"
    
    latitude = place.latitude
    longitude = place.longitude
    
    print("FOUND LOCATION:", place.address)
    print("LATITUDE:", latitude)
    print("LONGITUDE:", longitude)

    query = f"""
    [out:json][timeout:40];
    (
      nwr(around:25000,{latitude},{longitude})["amenity"="recycling"];
      nwr(around:25000,{latitude},{longitude})["recycling_type"="centre"];
    );
    out center tags;
    """
    endpoints = [
    "https://ovp.dresel.systems/api-as/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.vk.com/osm/tools/overpass/api/interpreter"
]

    elements = None
    errors = []

    for endpoint in endpoints:
        try:
            response = requests.post(
                endpoint,
                data={"data": query},
                headers={
                    "User-Agent": "EcoVisionAI/1.0"
                },
                timeout=60
            )

            response.raise_for_status()

            # Debugging information
            print("SERVER:", endpoint)
            print("FINAL URL:", response.url)
            print("REDIRECTS:", [r.status_code for r in response.history])
            print("STATUS:", response.status_code)
            print("CONTENT TYPE:", response.headers.get("Content-Type"))
            print("RESPONSE:", response.text[:1000])

            # Convert response to JSON only once
            try:
                data = response.json()

            except ValueError:
                errors.append(
                    f"""
                    SERVER: {endpoint}
                    FINAL URL: {response.url}
                    REDIRECTS: {
                        [(r.status_code, r.url, r.headers.get("Location"))
                         for r in response.history]
                    }
                    STATUS: {response.status_code}
                    CONTENT TYPE: {response.headers.get("Content-Type")}
                    RESPONSE: {response.text[:1000]}
                    """
                )
                continue

            if not isinstance(data, dict) or "elements" not in data:
                errors.append(
                    f"{endpoint}: JSON response has no elements field."
                )
                continue

            elements = data["elements"]
            print("TOTAL OSM RESULTS:", len(elements))
            break

        except requests.RequestException as exc:
            errors.append(
                f"{endpoint}: {type(exc).__name__}: {exc}"
            )

    if elements is None:
        return None, "All servers failed:\n" + "\n".join(errors)

    centers = []

    for element in elements:

        tags = element.get("tags", {})

        if "lat" in element and "lon" in element:
            center_lat = element["lat"]
            center_lon = element["lon"]

        elif "center" in element:
            center_lat = element["center"]["lat"]
            center_lon = element["center"]["lon"]

        else:
            continue

        distance = geodesic(
            (latitude, longitude),
            (center_lat, center_lon)
        ).km

        address_parts = [
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city")
        ]

        address = ", ".join(
            part for part in address_parts if part
        )

        centers.append({
            "Center Name": tags.get(
                "name", "Unnamed Recycling Center"
            ),
            "Address": address or "Address not available",
            "Distance (km)": round(distance, 2),
            "Latitude": center_lat,
            "Longitude": center_lon
        })

    centers.sort(key=lambda x: x["Distance (km)"])

    if not centers:
        return [], "No recycling centers found within 10 km."

    return centers, None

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
        <p>Three CNN models • Ensemble voting • Waste guidance • Analytics</p>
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

tab_home, tab_camera, tab_analytics, tab_guide, tab_recycling, tab_about = st.tabs(
    [
        "🏠 Image Classification",
        "📷 Live Camera",
        "📊 Reports & Analytics",
        "♻️ Waste Guide",
        "📍 Nearby Recycling Centers",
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
    st.header("Live webcam classification")
    st.write(
        "Allow camera access in your browser. The video processor runs "
        "the three CNN models periodically and overlays the ensemble result "
        "and individual model results on the video."
    )

    if webrtc_streamer is None:
        st.error(
            "Live webcam support is not installed. Run "
            "`pip install streamlit-webrtc av` and restart the app."
        )
    else:
        st.warning(
            "For webcam access, open the app through localhost or deploy it "
            "over HTTPS. Browser camera permission is required."
        )
        webrtc_streamer(
            key="ecovision-live-camera",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=WasteVideoProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False,
            },
            async_processing=True,
        )

    st.caption(
        "Live camera frames are used for on-screen inference and are not "
        "automatically stored in the prediction history."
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

# -------------------- TAB 5: NEARBY RECYCLING CENTERS --------------------

with tab_recycling:

    st.header("📍 Nearby Recycling Centers")

    st.write(
        "Find recycling centers and waste collection facilities "
        "near your city or locality."
    )

    location = st.text_input(
        "Enter your city or locality",
        placeholder="Example: Anna Nagar, Chennai"
    )

    if st.button("🔍 Find Nearby Centers", type="primary"):

        if not location.strip():
            st.warning("Please enter a location.")

        else:
            with st.spinner("Searching for nearby recycling centers..."):

                centers, error = find_recycling_centers(location)

                st.session_state["recycling_centers"] = centers
                st.session_state["recycling_error"] = error

    if "recycling_centers" in st.session_state:

        centers = st.session_state["recycling_centers"]
        error = st.session_state["recycling_error"]

        if error:
            st.info(error)

        elif centers:

            st.success(
                f"Found {len(centers)} recycling center(s) "
                "within 10 km."
            )

            map_data = pd.DataFrame([
                {
                    "lat": center["Latitude"],
                    "lon": center["Longitude"]
                }
                for center in centers
            ])

            st.subheader("Recycling Center Map")
            st.map(map_data)

            st.subheader("Available Centers")

            for index, center in enumerate(centers, start=1):

                with st.expander(
                    f"{index}. {center['Center Name']} "
                    f"({center['Distance (km)']} km)"
                ):

                    st.write("**Address:**", center["Address"])

                    st.write(
                        "**Distance:**",
                        f"{center['Distance (km)']} km"
                    )

                    directions_url = (
                        "https://www.google.com/maps/dir/?api=1"
                        f"&destination={center['Latitude']},"
                        f"{center['Longitude']}"
                    )

                    st.markdown(
                        f"[🗺️ Get Directions]({directions_url})"
                    )

            st.caption(
                "Please confirm opening hours and accepted materials "
                "with the center before visiting. Map listings may be "
                "incomplete or outdated."
            )
# -------------------- TAB 5: ABOUT --------------------

with tab_about:
    st.header("About EcoVision AI")
    st.write(
        "EcoVision AI is a waste classification assistant that combines "
        "the predictions of three independently trained CNN models."
    )

    st.subheader("Project features")
    feature_data = [
        ("AI", "Three CNN models with majority voting"),
        ("Prediction", "Classification and confidence scores"),
        ("Camera", "Live webcam inference"),
        ("Accessibility", "Text-to-speech voice guidance"),
        ("Guidance", "Waste information, disposal and recycling suggestions"),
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
        "NumPy • Pandas • Matplotlib • Pillow • gTTS • ReportLab"
    )

    st.info(
        "The CNN models must be trained for the same three classes and "
        "must use the same RGB / 0–1 preprocessing convention used here. "
        "If your training pipeline used different preprocessing, update "
        "preprocess_image() to match it."
    )

st.markdown("---")
st.caption("EcoVision AI | Smart Waste Classification and Recycling Assistant")
