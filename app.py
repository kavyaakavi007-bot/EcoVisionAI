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
