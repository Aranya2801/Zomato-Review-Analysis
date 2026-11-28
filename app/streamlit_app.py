"""Small demo app: paste a review, see what each method says.

    streamlit run app/streamlit_app.py

Uses results/models/best_model.joblib if you've run the experiments,
otherwise trains the word+char LR on the fly (~20s the first time).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from zomato.aspects import aspect_scores
from zomato.data import load_clean
from zomato.lexicon import score_to_label, textblob_polarity, vader_compound
from zomato.models import build

MODEL_PATH = ROOT / "results" / "models" / "best_model.joblib"
LEX_JSON = ROOT / "results" / "02_lexicon.json"

st.set_page_config(page_title="Zomato review sentiment", layout="centered")


@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = load_clean()
    return build("lr_word_char").fit(df["review"], df["label"])


@st.cache_data
def vader_thresholds():
    # thresholds tuned on the train split in experiments/02
    if LEX_JSON.exists():
        neg, pos = json.loads(LEX_JSON.read_text())["test"]["vader_food_tuned_thr"]["thresholds_neg_pos"]
        return neg, pos
    return -0.05, 0.05


st.title("Zomato review sentiment")
st.caption("Bangalore Zomato reviews · TF-IDF + logistic regression vs. lexicon baselines")

text = st.text_area("Review", "The biryani was really good but the delivery took over an hour and it came cold.",
                    height=120)

if text.strip():
    model = get_model()
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    neg, pos = vader_thresholds()

    v = vader_compound(text, domain=True)
    tb = textblob_polarity(text)

    c1, c2, c3 = st.columns(3)
    c1.metric("Model", classes[int(np.argmax(proba))], f"{proba.max():.0%} conf.", delta_color="off")
    c2.metric("VADER (+food words)", score_to_label(v, pos, neg), f"{v:+.2f}", delta_color="off")
    c3.metric("TextBlob", score_to_label(tb), f"{tb:+.2f}", delta_color="off")

    st.bar_chart(pd.Series(proba, index=classes, name="probability"))

    st.subheader("Aspects")
    asp = {k: v for k, v in aspect_scores(text).items() if not np.isnan(v)}
    if asp:
        st.dataframe(pd.DataFrame({"aspect": list(asp), "VADER score": [round(x, 2) for x in asp.values()]}),
                     hide_index=True)
    else:
        st.write("No aspect keywords found.")

    st.caption("Note: neutral (3-star) reviews are the weak spot - test F1 for that class is only ~0.48. "
               "See README for details.")
