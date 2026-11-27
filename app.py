"""
Language Identifier - Streamlit app
Loads the pre-trained model DIRECTLY from the Hugging Face Hub (no local weights, no training).
Model: papluca/xlm-roberta-base-language-detection  (selected in the notebook, restricted 10-language mode)
"""
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "papluca/xlm-roberta-base-language-detection"
MAX_LEN = 256  # same truncation as in the notebook

TARGET = ["en", "ur", "ar", "fr", "es", "de", "zh", "hi", "it", "pt"]
NAMES = {"en": "English", "ur": "Urdu", "ar": "Arabic", "fr": "French", "es": "Spanish",
         "de": "German", "zh": "Chinese", "hi": "Hindi", "it": "Italian", "pt": "Portuguese"}
FLAGS = {"en": "🇬🇧", "ur": "🇵🇰", "ar": "🇸🇦", "fr": "🇫🇷", "es": "🇪🇸",
         "de": "🇩🇪", "zh": "🇨🇳", "hi": "🇮🇳", "it": "🇮🇹", "pt": "🇵🇹"}

EXAMPLES = {
    "English": "The weather is lovely today, so we are going for a walk in the park.",
    "Urdu": "آج موسم بہت اچھا ہے، اس لیے ہم پارک میں سیر کے لیے جا رہے ہیں۔",
    "Arabic": "الطقس جميل اليوم، لذلك سنذهب في نزهة إلى الحديقة.",
    "French": "Il fait très beau aujourd'hui, nous allons donc nous promener au parc.",
    "Spanish": "Hoy hace un día maravilloso, así que vamos a pasear por el parque.",
    "German": "Das Wetter ist heute wunderschön, deshalb gehen wir im Park spazieren.",
    "Chinese": "今天天气非常好，所以我们去公园散步。",
    "Hindi": "आज मौसम बहुत अच्छा है, इसलिए हम पार्क में टहलने जा रहे हैं।",
    "Italian": "Oggi il tempo è bellissimo, quindi andiamo a fare una passeggiata al parco.",
    "Portuguese": "O tempo está lindo hoje, por isso vamos passear no parque.",
}

st.set_page_config(page_title="Language Identifier", page_icon="🌍", layout="centered")

st.markdown(
    """
    <style>
      .hero {padding: 1.4rem 1.6rem; border-radius: 16px; color: white;
             background: linear-gradient(135deg, #1e3a8a 0%, #7c3aed 100%); margin-bottom: 1.2rem;}
      .hero h1 {margin: 0; font-size: 2rem;}
      .hero p {margin: .3rem 0 0 0; opacity: .9;}
      .result {padding: 1.2rem 1.4rem; border-radius: 14px; border: 1px solid rgba(128,128,128,.3);
               text-align: center; margin: .8rem 0;}
      .result .lang {font-size: 2.2rem; font-weight: 700;}
      .result .conf {font-size: 1.1rem; opacity: .8;}
    </style>
    <div class="hero"><h1>🌍 Language Identifier</h1>
    <p>Detects one of 10 languages: English, Urdu, Arabic, French, Spanish, German, Chinese, Hindi, Italian, Portuguese.</p></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model from Hugging Face (first run only)...")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, low_cpu_mem_usage=True).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    # Group matrix: maps each model label to one of the 10 project languages (labels are plain ISO codes).
    G = np.zeros((len(id2label), len(TARGET)), dtype=np.float32)
    for i, lab in id2label.items():
        if lab in TARGET:
            G[i, TARGET.index(lab)] = 1.0
    return tok, model, G


@torch.no_grad()
def predict(text: str):
    tok, model, G = load_model()
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    probs = torch.softmax(model(**enc).logits.float(), dim=-1).numpy()[0]
    scores = probs @ G                 # restricted to the 10 project languages
    in_scope = float(scores.sum())     # probability mass the model puts on the 10 languages
    scores = scores / max(in_scope, 1e-9)
    return scores, in_scope


if "text" not in st.session_state:
    st.session_state.text = ""

st.subheader("Try an example")
cols = st.columns(5)
for i, (name, sample) in enumerate(EXAMPLES.items()):
    if cols[i % 5].button(name, use_container_width=True, key=f"ex_{name}"):
        st.session_state.text = sample

text = st.text_area("Enter text", key="text", height=140,
                    placeholder="Type or paste text in any of the 10 supported languages...")

if st.button("Identify language", type="primary", use_container_width=True):
    if len(text.strip()) < 3:
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analysing..."):
            scores, in_scope = predict(text.strip())
        order = np.argsort(-scores)
        best = TARGET[order[0]]

        st.markdown(
            f"<div class='result'><div class='lang'>{FLAGS[best]} {NAMES[best]}</div>"
            f"<div class='conf'>Confidence: {scores[order[0]]:.1%}</div></div>",
            unsafe_allow_html=True,
        )

        if in_scope < 0.5:
            st.warning("The model thinks this text is probably in a language outside these 10. "
                       "The result above is only the closest match.")
        elif len(text.strip()) < 15:
            st.info("Very short text: results are less reliable (the model was evaluated on full sentences/paragraphs).")
        elif scores[order[0]] < 0.7:
            st.info("Low confidence: the text may be mixed-language or very short.")

        df = pd.DataFrame({"Language": [f"{FLAGS[TARGET[i]]} {NAMES[TARGET[i]]}" for i in order],
                           "Probability": [float(scores[i]) for i in order]}).set_index("Language")
        st.bar_chart(df)
        with st.expander("Details"):
            st.dataframe(df.style.format("{:.2%}"), use_container_width=True)
            st.caption(f"Model: `{MODEL_ID}` (pre-trained, used as-is). Probabilities are renormalised over the 10 project languages.")

st.divider()
st.caption("Pre-trained XLM-RoBERTa model from Hugging Face · accuracy ≈ 97.7% on an 8,000-text WiLI-2018 test set · "
           "romanised Urdu/Hindi (Latin script) and code-mixed text were not evaluated.")
