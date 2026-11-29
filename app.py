"""
Language Identifier - premium Streamlit interface
Loads the pre-trained model DIRECTLY from the Hugging Face Hub (no local weights, no training).
Model: papluca/xlm-roberta-base-language-detection (restricted 10-language mode, as evaluated in the notebook)
"""
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "papluca/xlm-roberta-base-language-detection"
MAX_LEN = 256

TARGET = ["en", "ur", "ar", "fr", "es", "de", "zh", "hi", "it", "pt"]
NAMES = {"en": "English", "ur": "Urdu", "ar": "Arabic", "fr": "French", "es": "Spanish",
         "de": "German", "zh": "Chinese", "hi": "Hindi", "it": "Italian", "pt": "Portuguese"}
NATIVE = {"en": "English", "ur": "اردو", "ar": "العربية", "fr": "Français", "es": "Español",
          "de": "Deutsch", "zh": "中文", "hi": "हिन्दी", "it": "Italiano", "pt": "Português"}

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

st.set_page_config(page_title="Linguist · Language Identifier", page_icon="✦", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=Noto+Naskh+Arabic:wght@500;600&display=swap');
:root{--bg:#07070f;--card:rgba(255,255,255,.045);--line:rgba(255,255,255,.09);--txt:#ececf6;--mut:#8b8ba7;
--a:#8b5cf6;--b:#22d3ee;--c:#f472b6;}
header[data-testid="stHeader"],footer,#MainMenu,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.stApp{background:
radial-gradient(900px 500px at 12% -8%,rgba(139,92,246,.30),transparent 60%),
radial-gradient(800px 480px at 95% 4%,rgba(34,211,238,.20),transparent 60%),
radial-gradient(700px 520px at 50% 108%,rgba(244,114,182,.16),transparent 60%),var(--bg)!important;
color:var(--txt);font-family:'Inter',sans-serif}
.block-container{max-width:860px!important;padding-top:2.2rem!important;padding-bottom:3rem!important}
h1,h2,h3,p,label,span,div{font-family:'Inter',sans-serif}
.nav{display:flex;align-items:center;justify-content:space-between;margin-bottom:2.4rem}
.logo{display:flex;align-items:center;gap:.65rem;font-family:'Space Grotesk';font-weight:600;font-size:1.05rem;letter-spacing:.02em}
.logo i{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;font-style:normal;color:#fff;
background:linear-gradient(135deg,var(--a),var(--b));box-shadow:0 0 24px rgba(139,92,246,.55)}
.live{font-size:.74rem;color:var(--mut);border:1px solid var(--line);border-radius:99px;padding:.3rem .75rem;background:var(--card)}
.live b{display:inline-block;width:7px;height:7px;border-radius:50%;background:#34d399;margin-right:.45rem;box-shadow:0 0 10px #34d399;animation:pulse 2s infinite}
@keyframes pulse{50%{opacity:.35}}
.eyebrow{font-size:.74rem;letter-spacing:.22em;text-transform:uppercase;color:var(--b);font-weight:600}
.hero h1{font-family:'Space Grotesk';font-weight:700;font-size:3.5rem;line-height:1.04;margin:.7rem 0 1rem;letter-spacing:-.035em;color:#fff}
.grad{background:linear-gradient(100deg,#a78bfa,#22d3ee 55%,#f472b6);-webkit-background-clip:text;background-clip:text;color:transparent;
background-size:200% auto;animation:shine 7s linear infinite}
@keyframes shine{to{background-position:200% center}}
.hero p{color:var(--mut);font-size:1.05rem;max-width:560px;line-height:1.65;margin:0}
.stats{display:flex;gap:.8rem;margin:1.7rem 0 2.2rem;flex-wrap:wrap}
.stat{flex:1;min-width:150px;padding:.9rem 1.1rem;border-radius:16px;background:var(--card);border:1px solid var(--line);backdrop-filter:blur(14px)}
.stat b{display:block;font-family:'Space Grotesk';font-size:1.5rem;color:#fff}
.stat span{font-size:.76rem;color:var(--mut)}
.lbl{font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:var(--mut);font-weight:600;margin:.4rem 0 .6rem}
.stButton>button,[data-testid^="stBaseButton"]{border-radius:99px!important;font-family:'Inter'!important;font-weight:500!important;transition:all .25s ease!important}
[data-testid="stBaseButton-secondary"]{background:var(--card)!important;border:1px solid var(--line)!important;color:var(--txt)!important;
padding:.25rem .5rem!important;font-size:.82rem!important;backdrop-filter:blur(10px)}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--a)!important;background:rgba(139,92,246,.16)!important;transform:translateY(-2px);box-shadow:0 8px 24px rgba(139,92,246,.25)}
[data-testid="stBaseButton-primary"]{background:linear-gradient(100deg,var(--a),#6366f1 45%,var(--b))!important;border:0!important;color:#fff!important;
font-weight:600!important;font-size:1rem!important;padding:.7rem 1rem!important;box-shadow:0 10px 40px rgba(99,102,241,.45)}
[data-testid="stBaseButton-primary"]:hover{transform:translateY(-2px);box-shadow:0 14px 50px rgba(34,211,238,.4)}
[data-baseweb="textarea"],[data-baseweb="base-input"]{background:transparent!important;border-radius:20px!important}
.stTextArea textarea{background:var(--card)!important;color:var(--txt)!important;border:1px solid var(--line)!important;border-radius:20px!important;
padding:1.1rem 1.2rem!important;font-size:1.05rem!important;line-height:1.6!important;backdrop-filter:blur(14px)}
.stTextArea textarea:focus{border-color:var(--a)!important;box-shadow:0 0 0 4px rgba(139,92,246,.18),0 0 40px rgba(139,92,246,.15)!important}
.stTextArea label{display:none}
.res{position:relative;margin:1.6rem 0 1rem;padding:1.8rem;border-radius:26px;overflow:hidden;background:var(--card);border:1px solid var(--line);
backdrop-filter:blur(20px);display:flex;align-items:center;gap:2rem;flex-wrap:wrap;animation:rise .6s ease both}
.res:before{content:"";position:absolute;inset:-1px;border-radius:26px;padding:1px;background:linear-gradient(135deg,rgba(139,92,246,.8),transparent 40%,rgba(34,211,238,.7));
-webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;pointer-events:none}
@keyframes rise{from{opacity:0;transform:translateY(18px)}}
.ring{--p:0;width:130px;height:130px;border-radius:50%;display:grid;place-items:center;flex:none;
background:conic-gradient(var(--b) calc(var(--p)*1%),rgba(255,255,255,.08) 0);box-shadow:0 0 50px rgba(34,211,238,.25)}
.ring div{width:106px;height:106px;border-radius:50%;background:#0c0c18;display:grid;place-items:center;text-align:center}
.ring b{font-family:'Space Grotesk';font-size:1.7rem;color:#fff;line-height:1}
.ring small{display:block;font-size:.62rem;color:var(--mut);letter-spacing:.14em;text-transform:uppercase;margin-top:.2rem}
.who .k{font-size:.72rem;letter-spacing:.18em;text-transform:uppercase;color:var(--mut)}
.who .n{font-family:'Space Grotesk';font-size:3rem;font-weight:700;color:#fff;line-height:1.1;letter-spacing:-.03em}
.who .nat{font-size:1.4rem;margin-top:.1rem;background:linear-gradient(100deg,#a78bfa,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent;font-family:'Noto Naskh Arabic','Inter',sans-serif}
.note{display:flex;gap:.7rem;padding:.85rem 1.1rem;border-radius:14px;font-size:.88rem;margin:.6rem 0;line-height:1.5;animation:rise .6s ease both}
.note.warn{background:rgba(251,146,60,.10);border:1px solid rgba(251,146,60,.35);color:#fdba74}
.note.info{background:rgba(34,211,238,.08);border:1px solid rgba(34,211,238,.3);color:#a5f3fc}
.dist{padding:1.4rem 1.5rem;border-radius:22px;background:var(--card);border:1px solid var(--line);backdrop-filter:blur(14px);margin-top:1rem}
.row{display:grid;grid-template-columns:130px 1fr 58px;align-items:center;gap:.9rem;padding:.38rem 0}
.row .nm{font-size:.92rem;color:var(--txt)} .row .nm em{font-style:normal;color:var(--mut);font-size:.76rem;margin-left:.35rem}
.track{height:9px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.fill{height:100%;border-radius:99px;background:rgba(139,92,246,.55);animation:grow 1s cubic-bezier(.2,.8,.2,1) both}
.row.top .fill{background:linear-gradient(90deg,var(--a),var(--b));box-shadow:0 0 16px rgba(34,211,238,.6)}
.row .pc{text-align:right;font-variant-numeric:tabular-nums;font-size:.85rem;color:var(--mut)} .row.top .pc{color:#fff;font-weight:600}
@keyframes grow{from{width:0}}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line)!important;border-radius:16px!important;margin-top:1rem}
.foot{margin-top:2.6rem;padding-top:1.2rem;border-top:1px solid var(--line);color:var(--mut);font-size:.78rem;line-height:1.7;text-align:center}
.foot code{background:var(--card);padding:.1rem .45rem;border-radius:6px;color:#c4b5fd}
@media(max-width:640px){.hero h1{font-size:2.4rem}.row{grid-template-columns:100px 1fr 50px}.who .n{font-size:2.2rem}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    "<div class='nav'><div class='logo'><i>✦</i>Linguist</div>"
    "<div class='live'><b></b>Model online</div></div>"
    "<div class='hero'><div class='eyebrow'>AI Language Intelligence</div>"
    "<h1>Know any language<br><span class='grad'>in an instant.</span></h1>"
    "<p>Paste a sentence and a multilingual transformer tells you which of ten languages it is written in, "
    "with calibrated confidence and a full probability breakdown.</p></div>"
    "<div class='stats'>"
    "<div class='stat'><b>10</b><span>languages supported</span></div>"
    "<div class='stat'><b>97.7%</b><span>accuracy on 8,000 test texts</span></div>"
    "<div class='stat'><b>278M</b><span>parameter XLM-RoBERTa</span></div></div>",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model from Hugging Face (first run only)...")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, low_cpu_mem_usage=True).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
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
    scores = probs @ G
    in_scope = float(scores.sum())
    scores = scores / max(in_scope, 1e-9)
    return scores, in_scope


if "text" not in st.session_state:
    st.session_state.text = ""

st.markdown("<div class='lbl'>Quick examples</div>", unsafe_allow_html=True)
cols = st.columns(5)
for i, (name, sample) in enumerate(EXAMPLES.items()):
    if cols[i % 5].button(name, use_container_width=True, key=f"ex_{name}"):
        st.session_state.text = sample

st.markdown("<div class='lbl' style='margin-top:1.2rem'>Your text</div>", unsafe_allow_html=True)
text = st.text_area("Enter text", key="text", height=150,
                    placeholder="Type or paste text in any of the 10 supported languages...",
                    label_visibility="collapsed")

if st.button("✦  Identify language", type="primary", use_container_width=True):
    if len(text.strip()) < 3:
        st.markdown("<div class='note warn'>⚠️ Please enter some text first.</div>", unsafe_allow_html=True)
    else:
        with st.spinner("Analysing..."):
            scores, in_scope = predict(text.strip())
        order = np.argsort(-scores)
        best = TARGET[order[0]]
        conf = float(scores[order[0]])

        st.markdown(
            f"<div class='res'><div class='ring' style='--p:{conf*100:.1f}'><div><span><b>{conf:.0%}</b>"
            f"<small>confidence</small></span></div></div>"
            f"<div class='who'><div class='k'>Detected language</div><div class='n'>{NAMES[best]}</div>"
            f"<div class='nat'>{NATIVE[best]}</div></div></div>",
            unsafe_allow_html=True,
        )

        if in_scope < 0.5:
            st.markdown("<div class='note warn'>⚠️ <span>The model thinks this text is probably in a language "
                        "outside these 10. The result above is only the closest match.</span></div>", unsafe_allow_html=True)
        elif len(text.strip()) < 15:
            st.markdown("<div class='note info'>ℹ️ <span>Very short text: results are less reliable (the model was "
                        "evaluated on full sentences/paragraphs).</span></div>", unsafe_allow_html=True)
        elif conf < 0.7:
            st.markdown("<div class='note info'>ℹ️ <span>Low confidence: the text may be mixed-language or very short."
                        "</span></div>", unsafe_allow_html=True)

        rows = "".join(
            f"<div class='row{' top' if r == 0 else ''}'><div class='nm'>{NAMES[TARGET[i]]}<em>{NATIVE[TARGET[i]] if TARGET[i] != 'en' else ''}</em></div>"
            f"<div class='track'><div class='fill' style='width:{max(scores[i]*100, 0.6):.1f}%;animation-delay:{r*70}ms'></div></div>"
            f"<div class='pc'>{scores[i]:.1%}</div></div>"
            for r, i in enumerate(order)
        )
        st.markdown(f"<div class='dist'><div class='lbl'>Probability breakdown</div>{rows}</div>", unsafe_allow_html=True)

        df = pd.DataFrame({"Language": [NAMES[TARGET[i]] for i in order],
                           "Probability": [float(scores[i]) for i in order]}).set_index("Language")
        with st.expander("Details"):
            st.dataframe(df.style.format("{:.2%}"), use_container_width=True)
            st.caption(f"Model: `{MODEL_ID}` (pre-trained, used as-is). Probabilities are renormalised over the 10 project languages.")

st.markdown(
    f"<div class='foot'>Powered by <code>{MODEL_ID}</code> · pre-trained, no fine-tuning<br>"
    "Evaluated on 8,000 WiLI-2018 paragraphs · romanised Urdu/Hindi and code-mixed text were not evaluated</div>",
    unsafe_allow_html=True,
)
