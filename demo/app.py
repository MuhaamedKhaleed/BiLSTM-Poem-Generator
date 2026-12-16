import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "muhamedkhaleed/poem-distilgpt2-sonnet"
BASE = "distilbert/distilgpt2"

st.set_page_config(page_title="Sonnet generator demo", page_icon="📜")
st.title("Sonnet generator (DistilGPT2 fine-tune)")
st.caption(
    "Research demo. distilgpt2 fine-tuned on 120 Shakespeare sonnets (top two blocks only). "
    "Expect old-English style with weak meaning and some repetition. Runs on a free CPU, so each poem takes a few seconds."
)

@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.eval()
    return tok, model

tok, model = load()
prompt = st.text_area("Start of the poem", "Shall I compare thee to a summer's day?", height=80)
c1, c2, c3 = st.columns(3)
length = c1.slider("New tokens", 30, 160, 90)
temp = c2.slider("Temperature", 0.5, 1.3, 0.8)
seed = c3.number_input("Seed", 0, 9999, 42)

if st.button("Generate"):
    torch.manual_seed(int(seed))
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=length, do_sample=True, temperature=temp,
                             top_k=50, top_p=0.95, repetition_penalty=1.2,
                             pad_token_id=tok.eos_token_id)
    st.text(tok.decode(out[0], skip_special_tokens=True))
