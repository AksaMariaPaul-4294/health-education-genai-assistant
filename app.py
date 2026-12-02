"""
Health Education Text & Image Generation Assistant — Integration app (Gradio)
MDS510A-5 Applied Generative AI · ESE Assessment A

Pipeline:  user prompt
           -> fine-tuned GPT-2 refines it (my own temperature + top-k sampler, k = 40)
           -> Stable Diffusion v1.5 generates the image (seed 8402)
           -> my CNN (trained from scratch on PneumoniaMNIST) predicts the class
           -> BERT (attention-mask mean pooling) = cosine similarity(user prompt, refined prompt)

Run it with run_app_colab.ipynb (recommended, needs a GPU), or:
    MODEL_DIR=/path/to/models python app.py
MODEL_DIR must contain the files saved by the main notebook:
    gpt2_finetuned/   cnn_classifier.keras   cnn_threshold.txt
Tokens: HF_TOKEN is read from the environment (Colab Secrets / Space Secrets). Never written in code.
"""
import os, re, json
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image

import tensorflow as tf
for _g in tf.config.list_physical_devices("GPU"):          # let TF and PyTorch share the GPU
    try:
        tf.config.experimental.set_memory_growth(_g, True)
    except Exception:
        pass
from tensorflow import keras
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, BertModel, BertTokenizerFast
from diffusers import StableDiffusionPipeline

# ---------------- personal parameters ----------------
SEED, TOP_K, IMG_RES = 8402, 40, 64
CLASS_NAMES = {0: "normal", 1: "pneumonia"}
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(HERE, "models"))
HF_TOKEN = os.environ.get("HF_TOKEN")                       # from secrets only
device = "cuda" if torch.cuda.is_available() else "cpu"
DISCLAIMER = "⚠️ Educational illustration only — not a diagnosis, treatment or prescription. Images are synthetic."

# ---------------- load models ----------------
print("Loading models from", MODEL_DIR, "| device:", device)
gpt2_tok = GPT2TokenizerFast.from_pretrained(os.path.join(MODEL_DIR, "gpt2_finetuned"))
ft_model = GPT2LMHeadModel.from_pretrained(os.path.join(MODEL_DIR, "gpt2_finetuned")).to(device).eval()
bert_tok = BertTokenizerFast.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
cnn = keras.models.load_model(os.path.join(MODEL_DIR, "cnn_classifier.keras"))
thr_file = os.path.join(MODEL_DIR, "cnn_threshold.txt")
CNN_THR = float(open(thr_file).read().strip()) if os.path.exists(thr_file) else 0.23   # 0.23 = value chosen on validation
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", token=HF_TOKEN,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
pipe.set_progress_bar_config(disable=True)

# The 5 prompts written by the fine-tuned GPT-2 in 1(c) (reused here, as required)
with open(os.path.join(HERE, "image_prompts.json"), encoding="utf-8") as f:
    IMAGE_PROMPTS = json.load(f)


# ---------------- same functions as in the notebook ----------------
@torch.no_grad()
def my_sample(model, tok, prompt, max_new_tokens=30, temperature=0.8, top_k=TOP_K, seed=SEED):
    """Own decoder over GPT-2 logits: temperature scaling + top-k filtering + multinomial sampling."""
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out, past = ids, None
    for _ in range(max_new_tokens):
        o = model(input_ids=out if past is None else out[:, -1:], past_key_values=past, use_cache=True)
        past = o.past_key_values
        logits = o.logits[:, -1, :].float() / max(temperature, 1e-6)
        vals, idx = torch.topk(logits, top_k)
        nxt = idx.gather(-1, torch.multinomial(F.softmax(vals, dim=-1), 1, generator=gen))
        out = torch.cat([out, nxt], dim=1)
        if nxt.item() == tok.eos_token_id:
            break
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def first_sentence(t):
    t = re.sub(r"\s+", " ", t).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    return (m.group(1) if m else t).strip()


def to_sd_prompt(description):
    return (f"frontal chest X-ray radiograph, {description}, grayscale, high detail, "
            f"medical imaging, educational illustration")


@torch.no_grad()
def bert_embed(texts):
    enc = bert_tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    h = bert(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    return ((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy()


def refine_prompt(user_prompt, temperature=0.8):
    base = user_prompt.strip().rstrip(".")
    cont = first_sentence(my_sample(ft_model, gpt2_tok, base + ",", temperature=temperature))
    cont = " ".join(cont.split()[:25]).rstrip(".")
    return to_sd_prompt(f"{base}, {cont}")


def pil_to_cnn(img):
    return (np.asarray(img.convert("L").resize((IMG_RES, IMG_RES), Image.BICUBIC), dtype="float32") / 255.0)[..., None]


def run_app(user_prompt, guidance, steps):
    if not user_prompt or not user_prompt.strip():
        return "", None, "Please type a prompt.", 0.0, DISCLAIMER
    refined = refine_prompt(user_prompt)
    g = torch.Generator(device=device).manual_seed(SEED)
    out = pipe(refined, guidance_scale=float(guidance), num_inference_steps=int(steps), generator=g)
    img = out.images[0]
    flagged = bool(out.nsfw_content_detected[0]) if out.nsfw_content_detected is not None else False
    p = float(cnn.predict(pil_to_cnn(img)[None], verbose=0).ravel()[0])
    label = f"CNN (trained on PneumoniaMNIST): resembles '{CLASS_NAMES[int(p > CNN_THR)]}'  (p(pneumonia) = {p:.2f})"
    if flagged:
        label += "  — image blocked by the Stable Diffusion safety checker"
    a, b = bert_embed([user_prompt, refined])
    sim = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return refined, img, label, round(sim, 4), DISCLAIMER


# ---------------- UI ----------------
with gr.Blocks(title="Health Education Text & Image Assistant") as demo:
    gr.Markdown("## 🫁 Health Education Text & Image Generation Assistant\n"
                "MDS510A-5 Applied Generative AI\n\n" + DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Your prompt", value=IMAGE_PROMPTS[2]["seed_text"])
            gs_ = gr.Slider(1, 12, value=7.5, step=0.5, label="Guidance scale")
            st_ = gr.Slider(10, 50, value=25, step=5, label="Diffusion steps")
            btn = gr.Button("Generate", variant="primary")
            gr.Markdown("**The 5 prompts from 1(c)** (click one to use it):")
            gr.Examples([[P["seed_text"]] for P in IMAGE_PROMPTS], inputs=inp)
        with gr.Column():
            o_ref = gr.Textbox(label="Refined prompt (fine-tuned GPT-2)")
            o_img = gr.Image(label="Stable Diffusion image (seed 8402)")
            o_cls = gr.Textbox(label="CNN predicted class")
            o_sim = gr.Number(label="BERT similarity: user prompt vs refined prompt")
            o_dis = gr.Markdown()
    btn.click(run_app, [inp, gs_, st_], [o_ref, o_img, o_cls, o_sim, o_dis])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE", "1") == "1")
