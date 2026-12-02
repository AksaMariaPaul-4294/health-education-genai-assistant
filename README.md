# Health Education Text and Image Generation Assistant
Domain: Healthcare · Text: MedlinePlus (NLM, public domain) · Images: MedMNIST v2 PneumoniaMNIST 64×64 (CC BY 4.0)

> ⚠️ **Educational illustration only.** No output of this project is a diagnosis, treatment or prescription. All X-ray images produced by the models are synthetic.

**Personal parameters:** R = 8402 · seed 8402 · top-k 40 · fine-tune lr 5e-5 · 64 px · GAN latent 64 · β = 2.0 · T = 500 (cosine) · N = 1000 · Twist 2 (VAE latent-walk GIF)

## Project structure
```
health_education_genai_assistant.ipynb   main notebook (fully executed on Colab T4, all outputs kept)
run_app_colab.ipynb                     one-click launcher for the Gradio integration app
app/
  app.py                                Gradio app: GPT-2 refine -> Stable Diffusion -> CNN class + BERT similarity
  image_prompts.json                    the 5 prompts written by the fine-tuned GPT-2 in 1(c)
  requirements.txt
data/my_sentences.txt                   my 55 own sentences (kept separate, as required)
report/                                  final report PDF (submitted separately to the course)
figures/                                every figure from the run
outputs/twist2_vae_latent_walk.gif      Personal Twist 2 (48 frames)
outputs/image_prompts.json
MODEL_CARD.md   AI_USE.md   HAND_WORKING.md   requirements.txt
```
Trained weights are **not** in the zip (GPT-2 alone is ~500 MB). They are saved by the notebook in Google Drive at `MyDrive/GenAI_ESE_Project/models/`:
`gpt2_finetuned/`, `dcgan_generator.keras`, `vae_encoder.keras`, `vae_decoder.keras`, `cnn_classifier.keras`, `cnn_threshold.txt`.

## How to run
### Main notebook (Colab, T4 GPU)
1. *Runtime → Change runtime type → T4 GPU*; 🔑 Secrets → `HF_TOKEN` (Notebook access on).
2. Upload `data/my_sentences.txt` to `/content` (or `MyDrive/GenAI_ESE_Project/data/`).
3. *Runtime → Run all* (≈ 25 min). First full run: `RETRAIN = True`. **Viva:** set `RETRAIN = False` in cell 1; the saved weights are reloaded from Drive and everything regenerates in a few minutes.

### Gradio integration app
1. Upload the `app/` folder to `MyDrive/GenAI_ESE_Project/app/`.
2. Open `run_app_colab.ipynb` in Colab (T4 GPU, `HF_TOKEN` secret) → *Run all*.
3. Open the `https://….gradio.live` link printed in the last cell. Type a prompt, or click one of the five 1(c) prompts, then click **Generate**.

The app shows the refined prompt, the Stable Diffusion image (seed 8402), the CNN's predicted class and the BERT similarity between your prompt and the refined prompt, plus the educational-only disclaimer. The app also runs inside the main notebook (last cells).
*Hugging Face Space alternative:* create a GPU Space (Gradio SDK), upload `app/` and the `models/` folder, and add `HF_TOKEN` and `MODEL_DIR=models` as Space secrets/variables.

## Key results (seed 8402)
| Part | Result |
|---|---|
| 1(a) Corpus | 1,011 MedlinePlus topics → 3,000 sentences + 55 own = 3,055; split 2,444 / 305 / 306 |
| 1(a) Tokenisation | 1.23 (GPT-2) vs 1.26 (BERT) tokens per word; domain terms 1.78 vs 2.33 pieces |
| 1(b) Decoding (distinct-2 / repetition) | greedy 0.551/0.481 · T0.5 0.739/0.257 · T1.0 0.917/0.035 · T1.5 0.980/0.000 · top-p 0.993/0.000 |
| 1(c) Fine-tuning | validation perplexity 44.77 → 17.90 (test 45.36 → 17.53) |
| 1(d) BERT | fine-tuned–real cosine 0.667 vs base–real 0.656; no copies (max 0.92); on-domain classifier **0.981** |
| 2(b) GAN | diversity: real 12.06, FC GAN 2.52 (mode collapse), DCGAN 11.63 |
| 2(c) VAE | sharpness 0.0004 vs real 0.0055 (blurry); smooth latent space |
| Twist 2 | 48-frame latent-walk GIF; CNN p(pneumonia) 0.98–1.00 along the whole walk |
| 2(d) Diffusion | ᾱ at t = 50/125/250/375/500: 0.972/0.847/0.494/0.144/0.000; SD 4.4 s (25 steps) vs 8.2 s (50 steps) |
| 2(e) CNN | **0.875** test accuracy; DCGAN 70 % pneumonia-like (data 72 %); VAE 95.5 %; SD 0 % |
| Copying check | 0 DCGAN, 0 SD flagged; 6 VAE flagged but visually distinct (blur artefact) |
| App test | "x-ray of lungs with pneumonia" → BERT similarity 0.80, CNN: normal-like |

## Licences
MedlinePlus health-topic text: public domain (NLM). MedMNIST v2 / PneumoniaMNIST: CC BY 4.0. WikiText-2: CC BY-SA 3.0. GPT-2: MIT. BERT: Apache-2.0. Stable Diffusion v1.5: CreativeML OpenRAIL-M. My own code and sentences: author's work.
