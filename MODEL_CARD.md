# Model Card — Health Education Text and Image Generation Assistant
**Owner:** M.Sc. Data Science student project · **Date:** 30 November 2026 · **Seed:** 8402

## Intended use
Educational illustrations and plain-language health-education text for students and health educators, e.g. to show what a chest X-ray looks like or how pneumonia is described.
**Not for diagnosis, treatment or prescription. Not a medical device.**
**Out of scope:** clinical decision support, patient triage, producing "evidence" X-rays, any claim that a generated image shows a real person's condition.

## Components
| Component | Details |
|---|---|
| Text generator | GPT-2 small (124 M, MIT) fine-tuned 2 epochs, lr 5e-5, on 2,444 MedlinePlus + own sentences |
| Sampler | Own temperature + top-k sampler (k = 40) |
| Prompt-faithfulness scorer | BERT-base-uncased (Apache-2.0), attention-mask mean pooling, cosine similarity |
| Image generators | DCGAN (latent 64) and convolutional β-VAE (β = 2.0), trained from scratch on 1,000 PneumoniaMNIST images; Stable Diffusion v1.5 (CreativeML OpenRAIL-M) |
| Image classifier | Small CNN trained from scratch on 64×64 PneumoniaMNIST; threshold 0.23 chosen on validation |

## Data
MedlinePlus health topics (NLM, public domain) · 55 own sentences · WikiText-2 (CC BY-SA 3.0, off-domain negatives only) · MedMNIST v2 PneumoniaMNIST (CC BY 4.0; paediatric chest X-rays from Kermany et al. 2018).

## Metrics (this run)
| Metric | Value |
|---|---|
| GPT-2 validation perplexity | 44.8 (base) → 17.9 (fine-tuned); test 45.4 → 17.5 |
| On-domain classifier (BERT + logistic regression) | 0.981 test accuracy |
| CNN test accuracy | 0.875 (normal recall 0.76, pneumonia recall 0.94) |
| DCGAN diversity vs real | 11.63 vs 12.06 (FC GAN 2.52 → mode collapse) |
| DCGAN share judged pneumonia-like | 0.70 (training data 0.72) |
| VAE prior share judged pneumonia-like | 0.955 (blur read as opacity) |
| Stable Diffusion intended-class accuracy | 0.40 / 0.40 / 0.40 / 0.60 (g3·25, g3·50, g7.5·25, g7.5·50) |
| Copying check (50 images) | 0 DCGAN, 0 SD, 6 VAE below the real-data 5th-percentile L2; all VAE cases visually distinct (blur artefact) |

## Bias and limitations
- PneumoniaMNIST comes from **paediatric patients at one hospital** at 64×64 resolution; the models do not represent adults, other scanners or populations. The 72/28 class imbalance pushes outputs towards "pneumonia".
- The CNN is a proxy judge, not medically validated, and is over-confident (0.95–0.998) on out-of-distribution Stable Diffusion images.
- Stable Diffusion was not trained on radiology; its "X-rays" are stylised and anatomically unreliable and do not show pathology.
- GPT-2 writes fluent but **factually wrong** health statements; some image prompts were inaccurate and their errors appeared in the images.

## Misuse risks and mitigations
Risks: fake medical evidence, misinformation, outputs mistaken for diagnosis.
Mitigations: an "educational only" disclaimer on every app output; "educational illustration" in every image prompt; the CNN output is worded as "resembles", never "diagnosis"; the SD safety checker is left on; no user images are stored; tokens are kept only in Colab / Space secrets.
