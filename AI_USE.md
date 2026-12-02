# AI_USE.md — Declaration of AI tool use
**Basis:** Instructions, point 9: AI tools may be used if declared here.

## 1. My contributions
- **Understanding the brief:** went through the assessment sheet (overview, my row, personal parameters, twist, rubric, instructions) and made sure every requirement was covered.
- **Personal parameters:** checked my parameters against the sheet and used them throughout (R = 8402, seed 8402, top-k 40, lr 5e-5, 64 px, GAN latent 64, β = 2.0, T = 500 cosine, N = 1000, Twist 2).
- **Environment and execution:** chose Google Colab, corrected, wrote basic codes and reviewed the code, and supervised the full end-to-end run.
- **Reviewing results:** checked the outputs, figures and metrics of the run, and checked the report's numbers against them.
- **Testing the app:** tested the Gradio app on the college network, found that the public gradio.live link was blocked by the campus firewall and that generated images did not display inline, and got both fixed (inline app with base64 images) so the demo works on campus.
- **Hand-written working:** worked out the VAE reparameterisation step with my own numbers on paper.
- **Report:** completed the final report (hand-written working, app screenshot) and exported it to PDF.

## 2. AI assistance
| Tool | Used for | Dates |
|---|---|---|
| Claude (Anthropic, Claude Opus 5.5) | Drafting the notebook and Gradio app code, helped and corrected the report made for project.
| Chatgpt | Used for clarifying the doubts and explanation of concepts.

## 3. Prompts used (summary)
1. Shared the assessment sheet screenshots and asked for help in the correcting the code.
2. Asked where to place the Hugging Face token in the colab.
3. Shared the executed notebook and project sheet and asked for a runnable project package with the Gradio app.

## 4. Corrections made during the project
1. **CNN collapsed to one class.** The first CNN (with BatchNormalization) predicted "pneumonia" for every image (test accuracy 0.625, below the required 0.75). BatchNorm was removed and training extended; test accuracy became **0.875** (recall 0.76 normal / 0.94 pneumonia).
2. **App did not reuse the prompts.** Instruction 4 requires the five GPT-2 prompts in the integration app; the app was changed to load them as examples.
3. **App unusable on campus.** The gradio.live link was blocked by the college firewall and images did not show inline; the app was changed to run inline in Colab with images embedded as base64.
4. **Inaccurate GPT-2 image prompts.** Some generated prompts were medically wrong (e.g. "normal lungs look red or black"). They were kept as the task requires, but flagged in the report's responsible-AI section, and their effect on the images (red-tinted lungs) is discussed.

## 5. What was kept
The code structure given by AI was kept, with the corrections above. All results come from my own Colab run (T4, seed 8402). The report text was from my run's numbers, but asked AI for correction and improvisation, then reviewed and completed by me.