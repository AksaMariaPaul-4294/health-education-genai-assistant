# Hand-written working — VAE reparameterisation step (copy onto paper, sign, scan, attach to report)
Own numbers: μ₁ = 0.84, μ₂ = 0.02, β = 2.0 (my personal β).

**Given:** μ = (0.84, 0.02), log σ² = (−0.40, 0.20), ε = (0.50, −1.20) drawn from N(0, I)

**Step 1 — standard deviation:** σ = exp(½ · log σ²)
- σ₁ = e^(−0.20) = 0.8187
- σ₂ = e^(0.10) = 1.1052

**Step 2 — reparameterisation:** z = μ + σ ⊙ ε
- z₁ = 0.84 + 0.8187 × 0.50 = 0.84 + 0.4094 = **1.2494**
- z₂ = 0.02 + 1.1052 × (−1.20) = 0.02 − 1.3262 = **−1.3062**

**Step 3 — KL term:** KL = Σ −½ (1 + log σ² − μ² − σ²)
- dim 1: −½ (1 − 0.40 − 0.7056 − 0.6703) = −½ (−0.7759) = **0.3880**
- dim 2: −½ (1 + 0.20 − 0.0004 − 1.2214) = −½ (−0.0218) = **0.0109**
- KL = 0.3989 → **β · KL = 2.0 × 0.3989 = 0.7977** (added to the reconstruction loss)

**Why:** sampling z directly is not differentiable; writing z = μ + σ·ε moves the randomness into ε, so gradients flow through μ and σ to the encoder.
