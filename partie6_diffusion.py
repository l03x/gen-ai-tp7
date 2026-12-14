"""Partie 6 – Modèles de diffusion : vérifier numériquement les équations du cours, puis générer avec Stable Diffusion."""
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ 1) Planning et forme fermée
T = 1000
betas = np.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alphas_bar = np.cumprod(alphas)
for t in (1, 100, 250, 500, 1000):
    ab = alphas_bar[t - 1]
    print(f"t={t:4d} | ᾱ={ab:.5f} | √ᾱ={np.sqrt(ab):.3f} | √(1-ᾱ)={np.sqrt(1 - ab):.3f} | SNR={ab / (1 - ab):.4f}")
t_snr1 = int(np.argmin(np.abs(alphas_bar / (1 - alphas_bar) - 1))) + 1
print("SNR = 1 atteint vers t =", t_snr1)

# Vérification : itérer t pas élémentaires == appliquer directement la forme fermée (en distribution)
rng = np.random.default_rng(0)
x0 = rng.normal(size=200_000)                         # « pixels » de variance 1
x = x0.copy()
for t in range(250):
    x = np.sqrt(alphas[t]) * x + np.sqrt(betas[t]) * rng.normal(size=x.shape)
x_direct = np.sqrt(alphas_bar[249]) * x0 + np.sqrt(1 - alphas_bar[249]) * rng.normal(size=x0.shape)
print(f"t=250 : var itérée = {x.var():.3f} | var directe = {x_direct.var():.3f} | "
      f"corr(x_t, x0) itérée = {np.corrcoef(x, x0)[0, 1]:.3f} vs √ᾱ = {np.sqrt(alphas_bar[249]):.3f}")


# ------------------------------------------------------------------ 2) Estimation de x0, guidage, slerp
def x0_chapeau(xt, eps_pred, t):
    # TODO : estimation de x0 à partir de x_t et du bruit prédit (formule du cours)
    ab = alphas_bar[t - 1]
    return (xt - np.sqrt(1 - ab) * eps_pred) / np.sqrt(ab)


def cfg(eps_sans, eps_avec, w):
    # TODO : classifier-free guidance
    return eps_sans + w * (eps_avec - eps_sans)


def slerp(z1, z2, lam):
    # TODO : interpolation sphérique (calculer d'abord l'angle omega entre z1 et z2)
    omega = np.arccos(np.clip(z1 @ z2 / (np.linalg.norm(z1) * np.linalg.norm(z2)), -1, 1))
    return (np.sin((1 - lam) * omega) * z1 + np.sin(lam * omega) * z2) / np.sin(omega)


print("x̂0 (t=250, x_t=0,90, ε=0,50) =", round(x0_chapeau(0.90, 0.50, 250), 3))
print("CFG ε(∅)=0,2, ε(y)=0,5 :", {w: round(cfg(0.2, 0.5, w), 2) for w in (0, 1, 7.5)})
z1, z2 = rng.normal(size=16384), rng.normal(size=16384)          # deux latents 64×64×4
print(f"‖z1‖ = {np.linalg.norm(z1):.1f} | ‖lerp(0,5)‖ = {np.linalg.norm(0.5 * (z1 + z2)):.1f} | "
      f"‖slerp(0,5)‖ = {np.linalg.norm(slerp(z1, z2, 0.5)):.1f}")

plt.figure(figsize=(7, 3.5))
plt.plot(np.sqrt(alphas_bar), label="√ᾱ_t (signal)"); plt.plot(np.sqrt(1 - alphas_bar), label="√(1−ᾱ_t) (bruit)")
plt.axvline(t_snr1, ls="--", c="k", label=f"SNR = 1 (t ≈ {t_snr1})"); plt.legend(); plt.xlabel("t")
plt.tight_layout(); plt.savefig("planning_diffusion.png", dpi=120)

# ------------------------------------------------------------------ 3) Génération avec Stable Diffusion (optionnel)
# pip install diffusers accelerate   — téléchargement ~2,5 Go au premier lancement
GENERER = False
if GENERER:
    import torch
    from diffusers import AutoPipelineForText2Image
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo").to(device)
    prompt = "a camel in the Moroccan desert at sunset, watercolor"
    for steps in (1, 4):
        for seed in (0, 1):
            g = torch.Generator(device="cpu").manual_seed(seed)
            img = pipe(prompt, num_inference_steps=steps, guidance_scale=0.0, generator=g).images[0]
            img.save(f"chameau_steps{steps}_seed{seed}.png")
    print("Images enregistrées.")
