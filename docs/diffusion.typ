#set page(margin: 2cm)
#set text(lang: "fr", size: 11pt)
#set heading(numbering: "1.")

#align(center, text(16pt, weight: "bold")[Modèles de diffusion : vérification numérique des équations])

= Planning de bruit
Planning linéaire $beta_t in [10^(-4), 0.02]$, $T = 1000$, $alpha_t = 1 - beta_t$,
$macron(alpha)_t = product_(s=1)^t alpha_s$ et $"SNR"(t) = macron(alpha)_t / (1 - macron(alpha)_t)$.

#align(center, table(columns: 5, align: center,
  [$t$], [$macron(alpha)_t$], [$sqrt(macron(alpha)_t)$], [$sqrt(1 - macron(alpha)_t)$], [SNR],
  [1], [0.99990], [1.000], [0.010], [9999.0000],
  [100], [0.89702], [0.947], [0.321], [8.7104],
  [250], [0.52409], [0.724], [0.690], [1.1012],
  [500], [0.07859], [0.280], [0.960], [0.0853],
  [1000], [0.00004], [0.006], [1.000], [0.0000],
))

Le SNR vaut 1 vers $t approx 259$.

#figure(image("../captures/planning_diffusion.png", width: 70%), caption: [Signal et bruit en fonction de $t$])

= Forme fermée
$ x_t = sqrt(macron(alpha)_t) x_0 + sqrt(1 - macron(alpha)_t) epsilon, quad epsilon ~ cal(N)(0, I) $

À $t = 250$ : variance itérée (250 pas) $= 1.004$, variance directe (forme fermée) $= 1.002$,
$"corr"(x_t, x_0) = 0.723$ contre $sqrt(macron(alpha)_t) = 0.724$.

= Estimation de $x_0$
$ hat(x)_0 = (x_t - sqrt(1 - macron(alpha)_t) thin hat(epsilon)) / sqrt(macron(alpha)_t) $

Pour $t = 250$, $x_t = 0.90$ et $hat(epsilon) = 0.50$ : $hat(x)_0 = 0.767$.

= Classifier-free guidance
$ hat(epsilon) = epsilon(emptyset) + w (epsilon(y) - epsilon(emptyset)) $

Avec $epsilon(emptyset) = 0.2$ et $epsilon(y) = 0.5$ :
#align(center, table(columns: 2, align: center, [$w$], [$hat(epsilon)$], [0], [0.20], [1], [0.50], [7.5], [2.45],))

= Interpolation slerp
$ Omega = arccos (z_1 dot z_2) / (norm(z_1) norm(z_2)), quad
  "slerp"(z_1, z_2, lambda) = sin((1 - lambda) Omega) / sin(Omega) z_1 + sin(lambda Omega) / sin(Omega) z_2 $

Latents $64 times 64 times 4$ ($d = 16384$, $sqrt(d) = 128$), $lambda = 0.5$ :
$norm(z_1) = 127.7$, $norm("lerp") = 90.2$,
$norm("slerp") = 127.4$.
