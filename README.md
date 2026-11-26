# Modelos Generativos en Deep Learning: DCGAN y Stable Diffusion con LoRA

Actividad **"Generacion"** - Especializacion en Inteligencia Artificial, Universidad de Cundinamarca.  
**Autor:** Jerson Baquero Chaves - Noviembre de 2026

Implementacion, entrenamiento y analisis de dos paradigmas generativos profundos:

1. Una **DCGAN** entrenada desde cero sobre MNIST, para estudiar el entrenamiento adversarial entre Generador y Discriminador.
2. Un **modelo de difusion latente** (Stable Diffusion 1.5) utilizado con la libreria `diffusers`, incluyendo un **fine tuning con LoRA** para ensenarle un concepto visual nuevo.

---

## Contenido del repositorio

| Archivo | Descripcion |
|---|---|
| `Actividad_Modelos_Generativos_DCGAN_StableDiffusion.ipynb` | Notebook completo con el codigo, las salidas y el analisis |

**Notebook en Google Colab:** https://colab.research.google.com/drive/1At98XVGYD4DMO0RZaFxE9hMa7NyNE3O0

---

## Entorno de ejecucion

| Elemento | Valor |
|---|---|
| Acelerador | GPU NVIDIA Tesla T4 (15.64 GB) |
| PyTorch | 2.14.1 + cu130 |
| diffusers | 0.43.1 |
| Librerias | `transformers`, `accelerate`, `peft`, `safetensors` |
| Semilla global | 42 |

---

## Parte 1 - DCGAN

Generador y Discriminador convolucionales entrenados sobre MNIST reescalado a 32x32, con el esquema minimax y el *non-saturating loss*.

| Parametro | Valor |
|---|---|
| Parametros del Generador | 1.066.880 |
| Parametros del Discriminador | 661.248 |
| Epocas / lote | 10 / 128 |
| Optimizador | Adam (lr = 2e-4, beta1 = 0.5) |
| Tiempo de entrenamiento | 228.2 s |

**Resultados principales**

- El punto de mayor equilibrio del juego se alcanza en la **epoca 3** (D(x) = 0.798, D(G(z)) = 0.202, Loss_G minima de 2.2359); a partir de ahi el discriminador gana terreno progresivamente.
- Las muestras finales son digitos reconocibles y variados: **no se observa colapso de modo**.
- La interpolacion lineal en el espacio latente produce transiciones suaves, lo que evidencia que el generador aprendio una variedad continua y no una memorizacion del conjunto.

---

## Parte 2 - Stable Diffusion y fine tuning con LoRA

Pipeline `stable-diffusion-v1-5` en fp16 (1.066.235.107 parametros en total: U-Net, VAE y codificador CLIP).

- Generacion texto a imagen: 3 imagenes de 512x512 con 30 pasos en **19.4 s**.
- Visualizacion del **proceso inverso de difusion** paso a paso y de los 4 canales del tensor latente (compresion **48x** respecto a la imagen).

### Fine tuning con LoRA

Adaptadores de rango `r = 8` inyectados en las proyecciones de atencion de la U-Net, entrenados sobre un micro-conjunto sintetico de 12 imagenes de un emblema propio asociado al token `sks emblem`.

| Parametro | Valor |
|---|---|
| Parametros entrenables | 1.594.368 (**0.185 %** de la U-Net) |
| Pasos / optimizador | 400 / AdamW (lr = 1e-4) |
| Resolucion | 512 x 512 |
| Tiempo de entrenamiento | 155.9 s |
| MSE medio (inicio -> fin) | 0.0165 -> 0.0079 |

Con la misma semilla, el modelo base produce emblemas genericos con tipografia ininteligible, mientras que el modelo ajustado genera el concepto aprendido y lo **recontextualiza** segun el resto de la indicacion (sobre una mesa de madera, como adhesivo en un portatil). La comparacion completa esta en la seccion 2.8 del notebook.

---

## Notas de implementacion

- La version de `torchao` preinstalada en Colab es anterior a la que valida `peft`, por lo que se desactiva esa comprobacion antes de inyectar los adaptadores. No afecta a los resultados: no se emplea cuantizacion.
- El VAE se utiliza en `float32` para codificar las imagenes de entrenamiento y evitar inestabilidades numericas en fp16; el resto del pipeline trabaja en precision mixta con `GradScaler`.

---

## Referencias

- Goodfellow, I., et al. (2014). *Generative adversarial nets*. NeurIPS 27.
- Radford, A., Metz, L., & Chintala, S. (2016). *Unsupervised representation learning with DCGANs*. ICLR.
- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising diffusion probabilistic models*. NeurIPS 33.
- Rombach, R., et al. (2022). *High-resolution image synthesis with latent diffusion models*. CVPR.
- Hu, E. J., et al. (2022). *LoRA: Low-rank adaptation of large language models*. ICLR.
- Bouchard, L. (2023). *Latent diffusion models: The architecture behind Stable Diffusion*. Towards AI.
