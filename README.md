# GAN Training Stability on QuickDraw Doodles

Course project for **Deep Learning in Python (UGP)** at PJATK – *Project 5: Generative adversarial networks, training stability*.

The goal was to train a small GAN, monitor the generator and the discriminator during training, compare configurations that differ in one factor (the **learning-rate balance** between G and D), and analyse quality, diversity and **mode collapse**.

**Stack:** TensorFlow / Keras, NumPy, SciPy, Matplotlib · trained on Google Colab (T4 GPU)

---

## Dataset

[Google QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset): 28×28 grayscale doodles from the *Quick, Draw!* game.
10 categories × 6,000 images = 60,000 images: airplane, church, bicycle, cat, frog, snowflake, house, star, dragon, umbrella.

![Real samples](images/real_samples.png)

The GAN is **unconditional**: it never sees the labels. The labels are used only to train a separate evaluation classifier.

---

## Method

**Two architectures**
- **Dense GAN:** fully connected generator and discriminator (the lecture's baseline).
- **DCGAN:** the generator upsamples 7×7 → 14×14 → 28×28 with transposed convolutions and BatchNorm; the discriminator uses strided convolutions, LeakyReLU and Dropout.

**Experiment:** one factor, the learning rates (Adam, β₁ = 0.5, 30 epochs, batch size 128, same seed for every run)

| Configuration | Generator LR | Discriminator LR |
|---|---|---|
| balanced | 2e-4 | 2e-4 |
| fast_disc | 2e-4 | 1e-3 |

**Monitoring:** G and D losses, D(real) and D(fake) per epoch, plus an 8×8 image grid from fixed latent vectors after every epoch.

**Measures:** a separate CNN classifier trained on the real doodles ([X]% test accuracy) evaluates 5,000 samples per generator, generated from fresh latent vectors:
- **confidence:** the classifier's mean top probability (quality)
- **classifier score:** an Inception-Score-style value, 1–10 (quality and diversity together)
- **classes covered** (≥ 2% of samples), **max class share** and **KL from uniform** (mode collapse)
- **pixel diversity:** the mean pairwise L2 distance between samples

---

## Results

### Generated samples during training
![Evolution of generated samples](images/evolution_comparison_all.png)

### Training curves (DCGAN)
![Training curves](images/training_curves.png)

### Measures

| Model | Confidence | Classifier score | Classes covered | Max class share | KL from uniform | Pixel diversity |
|---|---|---|---|---|---|---|
| REAL data | 0.860 | 6.54 | 10 | 0.107 | 0.001 | 11.86 |
| Dense – balanced | 0.485 | 1.01 | 1 | 1.000 | 2.303 | 1.96 |
| Dense – fast_disc | 0.595 | 1.73 | 6 | 0.609 | 1.022 | 10.25 |
| **DCGAN – balanced** | **0.594** | **2.84** | **10** | **0.226** | **0.158** | **11.43** |
| DCGAN – fast_disc | 0.573 | 2.48 | 9 | 0.245 | 0.283 | 10.93 |

### Class distribution of generated samples
![Class distribution](images/class_distribution.png)

---

## Key findings

- **Dense GAN, balanced:** complete **mode collapse**. All inputs produce the same blob, and the blob changes between epochs (mode hopping). The discriminator dominated (D(fake) ≈ 0, G loss ≈ 10), so the generator received vanishing gradients.
- **DCGAN, balanced:** stable training (both losses ≈ 1.0–1.2, D(real) ≈ 0.6, D(fake) ≈ 0.4), all 10 classes covered, and diversity close to real data.
- **DCGAN, faster discriminator:** similar until epoch 12, then the discriminator gradually took over (G loss 1.8 → 3.0, D(fake) → 0.15). Quality and class coverage were slightly lower.
- **Partial mode collapse:** both DCGANs over-produce messy classes (frog, dragon) and under-produce precise, geometric ones (house, snowflake, umbrella). The generator favours whatever is easiest to fake.
- **The effect of the learning rate depended on the architecture.** Losses alone were not enough to judge the results; the image grids and the classifier-based measures were needed to detect collapse.

**Limitations:** single seed per configuration; the classifier must assign every image to some class (unclear scribbles tend to land in "dragon"); the Dense → DCGAN switch changed several things at once, so it is an observation, not a controlled comparison.

---

## How to run

Open `UGP_PRO5_GAN_QuickDraw.ipynb` in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and run the cells in order. The dataset is downloaded automatically, and results are saved to Google Drive.
