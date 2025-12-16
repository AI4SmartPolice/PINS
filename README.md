# PINS: Physics-Informed NMR Structure Elucidation Model
**PINS** (**P**hysics-**I**nformed **N**MR **S**tructure elucidation) is the first generative framework that enforces multi-physical priors to maximize molecular validity and resolve isomeric ambiguity. By integrating stoichiometric constraints as hard physical priors with a dual-channel spectral encoder, PINS bridges the gap between data-driven deep learning and fundamental physical laws. The model achieves a Top-1 identification accuracy of **53.0%** on large-scale benchmarks (a 68.8% relative improvement over SOTA) and demonstrates exceptional reliability (**89.7%**) in forensic scenarios for New Psychoactive Substances (NPS).

---

##📂 Repository Structure
The project directory is organized as follows:

```
.
├── model/                  # Core model architecture definitions
│   ├── model.py            # Main PINS framework assembly
│   └── train.py            # Main training loop
└── requirements.txt        # Python dependencies

```
