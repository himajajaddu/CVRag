# Check Fraud Detector — CV RAG Pipeline

A computer-vision Retrieval-Augmented Generation (CV RAG) system for detecting fraudulent bank checks. It compares a suspect check against a known-legitimate reference using image patch embeddings and cosine similarity search, then optionally passes retrieved anomaly context to GPT-4o for a final forensic verdict.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CHECK FRAUD DETECTOR — CV RAG                        │
└─────────────────────────────────────────────────────────────────────────────┘

  STEP 0 · PREPROCESSING
  ─────────────────────────────────────────────────────────────────────────────
  Raw Image
      │
      ├─► 1. Resize          → standard canvas (1200 × 600 px)
      ├─► 2. Deskew          → Hough-line rotation correction
      ├─► 3. Denoise         → Gaussian / Median / Bilateral / Total-Variation
      ├─► 4. CLAHE           → per-channel adaptive contrast enhancement
      ├─► 5. Sharpen         → unsharp mask (enhances MICR, signatures, text)
      └─► 6. Normalise       → rescale intensity to [0, 1]
              │
              ▼
       Preprocessed Image


  STEP 1 · CHUNK (Grid Decomposition)
  ─────────────────────────────────────────────────────────────────────────────
  Preprocessed Image
      │
      └─► Divide into R × C grid  (default 4 × 4 = 16 patches)
              │
              ▼
       [P₀] [P₁] [P₂]  ...  [P₁₅]   ← spatial patches


  STEP 2 · EMBED (Feature Extraction → Vectors)
  ─────────────────────────────────────────────────────────────────────────────
  Each Patch Pᵢ
      │
      ├─► HOG descriptor        (shape / edge / gradient features)
      │       └── resize patch to 128×128
      │           → 9 orientations, 16×16 px/cell, 2×2 cells/block
      │           → normalised HOG vector  (~324 dims)
      │
      ├─► RGB colour histogram   (colour distribution features)
      │       └── 32 bins × 3 channels
      │           → normalised colour vector  (96 dims)
      │
      └─► Concatenate → Feature Vector Vᵢ  (~420 dims, L2-normalised)
              │
              ▼
       [V₀] [V₁] [V₂]  ...  [V₁₅]


  STEP 3 · INDEX (Vector Store)
  ─────────────────────────────────────────────────────────────────────────────
  Reference check vectors
      │
      └─► Stored in-memory as the "vector store"
              ─────────────────────────────────────
              │ Patch │ Grid cell │ Feature vector │
              │───────│───────────│────────────────│
              │  V₀   │  [0,0]    │  ~420-dim vec  │
              │  V₁   │  [0,1]    │  ~420-dim vec  │
              │  ...  │   ...     │      ...       │
              ─────────────────────────────────────


  STEP 4 · SEARCH (Cosine Similarity Retrieval)
  ─────────────────────────────────────────────────────────────────────────────
  Suspect patch vector Sᵢ
      │
      ├─► Positional search   cosine_sim(Sᵢ, Vᵢ)        ← same grid cell
      │
      └─► Full search         cosine_sim(Sᵢ, Vⱼ) ∀ j   ← all reference patches
              │
              ▼
       Similarity scores per patch  →  N × N similarity matrix
              │
              └─► Patches with score < threshold  →  ANOMALOUS (retrieved docs)


  STEP 5 · RAG (Retrieval-Augmented Generation)
  ─────────────────────────────────────────────────────────────────────────────
  Anomalous patches (retrieved context)
      │
      ├─► Structured context block:
      │       • Preprocessing steps applied
      │       • Per-patch similarity scores
      │       • Flagged region coordinates
      │       • Mean / min similarity statistics
      │
      └─► [Optional] GPT-4o
              │   Input:  reference image + suspect image + retrieved context
              │
              └─► Verdict JSON:
                      • verdict          (legitimate / suspicious / fraudulent)
                      • fraud_score      (0–100)
                      • confidence       (low / medium / high)
                      • summary          (references specific patch regions)
                      • anomalies        (list of differing regions)
                      • matched_features (list of matching regions)
                      • recommendation   (approve / flag / reject)


  STEP 6 · VISUALISE
  ─────────────────────────────────────────────────────────────────────────────
  Results rendered across 6 tabs in Streamlit:

  ┌──────────────────┬──────────────────────────────────────────────────────┐
  │ Tab              │ Content                                              │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ Preprocessing    │ Image strip showing each preprocessing stage        │
  │                  │ before/after for both reference and suspect check    │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ Heatmap          │ Suspect check overlaid with colour-coded similarity  │
  │                  │ score per patch (green=OK, red=anomalous) +         │
  │                  │ best-match bar chart                                 │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ Anomalous patches│ Per-flagged-patch rows (sorted worst-first):        │
  │                  │   reference | suspect | abs diff ×4 | diff heatmap  │
  │                  │ + summary table with per-patch status               │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ Full matrix      │ N×N cosine-similarity matrix (all patch pairs)      │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ RAG context      │ Raw retrieved context block sent to GPT-4o          │
  ├──────────────────┼──────────────────────────────────────────────────────┤
  │ GPT-4o verdict   │ Fraud score, verdict badge, anomaly list, JSON dump │
  └──────────────────┴──────────────────────────────────────────────────────┘
```

---

## Why CV RAG?

Traditional fraud detection either relies purely on rule-based image checks (brittle) or sends raw images to an LLM with no structured grounding (expensive and hallucination-prone). CV RAG combines the best of both:

| Step | Role | Analogy |
|---|---|---|
| Preprocessing | Clean noisy or skewed scans before any comparison | Document normalisation |
| Patch chunking | Decompose the check into semantically meaningful regions | Chunking documents into passages |
| Feature extraction | Convert each region to a dense numerical vector | Embedding passages |
| Similarity search | Find which regions differ most between the two checks | Retrieval |
| GPT-4o verdict | Interpret the retrieved anomaly evidence | Generation |

The LLM only sees structured, pre-computed evidence — it cannot hallucinate about regions that the CV pipeline already measured.

---

## Feature Vector Design

Each image patch is converted to a single vector by concatenating two descriptors:

```
Feature vector = [ HOG (normalised) | RGB colour histogram (normalised) ]
                  ←── ~324 dims ───→   ←────────── 96 dims ─────────────→
                  ←────────────────── ~420 dims total ────────────────────→
```

**HOG (Histogram of Oriented Gradients)**
- Captures local edge directions, gradients, and texture
- Sensitive to alterations in printed characters, MICR lines, and signatures
- Computed on greyscale; 9 orientations, 16×16 px cells, 2×2 cell blocks

**RGB Colour Histogram**
- Captures the ink and paper colour distribution per region
- Detects paper swaps, ink colour changes, scan artefacts
- 32 bins per channel × 3 channels

Both components are L2-normalised before concatenation so neither dominates the cosine-similarity calculation.

---

## Similarity Search

Cosine similarity is computed in two modes simultaneously:

```
Positional similarity   cosine_sim(suspect_patch[i], reference_patch[i])
                         ↑ Compares each region to its exact counterpart

Full similarity matrix  cosine_sim(suspect_patch[i], reference_patch[j]) ∀ j
                         ↑ Finds the best-matching region anywhere on the reference
```

A patch is flagged as **anomalous** when its positional similarity falls below the configurable threshold (default 0.80). The N×N matrix is also displayed so analysts can spot structural misalignments where a suspect region matches the reference better at a different location.

---

## Preprocessing Pipeline Detail

| Step | Algorithm | Purpose |
|---|---|---|
| Resize | `skimage.transform.resize` | Standardise both checks to the same canvas so grid cells cover identical physical regions |
| Deskew | Canny edges → Hough transform → `skimage.transform.rotate` | Correct scanning tilt (corrects up to ±15°) |
| Denoise | Gaussian / Median / Bilateral / Total-Variation | Remove scanner noise that corrupts HOG gradients |
| CLAHE | `skimage.exposure.equalize_adapthist` per channel | Restore local contrast in faded or over-exposed scans |
| Sharpen | `skimage.filters.unsharp_mask` | Enhance MICR line, signature, and amount field edges |
| Normalise | `skimage.exposure.rescale_intensity` | Remove global brightness / exposure differences between scans |

All steps are independently toggleable in the sidebar. Preprocessing is applied identically to both the reference and suspect images before vectorisation.

---

## Stack

| Component | Library |
|---|---|
| App framework | Streamlit |
| Image loading | Pillow |
| Preprocessing | scikit-image (`skimage`) |
| Feature extraction | scikit-image HOG, NumPy |
| Similarity search | SciPy (`cosine` distance) |
| Visualisation | Matplotlib |
| LLM verdict (optional) | OpenAI GPT-4o |
| Language | Python 3.11 |

---

## Running Locally

```bash
# Install dependencies
pip install streamlit openai pillow numpy scipy scikit-image matplotlib

# Set your OpenAI key (optional — app runs CV-only without it)
export OPENAI_API_KEY=sk-...

# Run
streamlit run streamlit_app/app.py --server.port 5000
```

---

## Configuration

All pipeline parameters are adjustable from the sidebar at runtime with no code changes required:

| Control | Default | Effect |
|---|---|---|
| Grid rows | 4 | Number of horizontal divisions |
| Grid cols | 4 | Number of vertical divisions |
| Anomaly threshold | 0.80 | Similarity below this flags a patch |
| Preprocessing toggles | All on | Enable / disable each cleaning step |
| Denoise method | gaussian | Choice of denoising algorithm |
| CLAHE clip limit | 0.03 | Local contrast amplification cap |
| Sharpen radius / amount | 1.5 / 1.0 | Unsharp mask parameters |
| GPT-4o verdict | Auto | Requires `OPENAI_API_KEY` secret |
