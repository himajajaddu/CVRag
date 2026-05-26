"""
Check Fraud Detector — CV RAG Pipeline
=======================================
0. PREPROCESS : Deskew → Denoise → CLAHE contrast → Sharpen → Normalise
1. CHUNK      : Divide both images into a configurable grid of patches
2. EMBED      : Extract HOG + colour-histogram feature vectors per patch
3. INDEX      : Store comparator patch vectors as the "vector store"
4. SEARCH     : Cosine-similarity search per patch
5. RAG        : Anomalous regions → retrieved context → GPT-4o verdict
6. DISPLAY    : Heatmap overlay + full similarity matrix + report
"""

import base64
import json
import os
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st
from PIL import Image
from scipy.spatial.distance import cosine
from scipy.ndimage import median_filter
from skimage.color import rgb2gray
from skimage.exposure import equalize_adapthist, rescale_intensity
from skimage.feature import hog, canny
from skimage.filters import gaussian, unsharp_mask, threshold_otsu
from skimage.transform import rotate, resize, hough_line, hough_line_peaks
from skimage.restoration import denoise_bilateral, denoise_tv_chambolle

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = bool(os.environ.get("OPENAI_API_KEY", "").strip())
except ImportError:
    OPENAI_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
PATCH_SIZE    = (128, 128)
HOG_ORI       = 9
HOG_PPC       = (16, 16)
HOG_CPB       = (2, 2)
COLOUR_BINS   = 32
STD_W, STD_H  = 1200, 600   # standardised check canvas size

st.set_page_config(
    page_title="Check Fraud Detector · CV RAG",
    page_icon="🔍",
    layout="wide",
)


# ═════════════════════════════════════════════════════════════════════════════
# 0 · PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def _to_float(img: np.ndarray) -> np.ndarray:
    """Ensure float32 in [0, 1]."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip to [0, 1] and convert to uint8."""
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def step_resize(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize to a standard canvas so all checks are the same shape."""
    resized = resize(img, (target_h, target_w, img.shape[2]), anti_aliasing=True)
    return resized.astype(np.float32)


def step_deskew(img: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Detect dominant line angle with Hough transform and rotate to straighten.
    Returns (corrected_image, angle_degrees).
    """
    gray = rgb2gray(img)
    edges = canny(gray, sigma=2.0)
    tested_angles = np.linspace(-np.pi / 4, np.pi / 4, 360, endpoint=False)
    h, theta, d = hough_line(edges, theta=tested_angles)
    angle_deg = 0.0
    try:
        _, angles, _ = hough_line_peaks(h, theta, d, num_peaks=10)
        if len(angles) > 0:
            angle_deg = float(np.rad2deg(np.median(angles)))
            # Only correct if skew is non-trivial (> 0.3°) and < 15°
            if abs(angle_deg) > 0.3:
                angle_deg = max(min(angle_deg, 15.0), -15.0)
                img = rotate(img, -angle_deg, resize=False, mode="edge")
    except Exception:
        pass
    return img.astype(np.float32), angle_deg


def step_denoise(img: np.ndarray, method: str, strength: float) -> np.ndarray:
    """
    Denoise each channel.
    Methods: 'gaussian', 'median', 'bilateral', 'tv'
    """
    if method == "gaussian":
        sigma = strength * 2.0       # strength 0.1→σ=0.2, 1.0→σ=2.0
        out = np.stack([gaussian(img[:, :, c], sigma=sigma) for c in range(3)], axis=2)
    elif method == "median":
        size = max(1, int(strength * 5))
        out = np.stack([median_filter(img[:, :, c], size=size) for c in range(3)], axis=2)
    elif method == "bilateral":
        out = denoise_bilateral(img, sigma_color=strength * 0.2,
                                sigma_spatial=strength * 3, channel_axis=2)
    elif method == "tv":
        out = denoise_tv_chambolle(img, weight=strength * 0.1, channel_axis=2)
    else:
        out = img
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def step_clahe(img: np.ndarray, clip_limit: float) -> np.ndarray:
    """Apply CLAHE per channel to improve local contrast."""
    out = np.stack(
        [equalize_adapthist(img[:, :, c], clip_limit=clip_limit) for c in range(3)],
        axis=2,
    )
    return out.astype(np.float32)


def step_sharpen(img: np.ndarray, radius: float, amount: float) -> np.ndarray:
    """Unsharp mask to enhance fine details (text, signatures, MICR)."""
    out = np.stack(
        [unsharp_mask(img[:, :, c], radius=radius, amount=amount) for c in range(3)],
        axis=2,
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def step_normalise(img: np.ndarray) -> np.ndarray:
    """Stretch intensity to full [0, 1] range per channel."""
    out = np.stack(
        [rescale_intensity(img[:, :, c], out_range=(0.0, 1.0)) for c in range(3)],
        axis=2,
    )
    return out.astype(np.float32)


def preprocess_image(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, list[dict]]:
    """
    Run the full preprocessing pipeline according to cfg.
    Returns (processed_image_uint8, list_of_step_snapshots).
    Each snapshot: {'name': str, 'image': np.ndarray uint8}
    """
    steps = []
    steps.append({"name": "Original", "image": _to_uint8(img.astype(np.float32) / 255.0
                                                          if img.dtype == np.uint8
                                                          else img)})

    f = _to_float(img)

    # ── 1. Resize ─────────────────────────────────────────────────────────────
    if cfg.get("resize"):
        f = step_resize(f, cfg["resize_w"], cfg["resize_h"])
        steps.append({"name": f"Resize → {cfg['resize_w']}×{cfg['resize_h']}", "image": _to_uint8(f)})

    # ── 2. Deskew ─────────────────────────────────────────────────────────────
    if cfg.get("deskew"):
        f, angle = step_deskew(f)
        steps.append({"name": f"Deskew (angle={angle:.2f}°)", "image": _to_uint8(f)})

    # ── 3. Denoise ────────────────────────────────────────────────────────────
    if cfg.get("denoise"):
        f = step_denoise(f, cfg["denoise_method"], cfg["denoise_strength"])
        steps.append({"name": f"Denoise ({cfg['denoise_method']}, str={cfg['denoise_strength']:.2f})",
                      "image": _to_uint8(f)})

    # ── 4. CLAHE ──────────────────────────────────────────────────────────────
    if cfg.get("clahe"):
        f = step_clahe(f, cfg["clahe_clip"])
        steps.append({"name": f"CLAHE (clip={cfg['clahe_clip']:.2f})", "image": _to_uint8(f)})

    # ── 5. Sharpen ────────────────────────────────────────────────────────────
    if cfg.get("sharpen"):
        f = step_sharpen(f, cfg["sharpen_radius"], cfg["sharpen_amount"])
        steps.append({"name": f"Sharpen (r={cfg['sharpen_radius']:.1f}, a={cfg['sharpen_amount']:.1f})",
                      "image": _to_uint8(f)})

    # ── 6. Normalise ──────────────────────────────────────────────────────────
    if cfg.get("normalise"):
        f = step_normalise(f)
        steps.append({"name": "Normalise (intensity rescale)", "image": _to_uint8(f)})

    result = _to_uint8(f)
    steps.append({"name": "Final (preprocessed)", "image": result})
    return result, steps


def show_preprocessing_pipeline(steps: list[dict]):
    """Display each preprocessing stage side-by-side."""
    n = len(steps)
    fig, axes = plt.subplots(1, n, figsize=(min(4 * n, 24), 3.5))
    if n == 1:
        axes = [axes]
    for ax, step in zip(axes, steps):
        ax.imshow(step["image"])
        ax.set_title(step["name"], fontsize=8, wrap=True)
        ax.axis("off")
    plt.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# 1-2 · CHUNKING + FEATURE EXTRACTION
# ═════════════════════════════════════════════════════════════════════════════

def load_image(uploaded) -> np.ndarray:
    img = Image.open(uploaded).convert("RGB")
    return np.array(img)


def chunk_image(img: np.ndarray, grid_rows: int, grid_cols: int) -> list[np.ndarray]:
    h, w = img.shape[:2]
    rh, rw = h // grid_rows, w // grid_cols
    return [img[r * rh:(r + 1) * rh, c * rw:(c + 1) * rw]
            for r in range(grid_rows) for c in range(grid_cols)]


def patch_feature_vector(patch: np.ndarray) -> np.ndarray:
    """HOG (shape) + RGB colour histogram (colour) → L2-normalised concat."""
    p = resize(patch, PATCH_SIZE, anti_aliasing=True)
    gray = rgb2gray(p)
    hog_vec = hog(gray, orientations=HOG_ORI,
                  pixels_per_cell=HOG_PPC, cells_per_block=HOG_CPB,
                  visualize=False)
    hog_norm = hog_vec / (np.linalg.norm(hog_vec) + 1e-8)
    colour_hist = np.concatenate([
        np.histogram(p[:, :, c], bins=COLOUR_BINS, range=(0.0, 1.0))[0].astype(np.float32)
        for c in range(3)
    ])
    colour_norm = colour_hist / (np.linalg.norm(colour_hist) + 1e-8)
    return np.concatenate([hog_norm, colour_norm])


def embed_image(img: np.ndarray, grid_rows: int, grid_cols: int) -> dict:
    patches = chunk_image(img, grid_rows, grid_cols)
    vectors = [patch_feature_vector(p) for p in patches]
    return {"patches": patches, "vectors": vectors,
            "grid": (grid_rows, grid_cols), "shape": img.shape}


# ═════════════════════════════════════════════════════════════════════════════
# 3-4 · SIMILARITY SEARCH
# ═════════════════════════════════════════════════════════════════════════════

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - cosine(a, b))


def similarity_search(comp_store: dict, susp_store: dict) -> dict:
    cv, sv = comp_store["vectors"], susp_store["vectors"]
    n = len(sv)
    sim_matrix = np.array([[cosine_sim(sv[i], cv[j]) for j in range(n)] for i in range(n)],
                           dtype=np.float32)
    positional_scores  = np.diag(sim_matrix)
    best_match_idx     = np.argmax(sim_matrix, axis=1)
    best_match_scores  = sim_matrix[np.arange(n), best_match_idx]
    return {"sim_matrix": sim_matrix,
            "positional_scores": positional_scores,
            "best_match_idx": best_match_idx,
            "best_match_scores": best_match_scores,
            "n_patches": n}


# ═════════════════════════════════════════════════════════════════════════════
# 5 · RAG CONTEXT + GPT-4o VERDICT
# ═════════════════════════════════════════════════════════════════════════════

def build_rag_context(result: dict, grid_rows: int, grid_cols: int,
                      threshold: float, preproc_steps: list[str]) -> str:
    scores, best_scores = result["positional_scores"], result["best_match_scores"]
    n = len(scores)
    lines = [
        "=== RETRIEVED ANOMALY CONTEXT (CV RAG) ===",
        f"Preprocessing applied : {', '.join(preproc_steps) if preproc_steps else 'none'}",
        f"Grid                  : {grid_rows}×{grid_cols}",
        f"Threshold             : {threshold:.2f}",
        f"Mean positional sim   : {np.mean(scores):.3f}",
        f"Min  positional sim   : {np.min(scores):.3f}",
        f"Anomalous patches     : {int(np.sum(scores < threshold))}/{n}",
        "",
    ]
    for idx in range(n):
        r, c = idx // grid_cols, idx % grid_cols
        flag = "ANOMALOUS" if scores[idx] < threshold else "OK"
        lines.append(f"Patch [{r},{c}] pos_sim={scores[idx]:.3f}  "
                     f"best_sim={best_scores[idx]:.3f}  [{flag}]")
    lines.append("===========================================")
    return "\n".join(lines)


def gpt_verdict(comp_b64: str, susp_b64: str, rag_ctx: str) -> dict:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    system = (
        "You are a forensic document examiner.\n"
        "A computer-vision pipeline has already compared the two check images "
        "using HOG+colour-histogram patch vectors and cosine similarity search.\n"
        "The retrieved similarity data below is your RAG context:\n\n"
        + rag_ctx +
        "\n\nAnalyse the two images (comparator first, then suspect) and respond "
        "with ONLY valid JSON:\n"
        "{\n"
        '  "verdict": "legitimate"|"suspicious"|"fraudulent",\n'
        '  "fraud_score": <0–100>,\n'
        '  "confidence": "low"|"medium"|"high",\n'
        '  "summary": "<2-3 sentences referencing specific patch regions>",\n'
        '  "anomalies": ["<region + what differs>"],\n'
        '  "matched_features": ["<region + what matches>"],\n'
        '  "recommendation": "<approve|flag for review|reject>"\n'
        "}"
    )
    rsp = client.chat.completions.create(
        model="gpt-4o",
        max_completion_tokens=1024,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": system},
            {"type": "image_url", "image_url": {"url": comp_b64, "detail": "high"}},
            {"type": "image_url", "image_url": {"url": susp_b64, "detail": "high"}},
        ]}],
    )
    raw = rsp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"verdict": "unknown", "fraud_score": -1, "confidence": "low",
                "summary": raw, "anomalies": [], "matched_features": [],
                "recommendation": "manual review"}


# ═════════════════════════════════════════════════════════════════════════════
# 6 · VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def draw_heatmap(img: np.ndarray, scores: np.ndarray,
                 grid_rows: int, grid_cols: int, threshold: float) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Patch Similarity Heatmap", fontsize=13, weight="bold")
    h, w = img.shape[:2]
    rh, rw = h // grid_rows, w // grid_cols

    ax = axes[0]
    ax.imshow(img)
    ax.set_title("Suspect check — region similarity overlay")
    ax.axis("off")
    for idx, score in enumerate(scores):
        r, c = idx // grid_cols, idx % grid_cols
        colour = plt.cm.RdYlGn(score)
        rect = mpatches.FancyBboxPatch(
            (c * rw, r * rh), rw, rh,
            boxstyle="square,pad=0", linewidth=2,
            edgecolor=colour, facecolor=(*colour[:3], 0.25),
        )
        ax.add_patch(rect)
        ax.text(c * rw + rw / 2, r * rh + rh / 2,
                f"{score:.2f}", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.45, pad=1, linewidth=0))

    ax2 = axes[1]
    grid = scores.reshape(grid_rows, grid_cols)
    im = ax2.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax2.set_title(f"Grid matrix (threshold={threshold:.2f})")
    for r in range(grid_rows):
        for c in range(grid_cols):
            ax2.text(c, r, f"{grid[r, c]:.2f}", ha="center", va="center",
                     fontsize=9, color="black", fontweight="bold")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def draw_patch_comparison(comp_store: dict, susp_store: dict,
                          scores: np.ndarray, best_scores: np.ndarray,
                          best_match_idx: np.ndarray,
                          grid_rows: int, grid_cols: int,
                          threshold: float) -> plt.Figure | None:
    """
    For every flagged patch render a row of four panels:
      [reference patch] | [suspect patch] | [absolute diff] | [HOG diff heatmap]
    Sorted by ascending similarity (worst first).
    Returns None if no patches are flagged.
    """
    flagged = [(idx, scores[idx], best_scores[idx], best_match_idx[idx])
               for idx in range(len(scores)) if scores[idx] < threshold]
    if not flagged:
        return None

    # Sort worst first
    flagged.sort(key=lambda x: x[1])
    n = len(flagged)

    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n),
                              gridspec_kw={"wspace": 0.05, "hspace": 0.55})
    if n == 1:
        axes = axes[np.newaxis, :]   # ensure 2-D

    for row, (idx, pos_sim, best_sim, best_idx) in enumerate(flagged):
        r, c = idx // grid_cols, idx % grid_cols

        comp_patch = comp_store["patches"][idx]
        susp_patch = susp_store["patches"][idx]

        # Resize both to the same shape for diff computation
        target = PATCH_SIZE
        comp_r = resize(comp_patch, (*target, 3), anti_aliasing=True)
        susp_r = resize(susp_patch, (*target, 3), anti_aliasing=True)

        # Absolute pixel difference (amplified for visibility)
        diff = np.abs(comp_r.astype(np.float32) - susp_r.astype(np.float32))
        diff_amp = np.clip(diff * 4.0, 0.0, 1.0)

        # Per-channel mean difference as a single-channel heatmap
        diff_gray = diff.mean(axis=2)

        border_col = plt.cm.RdYlGn(pos_sim)

        titles = [
            f"Reference [{r},{c}]",
            f"Suspect [{r},{c}]\nsim={pos_sim:.3f}",
            "Abs diff (×4)",
            "Diff heatmap",
        ]
        imgs = [comp_r, susp_r, diff_amp, None]

        for col_idx, (title, img) in enumerate(zip(titles, imgs)):
            ax = axes[row, col_idx]
            if col_idx == 3:
                ax.imshow(diff_gray, cmap="hot", vmin=0, vmax=0.5)
            else:
                ax.imshow(img)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(border_col)
                spine.set_linewidth(3)

        # Row label on the left
        axes[row, 0].set_ylabel(
            f"Patch {idx}  sim={pos_sim:.3f}",
            fontsize=8, labelpad=4, rotation=0, ha="right", va="center"
        )

    fig.suptitle(
        f"Anomalous Patches — {n} flagged  (threshold={threshold:.2f})  "
        "· Red border = worst match",
        fontsize=11, weight="bold", y=1.01,
    )
    return fig


def draw_full_matrix(sim_matrix: np.ndarray) -> plt.Figure:
    n = sim_matrix.shape[0]
    fig, ax = plt.subplots(figsize=(max(6, n * 0.7), max(5, n * 0.6)))
    im = ax.imshow(sim_matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_title("Full N×N cosine-similarity matrix\n(rows=suspect patches · cols=comparator patches)")
    ax.set_xlabel("Comparator patch idx")
    ax.set_ylabel("Suspect patch idx")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{sim_matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def img_to_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ═════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═════════════════════════════════════════════════════════════════════════════
for k, v in [("comp_store", None), ("comp_img_pre", None), ("comp_name", None),
             ("comp_steps", None), ("susp_img_pre", None), ("susp_steps", None),
             ("search_result", None), ("rag_context", None), ("verdict", None),
             ("preproc_step_names", [])]:
    if k not in st.session_state:
        st.session_state[k] = v


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR — controls
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Pipeline settings")

    st.subheader("📐 Grid")
    grid_rows = st.slider("Rows", 2, 6, 4)
    grid_cols = st.slider("Cols", 2, 8, 4)
    threshold = st.slider("Anomaly threshold", 0.50, 0.99, 0.80, 0.01,
                           help="Similarity below this → flagged as anomalous")

    st.subheader("🔬 Preprocessing steps")
    cfg = {}

    cfg["resize"] = st.toggle("1 · Resize to standard canvas", value=True)
    if cfg["resize"]:
        cfg["resize_w"] = st.number_input("Width px", 400, 2400, STD_W, 100)
        cfg["resize_h"] = st.number_input("Height px", 200, 1200, STD_H, 100)

    cfg["deskew"] = st.toggle("2 · Deskew (Hough-line rotation)", value=True)

    cfg["denoise"] = st.toggle("3 · Denoise", value=True)
    if cfg["denoise"]:
        cfg["denoise_method"] = st.selectbox("Method",
            ["gaussian", "median", "bilateral", "tv"])
        cfg["denoise_strength"] = st.slider("Strength", 0.05, 1.0, 0.3, 0.05)

    cfg["clahe"] = st.toggle("4 · CLAHE contrast enhancement", value=True)
    if cfg["clahe"]:
        cfg["clahe_clip"] = st.slider("Clip limit", 0.01, 0.10, 0.03, 0.005)

    cfg["sharpen"] = st.toggle("5 · Sharpen (unsharp mask)", value=True)
    if cfg["sharpen"]:
        cfg["sharpen_radius"] = st.slider("Radius", 0.5, 5.0, 1.5, 0.5)
        cfg["sharpen_amount"] = st.slider("Amount", 0.1, 3.0, 1.0, 0.1)

    cfg["normalise"] = st.toggle("6 · Normalise intensity", value=True)

    st.divider()
    use_gpt = st.toggle("GPT-4o verdict (RAG generation)",
                         value=OPENAI_AVAILABLE, disabled=not OPENAI_AVAILABLE,
                         help="Requires OPENAI_API_KEY secret.")

    st.divider()
    st.markdown("**Feature vector dims**")
    _sample_hog = hog(np.zeros(PATCH_SIZE), orientations=HOG_ORI,
                      pixels_per_cell=HOG_PPC, cells_per_block=HOG_CPB,
                      visualize=False)
    st.code(f"HOG    : {_sample_hog.shape[0]}\n"
            f"Colour : {COLOUR_BINS * 3}\n"
            f"Total  : {_sample_hog.shape[0] + COLOUR_BINS * 3}")
    st.markdown("**Similarity metric:** cosine")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ═════════════════════════════════════════════════════════════════════════════
st.title("🔍 Check Fraud Detector — CV RAG")
st.markdown(
    "**Pipeline:** preprocess → chunk → HOG+colour vectors → "
    "cosine similarity search → retrieve anomalies → GPT-4o verdict"
)
st.divider()


# ── STEP 1: Comparator ────────────────────────────────────────────────────────
st.header("Step 1 — Reference Check (preprocess + vectorize)")
c1, c2 = st.columns([1, 2])

with c1:
    comp_file = st.file_uploader("Upload reference check",
                                  type=["png","jpg","jpeg","webp"], key="comp_up")
    if comp_file:
        raw_comp = load_image(comp_file)
        st.image(raw_comp, caption="Raw reference check", use_container_width=True)

        if st.button("⚙️ Preprocess + Vectorize", type="primary", use_container_width=True):
            with st.spinner("Preprocessing…"):
                proc_comp, comp_steps = preprocess_image(raw_comp, cfg)
            with st.spinner(f"Embedding {grid_rows}×{grid_cols} patches…"):
                store = embed_image(proc_comp, grid_rows, grid_cols)
            step_names = [s["name"] for s in comp_steps if s["name"] not in ("Original", "Final (preprocessed)")]
            st.session_state.update({
                "comp_store": store,
                "comp_img_pre": proc_comp,
                "comp_name": comp_file.name,
                "comp_steps": comp_steps,
                "preproc_step_names": step_names,
                "search_result": None,
                "verdict": None,
            })
            st.success(f"Stored {len(store['vectors'])} patch vectors (dim={len(store['vectors'][0])})")

with c2:
    if st.session_state.comp_steps:
        tab_pre, tab_patches = st.tabs(["Preprocessing pipeline", "Patch grid"])

        with tab_pre:
            fig_pre = show_preprocessing_pipeline(st.session_state.comp_steps)
            st.pyplot(fig_pre, use_container_width=True)
            plt.close(fig_pre)

        with tab_patches:
            store = st.session_state.comp_store
            gr, gc = store["grid"]
            fig_p, axes = plt.subplots(gr, gc, figsize=(gc * 1.5, gr * 1.0))
            for idx, patch in enumerate(store["patches"]):
                r, c = idx // gc, idx % gc
                ax = axes[r, c] if gr > 1 and gc > 1 else (axes[idx] if gr == 1 or gc == 1 else axes)
                ax.imshow(patch)
                ax.set_title(f"[{r},{c}]", fontsize=7)
                ax.axis("off")
            plt.suptitle("Comparator patches (vector store)", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig_p, use_container_width=True)
            plt.close(fig_p)
    else:
        st.info("Preprocess a reference check to see the pipeline steps and patch grid here.")

st.divider()


# ── STEP 2: Suspect check ─────────────────────────────────────────────────────
st.header("Step 2 — Suspect Check (preprocess + similarity search + RAG)")

if not st.session_state.comp_store:
    st.warning("Complete Step 1 first — preprocess and vectorize a reference check.")
else:
    st.markdown(f"Reference: **{st.session_state.comp_name}**")
    c3, c4 = st.columns([1, 2])

    with c3:
        susp_file = st.file_uploader("Upload suspect check",
                                      type=["png","jpg","jpeg","webp"], key="susp_up")
        if susp_file:
            raw_susp = load_image(susp_file)
            st.image(raw_susp, caption="Raw suspect check", use_container_width=True)

            if st.button("🔎 Preprocess + Analyze", type="primary", use_container_width=True):
                with st.spinner("Preprocessing suspect check…"):
                    proc_susp, susp_steps = preprocess_image(raw_susp, cfg)

                with st.spinner("Embedding + cosine similarity search…"):
                    susp_store = embed_image(proc_susp, grid_rows, grid_cols)
                    result     = similarity_search(st.session_state.comp_store, susp_store)
                    rag_ctx    = build_rag_context(result, grid_rows, grid_cols,
                                                   threshold, st.session_state.preproc_step_names)

                st.session_state.update({
                    "susp_img_pre": proc_susp,
                    "susp_steps": susp_steps,
                    "susp_store": susp_store,
                    "search_result": result,
                    "rag_context": rag_ctx,
                    "verdict": None,
                })

                if use_gpt and OPENAI_AVAILABLE:
                    with st.spinner("Sending anomaly context + images to GPT-4o…"):
                        verdict = gpt_verdict(
                            img_to_b64(st.session_state.comp_img_pre),
                            img_to_b64(proc_susp),
                            rag_ctx,
                        )
                        st.session_state.verdict = verdict

                st.success("Done!")

    with c4:
        if st.session_state.search_result:
            result   = st.session_state.search_result
            scores   = result["positional_scores"]
            best_sc  = result["best_match_scores"]
            n_p      = result["n_patches"]
            mean_sim = float(np.mean(scores))
            min_sim  = float(np.min(scores))
            n_flag   = int(np.sum(scores < threshold))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean similarity", f"{mean_sim:.3f}")
            m2.metric("Min similarity",  f"{min_sim:.3f}")
            m3.metric("Flagged patches", f"{n_flag}/{n_p}")
            cv_label = ("🟢 Likely Legitimate" if n_flag == 0 else
                        "🟡 Suspicious"         if n_flag <= n_p // 4 else
                        "🔴 Likely Fraudulent")
            m4.metric("CV verdict", cv_label)

            tabs = st.tabs(["Preprocessing", "Heatmap", "Anomalous patches", "Full matrix", "RAG context", "GPT-4o verdict"])

            # ── Tab 0: Preprocessing ─────────────────────────────────────────
            with tabs[0]:
                st.markdown("**Reference check preprocessing**")
                if st.session_state.comp_steps:
                    fig0 = show_preprocessing_pipeline(st.session_state.comp_steps)
                    st.pyplot(fig0, use_container_width=True)
                    plt.close(fig0)
                st.markdown("**Suspect check preprocessing**")
                if st.session_state.susp_steps:
                    fig0b = show_preprocessing_pipeline(st.session_state.susp_steps)
                    st.pyplot(fig0b, use_container_width=True)
                    plt.close(fig0b)
                col_pre_a, col_pre_b = st.columns(2)
                with col_pre_a:
                    st.markdown("**Reference (preprocessed)**")
                    if st.session_state.comp_img_pre is not None:
                        st.image(st.session_state.comp_img_pre, use_container_width=True)
                with col_pre_b:
                    st.markdown("**Suspect (preprocessed)**")
                    if st.session_state.susp_img_pre is not None:
                        st.image(st.session_state.susp_img_pre, use_container_width=True)

            # ── Tab 1: Heatmap ────────────────────────────────────────────────
            with tabs[1]:
                fig_h = draw_heatmap(st.session_state.susp_img_pre, scores,
                                     grid_rows, grid_cols, threshold)
                st.pyplot(fig_h, use_container_width=True)
                plt.close(fig_h)

                st.markdown("**Best-match similarity** (each suspect patch vs all comparator patches)")
                fig_b, ax_b = plt.subplots(figsize=(10, 1.5))
                for i, s in enumerate(best_sc):
                    ax_b.bar(i, s, color=plt.cm.RdYlGn(s), edgecolor="gray", linewidth=0.5)
                ax_b.axhline(threshold, color="red", linestyle="--", linewidth=1,
                             label=f"threshold={threshold:.2f}")
                ax_b.set_ylim(0, 1.05)
                ax_b.set_xlabel("Patch index")
                ax_b.set_ylabel("Best-match sim")
                ax_b.legend(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

            # ── Tab 2: Anomalous patches ──────────────────────────────────────
            with tabs[2]:
                if n_flag == 0:
                    st.success("No patches were flagged as anomalous — all regions "
                               f"scored above the threshold ({threshold:.2f}).")
                else:
                    st.markdown(
                        f"**{n_flag} of {n_p} patches flagged** (similarity < {threshold:.2f})  "
                        "— sorted worst first.  "
                        "Each row shows: reference patch · suspect patch · "
                        "amplified pixel diff (×4) · per-channel diff heatmap."
                    )

                    # All-patches summary table
                    rows_data = []
                    for idx in range(n_p):
                        r_g, c_g = idx // grid_cols, idx % grid_cols
                        flag = "🔴 ANOMALOUS" if scores[idx] < threshold else "🟢 OK"
                        rows_data.append({
                            "Patch": f"[{r_g},{c_g}]",
                            "Pos similarity": f"{scores[idx]:.3f}",
                            "Best-match sim": f"{best_sc[idx]:.3f}",
                            "Status": flag,
                        })
                    st.dataframe(rows_data, use_container_width=True, hide_index=True)

                    fig_cmp = draw_patch_comparison(
                        st.session_state.comp_store,
                        st.session_state.susp_store,
                        scores, best_sc, result["best_match_idx"],
                        grid_rows, grid_cols, threshold,
                    )
                    if fig_cmp is not None:
                        st.pyplot(fig_cmp, use_container_width=True)
                        plt.close(fig_cmp)

            # ── Tab 3: Full matrix ────────────────────────────────────────────
            with tabs[3]:
                fig_m = draw_full_matrix(result["sim_matrix"])
                st.pyplot(fig_m, use_container_width=True)
                plt.close(fig_m)
                st.caption("Diagonal = positional (same grid cell) similarity")

            # ── Tab 4: RAG context ────────────────────────────────────────────
            with tabs[4]:
                st.markdown("**Retrieved context passed to GPT-4o**")
                st.code(st.session_state.rag_context, language="text")

            # ── Tab 5: GPT-4o verdict ─────────────────────────────────────────
            with tabs[5]:
                verdict = st.session_state.verdict
                if not use_gpt:
                    st.info("GPT-4o disabled — enable in sidebar (requires OPENAI_API_KEY).")
                elif verdict is None:
                    st.info("Run the analysis to trigger the GPT-4o verdict.")
                else:
                    v = verdict.get("verdict", "unknown")
                    sc = verdict.get("fraud_score", -1)
                    if v == "legitimate":
                        st.success(f"✅ LEGITIMATE — fraud score {sc}/100")
                    elif v == "suspicious":
                        st.warning(f"⚠️ SUSPICIOUS — fraud score {sc}/100")
                    else:
                        st.error(f"🚨 FRAUDULENT — fraud score {sc}/100")

                    st.markdown(f"**Confidence:** {verdict.get('confidence','').upper()}  |  "
                                f"**Recommendation:** {verdict.get('recommendation','')}")
                    st.divider()
                    st.write(verdict.get("summary", ""))
                    ca, cm = st.columns(2)
                    with ca:
                        if verdict.get("anomalies"):
                            st.markdown("**🔴 Anomalies**")
                            for a in verdict["anomalies"]:
                                st.markdown(f"- {a}")
                    with cm:
                        if verdict.get("matched_features"):
                            st.markdown("**🟢 Matches**")
                            for m in verdict["matched_features"]:
                                st.markdown(f"- {m}")
                    with st.expander("Raw JSON"):
                        st.json(verdict)
        else:
            st.info("Analysis results will appear here after running the suspect check.")

st.divider()
st.caption("CV RAG · Preprocess → HOG+colour vectors → cosine similarity → RAG → GPT-4o")
