import cv2
import numpy as np


def skull_remove(img):
    # 1. Enhance Contrast (Local Stretching)
    # CLAHE helps reveal faint tumors that global stretching might miss
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)

    # 2. Thresholding
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Bridge the skull gap
    kernel = np.ones((11, 11), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 4. Initial Mask
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(img)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [c], -1, 255, thickness=-1)

    # 5. Aggressive Erosion (Strip the skin/skull)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=5)

    # 6. DELETE STRAY FRAGMENTS (The Fix for orientation tilt)
    # We keep only the largest connected object (the brain)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if num_labels > 2:  # More than just background and one object
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.zeros_like(mask)
        mask[labels == largest_label] = 255

    # 7. Final Extraction
    result = cv2.bitwise_and(img, img, mask=mask)

    # 8. Secondary Normalization to fix 'faint' looks
    if np.max(result) > 0:
        result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)

    return result, mask


def extract_tumour_candidates(brain: np.ndarray, bmask: np.ndarray) -> np.ndarray:
    """
    Classical tumour-candidate extractor used to produce a spatial attention
    map that guides patch weighting in build_patch_dataset.

    NOT used as labels — ground-truth masks still govern y_train.
    Used to up-weight patches that spatially overlap candidate regions.

    Pipeline
    ────────
    1. Global hyperintensity  : top 3% of intra-brain intensity
       (tumours are T2/FLAIR hyperintense in BraTS data)
    2. Local contrast anomaly : z-score > 2 in a 15×15 neighbourhood
       (catches tumours that are locally but not globally bright)
    3. Morphological cleanup  : close small gaps, remove blobs < 50 or > 50 000 px
    4. Ventricle suppression  : bilateral symmetric blobs near the midline
       are ventricles, not tumour — suppress them

    Returns
    ───────
    candidate_map : uint8 (H, W)  binary,  255 = tumour candidate
    """
    H, W = brain.shape
    brain_f = brain.astype(np.float32)

    # ── 1. Global hyperintensity ──────────────────────────────────────────
    brain_px = brain_f[bmask > 0]
    brain_px = brain_px[brain_px > 5]
    p97 = float(np.percentile(brain_px, 97))
    hyper_g = (brain_f > p97) & (bmask > 0)

    # ── 2. Local contrast z-score ─────────────────────────────────────────
    local_mean = cv2.blur(brain_f, (15, 15))
    local_sq = cv2.blur(brain_f**2, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq - local_mean**2, 0))
    z_score = np.where(local_std > 0, (brain_f - local_mean) / (local_std + 1e-6), 0)
    hyper_l = (z_score > 2.0) & (bmask > 0)

    cand = ((hyper_g | hyper_l).astype(np.uint8)) * 255

    # ── 3. Morphological cleanup ──────────────────────────────────────────
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    cleaned = np.zeros_like(cand)
    for i in range(1, n_lab):
        if 50 <= stats[i, cv2.CC_STAT_AREA] <= 50_000:
            cleaned[lab == i] = 255

    # ── 4. Ventricle suppression ──────────────────────────────────────────
    n_lab2, lab2, stats2, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    final = np.zeros_like(cleaned)
    for i in range(1, n_lab2):
        _, y = stats2[i, cv2.CC_STAT_LEFT], stats2[i, cv2.CC_STAT_TOP]
        _, bh = stats2[i, cv2.CC_STAT_WIDTH], stats2[i, cv2.CC_STAT_HEIGHT]
        area = stats2[i, cv2.CC_STAT_AREA]
        blob = (lab2 == i).astype(np.uint8)
        sym = np.sum(blob & np.fliplr(blob)) / max(area, 1)
        blob_cy = y + bh // 2
        near_centre = abs(blob_cy - H // 2) / H < 0.20
        if not (sym > 0.35 and near_centre and area > 500):
            final[lab2 == i] = 255

    return final
