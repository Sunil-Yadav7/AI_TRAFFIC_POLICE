"""
TrafficGuard AI
---------------
Inference-only traffic analysis application.

The checked-in YOLO weights are NOT retrained or modified. The pipeline uses
the exact class names embedded in those weights:

Model 1: car, motorcycle
Model 2: Seatbelt, NoSeatbelt
Model 3: LisencePlate, Motorcycle, WithHelmet, WithoutHelmet
Model 4: LisencePlate
"""

from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image
import streamlit as st


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

VEHICLE_CAR = "car"
VEHICLE_MOTORCYCLE = "motorcycle"

SEATBELT_PRESENT = "Seatbelt"
SEATBELT_ABSENT = "NoSeatbelt"

HELMET_PRESENT = "WithHelmet"
HELMET_ABSENT = "WithoutHelmet"
HELMET_MOTORCYCLE = "Motorcycle"

PLATE_CLASS = "LisencePlate"  # exact spelling embedded in the weights

# Internal detection thresholds. These are deliberately lower than the UI
# decision thresholds so small objects are not discarded prematurely.
VEHICLE_INTERNAL_CONF = 0.15
MOTORCYCLE_FALLBACK_CONF = 0.30
HELMET_INTERNAL_CONF = 0.10
SEATBELT_INTERNAL_CONF = 0.10
PLATE_INTERNAL_CONF = 0.10

# Larger inference sizes help small vehicles/heads/plates without retraining.
VEHICLE_IMGSZ = 960
HELMET_IMGSZ = 960
SEATBELT_IMGSZ = 960
PLATE_IMGSZ = 960

TILE_SIZE = 768
TILE_OVERLAP = 0.20
NMS_IOU = 0.50

MAX_FILE_SIZE_MB = 10


# ============================================================================
# PAGE / STYLE
# ============================================================================

st.set_page_config(
    page_title="TrafficGuard AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600&display=swap');

:root {
    --bg:#080b10; --surf:#0d1117; --card:#161b22; --bord:#21262d;
    --acc:#f0a500; --red:#ff4444; --grn:#00cc66; --blue:#79c0ff;
    --text:#e6edf3; --mute:#7d8590;
}
html, body, [class*="css"] {
    background:var(--bg)!important; color:var(--text)!important;
    font-family:'Exo 2',sans-serif!important;
}
#MainMenu, footer, header { visibility:hidden; }
.block-container { padding:1.5rem 2rem 3rem!important; max-width:1450px!important; }
.hero {
    background:linear-gradient(135deg,#0d1117 0%,#161b22 55%,#1a1200 100%);
    border:1px solid #f0a50030; border-radius:14px;
    padding:1.8rem 2.2rem; margin-bottom:1.5rem;
}
.hero-title {
    font-family:'Rajdhani',sans-serif; color:var(--acc);
    font-size:2.7rem; font-weight:700; letter-spacing:4px;
}
.hero-sub,.mono {
    font-family:'Share Tech Mono',monospace; color:var(--mute);
    font-size:.68rem; letter-spacing:1.5px;
}
.pips { display:flex; gap:7px; flex-wrap:wrap; margin-top:12px; }
.pip {
    font-family:'Share Tech Mono',monospace; font-size:.58rem;
    padding:4px 9px; border:1px solid #f0a50044; border-radius:4px;
    color:var(--acc);
}
.slabel {
    font-family:'Share Tech Mono',monospace; font-size:.64rem;
    letter-spacing:3px; color:var(--acc); text-transform:uppercase;
    border-left:3px solid var(--acc); padding-left:9px;
    margin:1.4rem 0 .75rem;
}
.mrow { display:flex; gap:10px; flex-wrap:wrap; }
.mcard {
    flex:1; min-width:115px; background:var(--card);
    border:1px solid var(--bord); border-radius:7px; padding:12px 14px;
}
.mnum { font-family:'Rajdhani'; font-size:1.8rem; font-weight:700; }
.mlbl { font-family:'Share Tech Mono'; color:var(--mute); font-size:.55rem;
        letter-spacing:1.2px; margin-top:3px; }
.red .mnum { color:var(--red); } .green .mnum { color:var(--grn); }
.gold .mnum { color:var(--acc); } .blue .mnum { color:var(--blue); }
.card {
    background:var(--card); border:1px solid var(--bord);
    border-radius:8px; padding:14px 16px; margin-bottom:10px;
}
.violation { border-left:4px solid var(--red); }
.compliant { border-left:4px solid var(--grn); }
.uncertain { border-left:4px solid var(--acc); }
.card-title { font-family:'Rajdhani'; font-size:1rem; letter-spacing:1px; }
.redtxt { color:var(--red); } .grntxt { color:var(--grn); }
.acctxt { color:var(--acc); } .mutetxt { color:var(--mute); }
.badge {
    display:inline-block; font-family:'Share Tech Mono'; font-size:.57rem;
    padding:2px 7px; border-radius:3px; margin-left:5px;
}
.b-red { color:var(--red); border:1px solid #ff444440; background:#ff444415; }
.b-grn { color:var(--grn); border:1px solid #00cc6630; background:#00cc6615; }
.b-acc { color:var(--acc); border:1px solid #f0a50033; background:#f0a50012; }
.b-blue { color:var(--blue); border:1px solid #79c0ff33; background:#79c0ff12; }
[data-testid="stSidebar"] { background:var(--surf)!important; border-right:1px solid var(--bord)!important; }
[data-testid="stFileUploader"] {
    background:var(--card)!important; border:2px dashed #f0a50040!important;
    border-radius:9px!important;
}
div.stButton>button {
    background:var(--acc)!important; color:#000!important;
    font-family:'Rajdhani'!important; font-weight:700!important;
    letter-spacing:2px!important; width:100%;
}
.status {
    background:#0d1117; border:1px solid var(--bord); border-radius:7px;
    padding:10px 14px; font-family:'Share Tech Mono'; font-size:.63rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def safe_crop(img, x1, y1, x2, y2):
    if img is None or img.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    x1 = max(0, min(w, int(round(x1))))
    y1 = max(0, min(h, int(round(y1))))
    x2 = max(0, min(w, int(round(x2))))
    y2 = max(0, min(h, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return img[y1:y2, x1:x2]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union else 0.0


def nms_by_class(detections, iou_threshold=NMS_IOU):
    """Class-aware NMS for detections gathered from multiple tiles/views."""
    kept = []
    for cls in sorted({d["class"] for d in detections}):
        cls_dets = sorted(
            [d for d in detections if d["class"] == cls],
            key=lambda d: d["conf"],
            reverse=True,
        )
        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)
            cls_dets = [
                d for d in cls_dets
                if iou(best["box"], d["box"]) < iou_threshold
            ]
    return kept


def run_model(model, image, conf_thresh, imgsz=None):
    if image is None or image.size == 0:
        return []

    kwargs = {"conf": conf_thresh, "verbose": False}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz

    result = model.predict(image, **kwargs)[0]
    names = result.names if hasattr(result, "names") else model.names
    output = []

    for box in result.boxes:
        cid = int(box.cls[0])
        if isinstance(names, dict):
            cname = names[cid]
        else:
            cname = names[cid]
        output.append({
            "class": cname,
            "conf": float(box.conf[0]),
            "box": box.xyxy[0].cpu().numpy().tolist(),
        })
    return output


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    step = max(1, int(tile_size * (1.0 - overlap)))
    starts = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def run_model_tiled(
    model,
    image,
    conf_thresh,
    imgsz,
    tile_size=TILE_SIZE,
    overlap=TILE_OVERLAP,
    include_full=True,
):
    """
    Run a model on the complete image plus overlapping tiles and remap tile
    coordinates back into the original image.
    """
    h, w = image.shape[:2]
    detections = []

    if include_full:
        detections.extend(
            run_model(model, image, conf_thresh, imgsz=imgsz)
        )

    xs = tile_starts(w, tile_size, overlap)
    ys = tile_starts(h, tile_size, overlap)

    for y0 in ys:
        for x0 in xs:
            tile = image[
                y0:min(y0 + tile_size, h),
                x0:min(x0 + tile_size, w),
            ]
            if tile.size == 0:
                continue

            for det in run_model(
                model,
                tile,
                conf_thresh,
                imgsz=imgsz,
            ):
                x1, y1, x2, y2 = det["box"]
                det["box"] = [
                    x1 + x0,
                    y1 + y0,
                    x2 + x0,
                    y2 + y0,
                ]
                detections.append(det)

    return nms_by_class(detections)


def filter_conf(detections, threshold):
    return [d for d in detections if d["conf"] >= threshold]


def crop_box_with_origin(image, box):
    x1, y1, x2, y2 = box
    crop = safe_crop(image, x1, y1, x2, y2)
    return crop, (max(0, int(x1)), max(0, int(y1)))


def remap_detection(det, origin_x, origin_y):
    out = dict(det)
    x1, y1, x2, y2 = det["box"]
    out["box"] = [
        x1 + origin_x,
        y1 + origin_y,
        x2 + origin_x,
        y2 + origin_y,
    ]
    return out


# ============================================================================
# VEHICLE DISCOVERY
# ============================================================================

def same_vehicle(a, b):
    """
    More tolerant duplicate test for Model-1 vs Model-3 motorcycle boxes.
    IoU alone can be low when one model draws a tighter motorcycle box.
    """
    if iou(a["box"], b["box"]) >= 0.25:
        return True

    small = a if box_area(a["box"]) <= box_area(b["box"]) else b
    large = b if small is a else a
    small_area = box_area(small["box"])

    if small_area <= 0:
        return False

    contained = intersection_area(
        small["box"], large["box"]
    ) / small_area

    scx, scy = box_center(small["box"])
    lcx, lcy = box_center(large["box"])

    return (
        contained >= 0.50
        and abs(scx - lcx) <= max(
            0.50 * (small["box"][2] - small["box"][0]), 40
        )
        and abs(scy - lcy) <= max(
            0.50 * (small["box"][3] - small["box"][1]), 40
        )
    )


def discover_vehicles(image, models, vehicle_conf, log_cb):
    """
    Primary vehicle discovery.

    Model 1 is the source for both cars and motorcycles. Because the existing
    Model 1 can miss small/occluded vehicles, it is run on overlapping tiles.
    Model 3's existing Motorcycle class is an additional motorcycle fallback.

    A Model-3 motorcycle found inside a Model-1 car crop is also considered;
    this specifically protects against the observed 'large car box around
    motorcycle + background car' failure.
    """
    log_cb("Model 1 full + tiled vehicle detection…", 10)

    model1 = run_model_tiled(
        models["vehicle"],
        image,
        VEHICLE_INTERNAL_CONF,
        VEHICLE_IMGSZ,
    )

    primary = filter_conf(model1, vehicle_conf)

    cars = [
        dict(d, source="model1")
        for d in primary
        if d["class"] == VEHICLE_CAR
    ]

    motos = [
        dict(d, source="model1")
        for d in primary
        if d["class"] == VEHICLE_MOTORCYCLE
    ]

    log_cb(
        f"Model 1 accepted → {len(cars)} car(s), {len(motos)} motorcycle(s).",
        18,
    )

    log_cb("Model 3 full + tiled motorcycle recovery…", 23)

    model3_all = run_model_tiled(
        models["helmet"],
        image,
        HELMET_INTERNAL_CONF,
        HELMET_IMGSZ,
    )

    model3_motos = [
        d for d in model3_all
        if d["class"] == HELMET_MOTORCYCLE
        and d["conf"] >= MOTORCYCLE_FALLBACK_CONF
    ]

    recovered = 0
    for d in model3_motos:
        candidate = {
            "class": VEHICLE_MOTORCYCLE,
            "conf": d["conf"],
            "box": d["box"],
            "source": "model3_fallback",
        }
        if not any(same_vehicle(candidate, existing) for existing in motos):
            motos.append(candidate)
            recovered += 1

    # Targeted Model-3 check inside each Model-1 car box. This catches the
    # specific failure mode visible in the user's rainy-image test.
    targeted_recovered = 0
    for car in list(cars):
        car_crop, origin = crop_box_with_origin(image, car["box"])
        if car_crop.size == 0:
            continue

        local = run_model(
            models["helmet"],
            car_crop,
            HELMET_INTERNAL_CONF,
            imgsz=HELMET_IMGSZ,
        )

        for det in local:
            if (
                det["class"] != HELMET_MOTORCYCLE
                or det["conf"] < MOTORCYCLE_FALLBACK_CONF
            ):
                continue

            candidate = remap_detection(det, origin[0], origin[1])
            candidate = {
                "class": VEHICLE_MOTORCYCLE,
                "conf": candidate["conf"],
                "box": candidate["box"],
                "source": "model3_car_crop_fallback",
            }

            if not any(same_vehicle(candidate, existing) for existing in motos):
                motos.append(candidate)
                targeted_recovered += 1

    # De-duplicate motorcycles after combining sources.
    motos = nms_by_class(motos, iou_threshold=0.35)

    # Suppress a car only when there is strong geometric evidence that it is
    # actually a motorcycle-containing/mixed false box. We do NOT suppress
    # every overlapping car, because legitimate traffic can overlap.
    kept_cars = []
    suppressed = 0

    for car in cars:
        car_area = box_area(car["box"])
        suspicious = False

        for moto in motos:
            moto_area = box_area(moto["box"])
            if car_area <= 0 or moto_area <= 0:
                continue

            overlap_on_car = (
                intersection_area(car["box"], moto["box"]) / car_area
            )
            overlap_on_moto = (
                intersection_area(car["box"], moto["box"]) / moto_area
            )

            # Also consider a generous rider/motorcycle region.
            mx1, my1, mx2, my2 = moto["box"]
            mw = mx2 - mx1
            mh = my2 - my1
            expanded_moto = [
                mx1 - 0.20 * mw,
                my1 - 0.80 * mh,
                mx2 + 0.20 * mw,
                my2 + 0.15 * mh,
            ]
            car_center = box_center(car["box"])
            center_in_expanded = (
                expanded_moto[0] <= car_center[0] <= expanded_moto[2]
                and expanded_moto[1] <= car_center[1] <= expanded_moto[3]
            )

            if (
                overlap_on_car >= 0.18
                and overlap_on_moto >= 0.20
                and car_area >= moto_area * 1.20
            ) or (
                center_in_expanded
                and overlap_on_moto >= 0.25
                and car_area >= moto_area * 1.20
            ):
                suspicious = True
                break

        if suspicious:
            suppressed += 1
        else:
            kept_cars.append(car)

    cars = kept_cars

    log_cb(
        f"Final vehicles → {len(cars)} car(s), {len(motos)} motorcycle(s).",
        30,
    )

    if recovered or targeted_recovered:
        log_cb(
            f"Motorcycle recovery → {recovered + targeted_recovered} added.",
            32,
        )

    if suppressed:
        log_cb(
            f"Removed {suppressed} mixed/false car box(es) overlapping "
            f"motorcycle detections.",
            34,
        )

    return cars, motos, model3_all


# ============================================================================
# VEHICLE-SPECIFIC ANALYSIS
# ============================================================================

def extend_moto_box(box, image_shape, top_pct=100, side_pct=12, bottom_pct=15):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return [
        max(0, x1 - bw * side_pct / 100),
        max(0, y1 - bh * top_pct / 100),
        min(w, x2 + bw * side_pct / 100),
        min(h, y2 + bh * bottom_pct / 100),
    ]


def extend_car_box(box, image_shape, side_pct=8, top_pct=8, bottom_pct=20):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return [
        max(0, x1 - bw * side_pct / 100),
        max(0, y1 - bh * top_pct / 100),
        min(w, x2 + bw * side_pct / 100),
        min(h, y2 + bh * bottom_pct / 100),
    ]


def decide_status(crop_dets, full_dets, region, positive, negative, threshold):
    """
    Decision rule for occupant status.

    A detected negative class above threshold wins over positive because one
    unhelmeted rider/passenger or one missing seatbelt is sufficient for a
    vehicle-level violation. If neither class is strong enough, status is
    uncertain rather than being guessed.
    """
    candidates = []

    for d in crop_dets:
        if d["class"] in {positive, negative}:
            candidates.append(d)

    for d in detections_in_region(full_dets, region, {positive, negative}):
        candidates.append(d)

    negatives = [
        d for d in candidates
        if d["class"] == negative and d["conf"] >= threshold
    ]
    positives = [
        d for d in candidates
        if d["class"] == positive and d["conf"] >= threshold
    ]

    if negatives:
        best = max(negatives, key=lambda d: d["conf"])
        return "violation", best

    if positives:
        best = max(positives, key=lambda d: d["conf"])
        return "compliant", best

    best_any = max(candidates, key=lambda d: d["conf"]) if candidates else None
    return "uncertain", best_any


def detections_in_region(detections, region, class_names):
    x1, y1, x2, y2 = region
    result = []
    for d in detections:
        if d["class"] not in class_names:
            continue
        cx, cy = box_center(d["box"])
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            result.append(d)
    return result


def plate_views(image, vehicle_crop, vehicle_box):
    """Return multiple views for the existing one-class plate detector."""
    views = []

    if vehicle_crop is not None and vehicle_crop.size:
        h, w = vehicle_crop.shape[:2]
        views.append(("expanded", vehicle_crop))

        lower = vehicle_crop[int(h * 0.35):, :]
        if lower.size:
            views.append(("lower", lower))

        bottom = vehicle_crop[int(h * 0.55):, :]
        if bottom.size:
            views.append(("bottom", bottom))

        center = vehicle_crop[
            int(h * 0.20):int(h * 0.95),
            int(w * 0.05):int(w * 0.95),
        ]
        if center.size:
            views.append(("center", center))

    original = safe_crop(image, *vehicle_box)
    if original.size:
        views.append(("original_box", original))

    return views


def detect_plate_multiview(
    model,
    image,
    vehicle_crop,
    vehicle_box,
    decision_threshold,
):
    """
    Detect the existing LisencePlate class from several vehicle views.

    Returns:
        plate_crop, accepted_confidence, best_candidate_confidence, source
    """
    candidates = []

    for view_name, view in plate_views(
        image, vehicle_crop, vehicle_box
    ):
        detections = run_model(
            model,
            view,
            PLATE_INTERNAL_CONF,
            imgsz=PLATE_IMGSZ,
        )

        for d in detections:
            if d["class"] != PLATE_CLASS:
                continue

            candidate_crop = safe_crop(view, *d["box"])
            if candidate_crop.size == 0:
                continue

            candidates.append({
                "crop": candidate_crop,
                "conf": d["conf"],
                "source": view_name,
            })

    if not candidates:
        return None, 0.0, 0.0, None

    best = max(candidates, key=lambda x: x["conf"])

    if best["conf"] < decision_threshold:
        return None, 0.0, best["conf"], best["source"]

    return (
        best["crop"],
        best["conf"],
        best["conf"],
        best["source"],
    )


def clean_plate_text(raw):
    text = re.sub(r"[^A-Z0-9\- ]", "", str(raw).upper())
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ocr_plate(reader, crop):
    if crop is None or crop.size == 0:
        return "", 0.0

    variants = []

    original = crop
    variants.append(("original", original))

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = max(2, min(6, int(240 / max(1, gray.shape[0]))))
    enlarged = cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(4, 4),
    )
    enhanced = clahe.apply(enlarged)
    variants.append(("clahe", enhanced))

    _, otsu = cv2.threshold(
        enhanced, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    variants.append(("otsu", otsu))

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )
    variants.append(("adaptive", adaptive))

    best_text = ""
    best_conf = 0.0

    for _, variant in variants:
        try:
            results = reader.readtext(
                variant,
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
            )
        except Exception:
            continue

        if not results:
            continue

        parts = []
        scores = []

        for item in results:
            if len(item) < 3:
                continue
            text = clean_plate_text(item[1])
            if text:
                parts.append(text)
                scores.append(float(item[2]))

        if not parts:
            continue

        text = " ".join(parts)
        confidence = float(np.mean(scores))

        if confidence > best_conf:
            best_text = text
            best_conf = confidence

    return best_text, round(best_conf, 3)


def analyze_plate(models, reader, image, vehicle_crop, vehicle_box, threshold):
    """
    Analyze a plate for EVERY detected vehicle, not only violations.
    """
    crop, accepted_conf, candidate_conf, source = detect_plate_multiview(
        models["plate"],
        image,
        vehicle_crop,
        vehicle_box,
        threshold,
    )

    # Model 3's plate class can provide an additional motorcycle plate source.
    # This is handled separately in run_pipeline because Model 3 crop detections
    # are already available there.

    if crop is None:
        if candidate_conf > 0:
            return {
                "plate_text": "LOW CONFIDENCE",
                "plate_model_conf": candidate_conf,
                "ocr_conf": 0.0,
                "plate_source": source,
                "plate_crop_bgr": None,
            }
        return {
            "plate_text": "NOT DETECTED",
            "plate_model_conf": 0.0,
            "ocr_conf": 0.0,
            "plate_source": None,
            "plate_crop_bgr": None,
        }

    text, ocr_conf = ocr_plate(reader, crop)

    return {
        "plate_text": text if text else "UNREADABLE",
        "plate_model_conf": accepted_conf,
        "ocr_conf": ocr_conf,
        "plate_source": source,
        "plate_crop_bgr": crop,
    }


def analyze_seatbelt(model, car_crop, image, car_region, threshold):
    views = []
    if car_crop is not None and car_crop.size:
        h, w = car_crop.shape[:2]
        views.append(car_crop)
        cabin = car_crop[
            int(h * 0.05):int(h * 0.70),
            int(w * 0.05):int(w * 0.95),
        ]
        if cabin.size:
            views.append(cabin)

        center = car_crop[
            int(h * 0.15):int(h * 0.85),
            int(w * 0.10):int(w * 0.90),
        ]
        if center.size:
            views.append(center)

    local = []
    for view in views:
        local.extend(
            run_model(
                model,
                view,
                SEATBELT_INTERNAL_CONF,
                imgsz=SEATBELT_IMGSZ,
            )
        )

    status, best = decide_status(
        local,
        [],
        car_region,
        SEATBELT_PRESENT,
        SEATBELT_ABSENT,
        threshold,
    )

    return status, best


def analyze_helmet(
    model,
    motorcycle_crop,
    image,
    motorcycle_region,
    full_model3_dets,
    threshold,
):
    local = run_model(
        model,
        motorcycle_crop,
        HELMET_INTERNAL_CONF,
        imgsz=HELMET_IMGSZ,
    )

    status, best = decide_status(
        local,
        full_model3_dets,
        motorcycle_region,
        HELMET_PRESENT,
        HELMET_ABSENT,
        threshold,
    )

    return status, best, local


# ============================================================================
# PIPELINE
# ============================================================================

def run_pipeline(
    image,
    models,
    reader,
    conf,
    moto_ext_pct,
    log_cb,
):
    """
    Complete vehicle-by-vehicle pipeline.

    Every discovered vehicle receives:
      - vehicle type + confidence
      - helmet OR seatbelt analysis
      - license-plate analysis
      - OCR result when a plate is detected

    Violations are derived from the vehicle records. There is no shortcut
    that treats a missing detector result as a violation.
    """
    cars, motos, model3_full = discover_vehicles(
        image,
        models,
        conf["vehicle"],
        log_cb,
    )

    records = []
    annotation = []

    # ------------------------------------------------------------------
    # Motorcycles
    # ------------------------------------------------------------------
    for index, moto in enumerate(motos, start=1):
        log_cb(
            f"Motorcycle {index}/{len(motos)} → helmet analysis…",
            35,
        )

        region = extend_moto_box(
            moto["box"],
            image.shape,
            top_pct=moto_ext_pct,
        )
        crop = safe_crop(image, *region)

        if crop.size == 0:
            helmet_status = "uncertain"
            helmet_det = None
            local_helmet = []
        else:
            helmet_status, helmet_det, local_helmet = analyze_helmet(
                models["helmet"],
                crop,
                image,
                region,
                model3_full,
                conf["helmet"],
            )

        if helmet_det:
            log_cb(
                f"  Helmet → {helmet_det['class']}="
                f"{helmet_det['conf']:.3f}",
                40,
            )
        else:
            log_cb("  Helmet → no accepted status", 40)

        # Plate detection for EVERY motorcycle.
        plate = analyze_plate(
            models,
            reader,
            image,
            crop,
            region,
            conf["plate"],
        )

        # Also use Model 3's LisencePlate result from the motorcycle crop.
        model3_plates = [
            d for d in local_helmet
            if d["class"] == PLATE_CLASS
        ]
        if model3_plates:
            best3 = max(model3_plates, key=lambda d: d["conf"])
            crop3 = safe_crop(crop, *best3["box"])
            if (
                crop3.size
                and best3["conf"] >= conf["plate"]
                and best3["conf"] > plate["plate_model_conf"]
            ):
                text3, ocr3 = ocr_plate(reader, crop3)
                plate = {
                    "plate_text": text3 if text3 else "UNREADABLE",
                    "plate_model_conf": best3["conf"],
                    "ocr_conf": ocr3,
                    "plate_source": "model3",
                    "plate_crop_bgr": crop3,
                }

        if helmet_status == "violation":
            status_text = "❌ No Helmet"
            violation = "No Helmet"
        elif helmet_status == "compliant":
            status_text = "✅ Helmet Present"
            violation = None
        else:
            status_text = "❓ Helmet Uncertain"
            violation = None

        record = {
            "index": len(records) + 1,
            "type": "Motorcycle",
            "source": moto.get("source", "model1"),
            "veh_conf": moto["conf"],
            "box": moto["box"],
            "status": status_text,
            "status_conf": helmet_det["conf"] if helmet_det else 0.0,
            "violation": violation,
            **plate,
            "vehicle_crop_bgr": crop,
        }
        records.append(record)

        annotation.append({
            "class": (
                "NO HELMET"
                if violation
                else "HELMET OK"
                if helmet_status == "compliant"
                else "UNCERTAIN"
            ),
            "conf": (
                helmet_det["conf"]
                if helmet_det
                else moto["conf"]
            ),
            "box": region,
        })

    # ------------------------------------------------------------------
    # Cars
    # ------------------------------------------------------------------
    for index, car in enumerate(cars, start=1):
        log_cb(
            f"Car {index}/{len(cars)} → seatbelt analysis…",
            55,
        )

        region = extend_car_box(
            car["box"],
            image.shape,
        )
        crop = safe_crop(image, *region)

        if crop.size == 0:
            seatbelt_status = "uncertain"
            seatbelt_det = None
        else:
            seatbelt_status, seatbelt_det = analyze_seatbelt(
                models["seatbelt"],
                crop,
                image,
                region,
                conf["seatbelt"],
            )

        if seatbelt_det:
            log_cb(
                f"  Seatbelt → {seatbelt_det['class']}="
                f"{seatbelt_det['conf']:.3f}",
                60,
            )
        else:
            log_cb("  Seatbelt → no accepted status", 60)

        # Plate detection for EVERY car.
        plate = analyze_plate(
            models,
            reader,
            image,
            crop,
            region,
            conf["plate"],
        )

        if seatbelt_status == "violation":
            status_text = "❌ No Seatbelt"
            violation = "No Seatbelt"
        elif seatbelt_status == "compliant":
            status_text = "✅ Seatbelt Present"
            violation = None
        else:
            status_text = "❓ Seatbelt Uncertain"
            violation = None

        record = {
            "index": len(records) + 1,
            "type": "Car",
            "source": car.get("source", "model1"),
            "veh_conf": car["conf"],
            "box": car["box"],
            "status": status_text,
            "status_conf": seatbelt_det["conf"] if seatbelt_det else 0.0,
            "violation": violation,
            **plate,
            "vehicle_crop_bgr": crop,
        }
        records.append(record)

        annotation.append({
            "class": (
                "NO SEATBELT"
                if violation
                else "SEATBELT OK"
                if seatbelt_status == "compliant"
                else "UNCERTAIN"
            ),
            "conf": (
                seatbelt_det["conf"]
                if seatbelt_det
                else car["conf"]
            ),
            "box": region,
        })

    violations = [r for r in records if r["violation"]]
    compliant = [
        r for r in records
        if r["violation"] is None
        and (
            "Present" in r["status"]
        )
    ]
    uncertain = [
        r for r in records
        if r["violation"] is None
        and "Uncertain" in r["status"]
    ]

    annotated = draw_boxes(image, annotation)

    log_cb(
        f"Analysis complete → {len(records)} vehicle(s), "
        f"{len(violations)} violation(s).",
        100,
    )

    return records, violations, compliant, uncertain, annotated


# ============================================================================
# ANNOTATION / MODEL LOADING
# ============================================================================

def draw_boxes(image, detections):
    out = image.copy()
    h, w = out.shape[:2]

    colors = {
        "NO HELMET": (0, 60, 255),
        "NO SEATBELT": (0, 60, 255),
        "HELMET OK": (0, 200, 80),
        "SEATBELT OK": (0, 200, 80),
        "UNCERTAIN": (0, 165, 255),
    }

    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
        y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))

        if x2 <= x1 or y2 <= y1:
            continue

        color = colors.get(d["class"], (180, 180, 180))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)

        label = f"{d['class']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            1,
        )

        if y1 >= th + 10:
            by1, by2 = y1 - th - 10, y1
            ty = y1 - 5
        else:
            by1, by2 = y1, min(h - 1, y1 + th + 10)
            ty = min(h - 5, y1 + th + 5)

        bx2 = min(w - 1, x1 + tw + 8)
        cv2.rectangle(out, (x1, by1), (bx2, by2), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 4, ty),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return out


def validate_models(models):
    expected = {
        "vehicle": {"car", "motorcycle"},
        "seatbelt": {"Seatbelt", "NoSeatbelt"},
        "helmet": {
            "LisencePlate",
            "Motorcycle",
            "WithHelmet",
            "WithoutHelmet",
        },
        "plate": {"LisencePlate"},
    }

    errors = []
    for key, required in expected.items():
        names = models[key].names
        actual = set(names.values()) if isinstance(names, dict) else set(names)
        missing = required - actual
        if missing:
            errors.append(
                f"{key}: missing {sorted(missing)}; found {sorted(actual)}"
            )

    if errors:
        raise RuntimeError(
            "Model/application class mismatch.\n" + "\n".join(errors)
        )


@st.cache_resource(show_spinner=False)
def load_models():
    from ultralytics import YOLO

    paths = {
        "vehicle": BASE_DIR / "model1_vehicle_detection.pt",
        "seatbelt": BASE_DIR / "model2_seatbelt.pt",
        "helmet": BASE_DIR / "model3_helmet.pt",
        "plate": BASE_DIR / "model4_license_plate.pt",
    }

    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s):\n" + "\n".join(missing)
        )

    models = {key: YOLO(str(path)) for key, path in paths.items()}
    validate_models(models)
    return models


@st.cache_resource(show_spinner=False)
def load_ocr():
    import easyocr
    return easyocr.Reader(["en"], gpu=False)


def pil_image(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def badge_class(confidence):
    if confidence >= 0.65:
        return "b-grn"
    if confidence >= 0.40:
        return "b-acc"
    return "b-red"


# ============================================================================
# UI
# ============================================================================

with st.sidebar:
    st.markdown(
        '<div class="hero-title" style="font-size:1.3rem">⚙ CONFIG</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="mono">DECISION THRESHOLDS</div>',
        unsafe_allow_html=True,
    )

    vehicle_conf = st.slider(
        "Vehicle (Model 1)",
        0.20, 0.90, 0.40, 0.05,
        help="Minimum accepted confidence for Model 1 vehicle detections.",
    )

    helmet_conf = st.slider(
        "Helmet (Model 3)",
        0.10, 0.90, 0.25, 0.05,
        help="Minimum accepted WithHelmet/WithoutHelmet confidence.",
    )

    seatbelt_conf = st.slider(
        "Seatbelt (Model 2)",
        0.10, 0.90, 0.25, 0.05,
        help="Minimum accepted Seatbelt/NoSeatbelt confidence.",
    )

    plate_conf = st.slider(
        "Plate (Model 4)",
        0.10, 0.90, 0.25, 0.05,
        help="Minimum accepted LisencePlate confidence.",
    )

    moto_ext = st.slider(
        "Motorcycle rider extension (%)",
        60, 180, 100, 10,
        help="Extra area above the motorcycle box for rider/helmet analysis.",
    )

    st.markdown("---")
    st.markdown(
        '<div class="mono">EXISTING CHECKPOINT CLASSES</div>',
        unsafe_allow_html=True,
    )

    for label, classes in [
        ("Model 1", "car · motorcycle"),
        ("Model 2", "Seatbelt · NoSeatbelt"),
        ("Model 3", "LisencePlate · Motorcycle · WithHelmet · WithoutHelmet"),
        ("Model 4", "LisencePlate"),
    ]:
        st.markdown(
            f'<div class="card" style="padding:8px 10px">'
            f'<div class="mono" style="color:#e6edf3">{label}</div>'
            f'<div class="mono" style="font-size:.55rem">{classes}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

conf = {
    "vehicle": vehicle_conf,
    "helmet": helmet_conf,
    "seatbelt": seatbelt_conf,
    "plate": plate_conf,
}

st.markdown(
    """
<div class="hero">
  <div class="hero-title">🚦 TrafficGuard AI</div>
  <div class="hero-sub">MULTI-STAGE TRAFFIC VIOLATION ANALYSIS · EXISTING WEIGHTS · NO RETRAINING</div>
  <div class="pips">
    <span class="pip">MODEL 1 · VEHICLE</span>
    <span class="pip">MODEL 3 · HELMET + MOTORCYCLE</span>
    <span class="pip">MODEL 2 · SEATBELT</span>
    <span class="pip">MODEL 4 · LICENSE PLATE</span>
    <span class="pip">EASYOCR · OCR</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="slabel">📤 Upload Traffic Image</div>',
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Traffic image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded is None:
    st.info("Upload a traffic image to begin analysis.")
    st.stop()

if uploaded.size > MAX_FILE_SIZE_MB * 1024 * 1024:
    st.error(
        f"Image exceeds the {MAX_FILE_SIZE_MB} MB upload limit."
    )
    st.stop()

raw = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
image_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)

if image_bgr is None:
    st.error("The uploaded file could not be decoded as an image.")
    st.stop()

h, w = image_bgr.shape[:2]

left, right = st.columns([1.7, 1])
with left:
    st.markdown(
        '<div class="slabel">🖼 Input Image</div>',
        unsafe_allow_html=True,
    )
    st.image(pil_image(image_bgr), use_container_width=True)

with right:
    st.markdown(
        '<div class="slabel">📋 Image Details</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
<div class="mono">
FILE → {uploaded.name}<br>
RESOLUTION → {w} × {h}px<br>
SIZE → {uploaded.size / 1024:.1f} KB
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    run_button = st.button("▶ RUN ANALYSIS")

if not run_button:
    st.stop()

progress = st.progress(0)
status_box = st.empty()
logs = []


def log_cb(message, percent):
    logs.append(message)
    html = "".join(
        f'<div style="padding:2px 0">› {line}</div>'
        for line in logs[-8:]
    )
    status_box.markdown(
        f'<div class="status">{html}</div>',
        unsafe_allow_html=True,
    )
    progress.progress(max(0, min(100, percent)))


try:
    log_cb("Loading existing YOLO weights…", 2)
    models = load_models()

    log_cb("Loading EasyOCR…", 5)
    reader = load_ocr()

    start = time.time()

    records, violations, compliant, uncertain, annotated = run_pipeline(
        image_bgr,
        models,
        reader,
        conf,
        moto_ext,
        log_cb,
    )

    elapsed = round(time.time() - start, 2)

except Exception as exc:
    progress.empty()
    status_box.empty()
    st.error(f"Analysis failed: {exc}")
    st.exception(exc)
    st.stop()

progress.empty()
status_box.empty()

# ============================================================================
# RESULTS
# ============================================================================

st.markdown("---")
st.markdown(
    '<div class="slabel">📊 Analysis Summary</div>',
    unsafe_allow_html=True,
)

no_helmet = sum(
    1 for r in violations if r["violation"] == "No Helmet"
)
no_seatbelt = sum(
    1 for r in violations if r["violation"] == "No Seatbelt"
)

st.markdown(
    f"""
<div class="mrow">
  <div class="mcard gold"><div class="mnum">{len(records)}</div><div class="mlbl">VEHICLES DETECTED</div></div>
  <div class="mcard red"><div class="mnum">{len(violations)}</div><div class="mlbl">VIOLATIONS FOUND</div></div>
  <div class="mcard green"><div class="mnum">{len(compliant)}</div><div class="mlbl">COMPLIANT</div></div>
  <div class="mcard gold"><div class="mnum">{len(uncertain)}</div><div class="mlbl">UNCERTAIN</div></div>
  <div class="mcard blue"><div class="mnum">{no_helmet}</div><div class="mlbl">NO HELMET</div></div>
  <div class="mcard red"><div class="mnum">{no_seatbelt}</div><div class="mlbl">NO SEATBELT</div></div>
  <div class="mcard gold"><div class="mnum">{elapsed}s</div><div class="mlbl">PIPELINE TIME</div></div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="slabel">🖼 Annotated Detection Result</div>',
    unsafe_allow_html=True,
)
st.image(pil_image(annotated), use_container_width=True)

# ============================================================================
# PER-VEHICLE ANALYSIS
# ============================================================================

st.markdown(
    '<div class="slabel">🔎 Vehicle-by-Vehicle Analysis</div>',
    unsafe_allow_html=True,
)

if not records:
    st.warning(
        "No supported vehicle was accepted by Model 1 or the motorcycle "
        "fallback. The application does not invent vehicle detections."
    )

for r in records:
    icon = "🏍️" if r["type"] == "Motorcycle" else "🚗"
    status = r["status"]
    border_class = (
        "violation" if r["violation"]
        else "compliant" if "Present" in status
        else "uncertain"
    )

    plate = r["plate_text"]
    plate_conf = r["plate_model_conf"]
    ocr_conf = r["ocr_conf"]

    st.markdown(
        f"""
<div class="card {border_class}">
  <div class="card-title">
    {icon} VEHICLE #{r['index']} · {r['type'].upper()}
    <span class="badge {badge_class(r['veh_conf'])}">VEH {r['veh_conf']:.3f}</span>
    <span class="badge {badge_class(r['status_conf'])}">STATUS {r['status_conf']:.3f}</span>
  </div>
  <div class="mono" style="margin-top:8px">
    STATUS → <span style="color:#e6edf3">{status}</span><br>
    LICENSE PLATE → <span style="color:#f0a500">{plate}</span><br>
    PLATE MODEL CONF → {plate_conf:.3f} &nbsp;·&nbsp;
    OCR CONF → {ocr_conf:.3f} &nbsp;·&nbsp;
    PLATE SOURCE → {r.get('plate_source') or 'none'}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.caption(
            f"Vehicle crop · {r['type']} · source: {r['source']}"
        )
        if r["vehicle_crop_bgr"] is not None and r["vehicle_crop_bgr"].size:
            st.image(
                pil_image(r["vehicle_crop_bgr"]),
                use_container_width=True,
            )
    with c2:
        st.caption("License plate crop")
        if r["plate_crop_bgr"] is not None and r["plate_crop_bgr"].size:
            st.image(
                pil_image(r["plate_crop_bgr"]),
                use_container_width=True,
            )
        else:
            st.caption(
                "No accepted license-plate crop. "
                "This is different from OCR failure."
            )

# ============================================================================
# VIOLATION RECORDS
# ============================================================================

st.markdown(
    '<div class="slabel">🚨 Violation Records</div>',
    unsafe_allow_html=True,
)

if not violations:
    st.markdown(
        '<div class="card compliant"><div class="card-title grntxt">'
        '✅ No accepted violations detected.</div>'
        '<div class="mono" style="margin-top:5px">'
        'Vehicles with insufficient helmet/seatbelt evidence remain marked '
        'Uncertain rather than being treated as compliant violations.</div></div>',
        unsafe_allow_html=True,
    )
else:
    for v in violations:
        icon = "🏍️" if v["type"] == "Motorcycle" else "🚗"
        st.markdown(
            f"""
<div class="card violation">
  <div class="card-title redtxt">
    {icon} VEHICLE #{v['index']} — {v['violation'].upper()}
    <span class="badge {badge_class(v['status_conf'])}">STATUS {v['status_conf']:.3f}</span>
    <span class="badge {badge_class(v['veh_conf'])}">VEH {v['veh_conf']:.3f}</span>
  </div>
  <div class="mono" style="margin-top:7px">
    LICENSE PLATE → <span style="color:#f0a500">{v['plate_text']}</span><br>
    PLATE MODEL CONF → {v['plate_model_conf']:.3f}
    &nbsp;·&nbsp; OCR CONF → {v['ocr_conf']:.3f}
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

# ============================================================================
# REPORT
# ============================================================================

st.markdown(
    '<div class="slabel">📄 Download Report</div>',
    unsafe_allow_html=True,
)

report = [
    "TRAFFICGUARD AI — VEHICLE ANALYSIS REPORT",
    "=" * 65,
    f"Image: {uploaded.name}",
    f"Resolution: {w} x {h}",
    f"Pipeline time: {elapsed} s",
    "",
    f"Vehicles detected: {len(records)}",
    f"Violations: {len(violations)}",
    f"Compliant: {len(compliant)}",
    f"Uncertain: {len(uncertain)}",
    "",
]

for r in records:
    report.extend([
        "-" * 65,
        f"Vehicle #{r['index']}: {r['type']}",
        f"Detection confidence: {r['veh_conf']:.3f}",
        f"Status: {r['status']}",
        f"Status confidence: {r['status_conf']:.3f}",
        f"Violation: {r['violation'] or 'None'}",
        f"License plate: {r['plate_text']}",
        f"Plate model confidence: {r['plate_model_conf']:.3f}",
        f"OCR confidence: {r['ocr_conf']:.3f}",
        f"Plate source: {r.get('plate_source') or 'none'}",
    ])

safe_name = re.sub(
    r"[^A-Za-z0-9_-]+",
    "_",
    Path(uploaded.name).stem,
)

st.download_button(
    "⬇ Download Vehicle Analysis Report (.txt)",
    data="\n".join(report),
    file_name=f"traffic_report_{safe_name}.txt",
    mime="text/plain",
)
