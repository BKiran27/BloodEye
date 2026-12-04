"""
Ocular & Facial Biometric ROI Detector (Adapted from face-detection-system)
==========================================================================
Detects faces, eyes (Haar Cascades), circular retinal fundus apertures,
and anterior iris/sclera regions. Provides auto-cropped ocular ROIs and
HUD-annotated previews with cyan corner accents.
"""

import io
import base64
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np


_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
_EYE_CASCADE: Optional[cv2.CascadeClassifier] = None
_GLASSES_EYE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier, cv2.CascadeClassifier]:
    global _FACE_CASCADE, _EYE_CASCADE, _GLASSES_EYE_CASCADE
    base = cv2.data.haarcascades
    if _FACE_CASCADE is None:
        _FACE_CASCADE = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
    if _EYE_CASCADE is None:
        _EYE_CASCADE = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
    if _GLASSES_EYE_CASCADE is None:
        _GLASSES_EYE_CASCADE = cv2.CascadeClassifier(base + "haarcascade_eye_tree_eyeglasses.xml")
    return _FACE_CASCADE, _EYE_CASCADE, _GLASSES_EYE_CASCADE


def _detect_circular_fundus(img_bgr: np.ndarray) -> Optional[Tuple[int, int, int]]:
    """Checks if the image resembles a circular retinal fundus scan against dark border."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    corners = [
        float(np.mean(gray[:16, :16])),
        float(np.mean(gray[:16, -16:])),
        float(np.mean(gray[-16:, :16])),
        float(np.mean(gray[-16:, -16:])),
    ]
    center_patch = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_mean = float(np.mean(center_patch))
    corner_mean = float(np.mean(corners))

    # Redness dominance characteristic of retinal fundus photography
    b, g, r = cv2.split(img_bgr)
    red_dominance = float(np.mean(r)) - float(np.mean(b))

    if (corner_mean < 45 and center_mean > corner_mean + 20) or red_dominance > 35:
        radius = int(min(h, w) * 0.42)
        return (w // 2, h // 2, radius)
    return None


def _draw_hud_box(
    canvas: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int] = (212, 182, 6),
    accent: Tuple[int, int, int] = (255, 255, 0),
) -> None:
    """Draws corner-accented HUD bounding box inspired by face-detection-system."""
    x, y, w, h = box
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1)
    c = max(6, min(w, h) // 4)
    # 4 corner brackets
    cv2.line(canvas, (x, y), (x + c, y), accent, 2)
    cv2.line(canvas, (x, y), (x, y + c), accent, 2)
    cv2.line(canvas, (x + w, y), (x + w - c, y), accent, 2)
    cv2.line(canvas, (x + w, y), (x + w, y + c), accent, 2)
    cv2.line(canvas, (x, y + h), (x + c, y + h), accent, 2)
    cv2.line(canvas, (x, y + h), (x, y + h - c), accent, 2)
    cv2.line(canvas, (x + w, y + h), (x + w - c, y + h), accent, 2)
    cv2.line(canvas, (x + w, y + h), (x + w, y + h - c), accent, 2)

    cv2.putText(
        canvas,
        label,
        (x, max(14, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        accent,
        1,
        cv2.LINE_AA,
    )


def detect_ocular_regions(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Locates face and ocular regions using Haar Cascades, falls back to
    anterior iris/sclera contour or circular retinal fundus localization.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    eq_gray = cv2.equalizeHist(gray)

    face_cascade, eye_cascade, glasses_cascade = _get_cascades()
    annotated = img_bgr.copy()

    face_boxes: List[List[int]] = []
    eye_boxes: List[List[int]] = []

    if not face_cascade.empty():
        faces = face_cascade.detectMultiScale(
            eq_gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)
        )
        for (fx, fy, fw, fh) in faces:
            face_boxes.append([int(fx), int(fy), int(fw), int(fh)])
            _draw_hud_box(annotated, (int(fx), int(fy), int(fw), int(fh)), "FACE ROI", (180, 120, 40))

            # Search upper 60% of face for eyes
            roi_gray = eq_gray[fy : fy + int(fh * 0.65), fx : fx + fw]
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.08, minNeighbors=4, minSize=(18, 18))
            if len(eyes) == 0 and not glasses_cascade.empty():
                eyes = glasses_cascade.detectMultiScale(roi_gray, scaleFactor=1.08, minNeighbors=3, minSize=(18, 18))

            for idx, (ex, ey, ew, eh) in enumerate(eyes[:2]):
                abs_box = [int(fx + ex), int(fy + ey), int(ew), int(eh)]
                eye_boxes.append(abs_box)
                _draw_hud_box(annotated, tuple(abs_box), f"EYE #{idx + 1}", (0, 220, 140), (255, 255, 0))

    # If no face detected, check directly for close-up eyes via eye cascade
    if not eye_boxes and not eye_cascade.empty():
        direct_eyes = eye_cascade.detectMultiScale(eq_gray, scaleFactor=1.08, minNeighbors=4, minSize=(24, 24))
        for idx, (ex, ey, ew, eh) in enumerate(direct_eyes[:2]):
            abs_box = [int(ex), int(ey), int(ew), int(eh)]
            eye_boxes.append(abs_box)
            _draw_hud_box(annotated, tuple(abs_box), f"OCULAR #{idx + 1}", (0, 220, 140), (255, 255, 0))

    fundus_circle = _detect_circular_fundus(img_bgr)
    detection_mode = "unverified"
    ocular_roi_bgr = img_bgr
    roi_confidence = 0.42

    if eye_boxes:
        detection_mode = "anterior_ocular_haar"
        roi_confidence = 0.96
        # Pick largest detected eye crop with slight padding
        ex, ey, ew, eh = max(eye_boxes, key=lambda b: b[2] * b[3])
        pad_x = int(ew * 0.15)
        pad_y = int(eh * 0.15)
        x1 = max(0, ex - pad_x)
        y1 = max(0, ey - pad_y)
        x2 = min(w, ex + ew + pad_x)
        y2 = min(h, ey + eh + pad_y)
        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            ocular_roi_bgr = img_bgr[y1:y2, x1:x2]
    elif fundus_circle is not None:
        detection_mode = "retinal_fundus_aperture"
        roi_confidence = 0.94
        cx, cy, rad = fundus_circle
        cv2.circle(annotated, (cx, cy), rad, (255, 255, 0), 2)
        cv2.putText(annotated, "FUNDUS APERTURE", (max(10, cx - rad), max(20, cy - rad - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    else:
        # Check for close-up sclera / iris radial contrast in central zone
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, min(h, w) // 3),
            param1=60,
            param2=28,
            minRadius=max(12, min(h, w) // 10),
            maxRadius=max(24, min(h, w) // 2),
        )
        if circles is not None and len(circles[0]) > 0:
            ix, iy, ir = [int(round(v)) for v in circles[0][0]]
            detection_mode = "iris_hough_lock"
            roi_confidence = 0.89
            cv2.circle(annotated, (ix, iy), ir, (255, 255, 0), 2)
            _draw_hud_box(
                annotated,
                (max(0, ix - ir), max(0, iy - ir), min(w, ir * 2), min(h, ir * 2)),
                "IRIS LOCK",
                (0, 220, 140),
            )

    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    annotated_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"

    return {
        "ocular_roi_detected": detection_mode != "unverified",
        "detection_mode": detection_mode,
        "roi_confidence": roi_confidence,
        "face_count": len(face_boxes),
        "eye_count": len(eye_boxes),
        "face_boxes": face_boxes,
        "eye_boxes": eye_boxes,
        "annotated_preview": annotated_b64,
        "ocular_roi_bgr": ocular_roi_bgr,
    }
