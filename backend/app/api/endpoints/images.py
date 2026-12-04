import io
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from app.services.image_service import validate_image_file, preprocess_image

router = APIRouter()

@router.post("/validate")
async def validate_image(file: UploadFile = File(...)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    
    result = validate_image_file(file_bytes, file.filename or "unknown")
    
    return {
        "is_valid": result.is_valid,
        "filename": file.filename,
        "format": result.format,
        "dimensions": list(result.dimensions),
        "file_size_bytes": result.file_size,
        "quality_score": result.quality_score,
        "ocular_roi_detected": result.ocular_roi_detected,
        "detection_mode": result.detection_mode,
        "eye_boxes": result.eye_boxes,
        "annotated_preview": result.annotated_preview,
        "errors": result.errors,
        "warnings": result.warnings,
    }


@router.post("/detect-roi")
async def detect_image_roi(file: UploadFile = File(...)):
    from app.services.eye_detector import detect_ocular_regions
    import numpy as np
    import cv2

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    nparr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    roi = detect_ocular_regions(img_bgr)
    roi.pop("ocular_roi_bgr", None)
    return roi

@router.post("/preprocess")
async def preprocess_uploaded_image(
    file: UploadFile = File(...),
    target_size: int = Query(224, ge=32, le=512)
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    
    validation = validate_image_file(file_bytes, file.filename or "unknown")
    if not validation.is_valid:
        raise HTTPException(status_code=400, detail=f"Invalid image: {'; '.join(validation.errors)}")
    
    result = preprocess_image(file_bytes, target_size)
    return result
