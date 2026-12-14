"""
Cloud Smart Attendance Server (FastAPI + OpenCV YuNet/SFace + Supabase)

Works out-of-the-box on Hugging Face Spaces (free Docker Space, port 7860)
and locally for testing.

Environment variables (for Supabase):
  SUPABASE_URL    e.g. https://xxxx.supabase.co
  SUPABASE_KEY    Supabase service_role or anon key (with RLS policy configured)
  SUPABASE_BUCKET Storage bucket name (default: student-photos)
  MATCH_THRESHOLD SFace cosine threshold (default: 0.363)
  LOG_COOLDOWN    Seconds between duplicate logs per student (default: 30)
"""

import os
import struct
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))
if not os.path.exists(MODELS_DIR) and os.path.exists(os.path.join(BASE_DIR, "..", "models")):
    MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
SUPABASE_BUCKET = os.environ.get("SUPABASE_BUCKET", "student-photos")
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.363"))
LOG_COOLDOWN = float(os.environ.get("LOG_COOLDOWN", "30"))

LOCAL_PIC_DIR = os.path.join(BASE_DIR, "..", "pic")

app = FastAPI(title="Smart Attendance Cloud Server")


def ensure_models() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    if not os.path.exists(YUNET_PATH):
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    if not os.path.exists(SFACE_PATH):
        urllib.request.urlretrieve(SFACE_URL, SFACE_PATH)


def sb_headers(content_type: str | None = "application/json") -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
    }
    if content_type:
        headers["Content-Type"] = content_type
    return headers


class AttendanceEngine:
    def __init__(self) -> None:
        ensure_models()
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 240), 0.6, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        self.gallery: list[dict[str, Any]] = []
        self.last_logged: dict[str, float] = {}
        self.recent_memory_logs: list[dict[str, Any]] = []
        self.latest_result: dict[str, Any] = {
            "name": "Waiting...",
            "matched": False,
            "liveness": False,
            "spoof": False,
            "spoof_reason": "",
            "confidence": 0.0,
            "ts": "",
        }
        self.prev_ambient: dict[str, Any] | None = None
        self.source_mode = "uninitialized"
        self.reload_gallery()

    def _extract_feature(self, img_bgr: np.ndarray) -> np.ndarray | None:
        h, w = img_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img_bgr)
        if faces is None or len(faces) == 0:
            return None
        aligned = self.recognizer.alignCrop(img_bgr, faces[0])
        return self.recognizer.feature(aligned)

    def _add_from_bytes(self, name: str, raw: bytes, student_id: Any = None) -> bool:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        feat = self._extract_feature(img)
        if feat is None:
            return False
        self.gallery.append({"name": name, "student_id": student_id, "feature": feat})
        return True

    def _load_from_supabase(self) -> int:
        loaded = 0
        # 1. Load rows from `students` table if present
        try:
            r = requests.get(
                f"{SUPABASE_URL}/rest/v1/students?select=id,name,photo_path",
                headers=sb_headers(),
                timeout=10,
            )
            if r.status_code == 200:
                for row in r.json():
                    photo_path = (row.get("photo_path") or "").lstrip("/")
                    if not photo_path:
                        continue
                    img_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{photo_path}"
                    ir = requests.get(img_url, headers=sb_headers(None), timeout=10)
                    if ir.status_code == 200 and self._add_from_bytes(row["name"], ir.content, row.get("id")):
                        loaded += 1
        except Exception as exc:
            print("Supabase students table load warning:", exc)

        # 2. Also scan Storage bucket folders (`<StudentName>/<file.jpg>`)
        try:
            list_url = f"{SUPABASE_URL}/storage/v1/object/list/{SUPABASE_BUCKET}"
            r = requests.post(list_url, headers=sb_headers(), json={"prefix": "", "limit": 200}, timeout=10)
            if r.status_code == 200:
                for item in r.json():
                    item_name = item.get("name", "")
                    if not item_name:
                        continue
                    # Folders in Supabase storage list have id == None
                    if item.get("id") is None:
                        sub = requests.post(
                            list_url,
                            headers=sb_headers(),
                            json={"prefix": f"{item_name}/", "limit": 50},
                            timeout=10,
                        )
                        if sub.status_code == 200:
                            for fobj in sub.json():
                                fname = fobj.get("name", "")
                                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                                    continue
                                img_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{item_name}/{fname}"
                                ir = requests.get(img_url, headers=sb_headers(None), timeout=10)
                                if ir.status_code == 200 and self._add_from_bytes(item_name, ir.content):
                                    loaded += 1
        except Exception as exc:
            print("Supabase storage bucket scan warning:", exc)

        return loaded

    def _load_from_local_pic(self) -> int:
        loaded = 0
        if not os.path.isdir(LOCAL_PIC_DIR):
            return 0
        for entry in sorted(os.listdir(LOCAL_PIC_DIR)):
            full = os.path.join(LOCAL_PIC_DIR, entry)
            if os.path.isdir(full):
                for fname in sorted(os.listdir(full)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        with open(os.path.join(full, fname), "rb") as f:
                            if self._add_from_bytes(entry, f.read()):
                                loaded += 1
            elif entry.lower().endswith((".jpg", ".jpeg", ".png")):
                student_name = os.path.splitext(entry)[0]
                with open(full, "rb") as f:
                    if self._add_from_bytes(student_name, f.read()):
                        loaded += 1
        return loaded

    def reload_gallery(self) -> int:
        self.gallery.clear()
        if SUPABASE_URL and SUPABASE_KEY:
            count = self._load_from_supabase()
            self.source_mode = "supabase"
            if count == 0 and os.path.isdir(LOCAL_PIC_DIR):
                count = self._load_from_local_pic()
                self.source_mode = "supabase+local_fallback"
            return count
        self.source_mode = "local_pic"
        return self._load_from_local_pic()

    def _write_attendance(self, name: str, student_id: Any, score: float) -> bool:
        now = time.time()
        if now - self.last_logged.get(name, 0.0) < LOG_COOLDOWN:
            return False
        self.last_logged[name] = now
        ts_iso = datetime.now(timezone.utc).isoformat()

        entry = {"name": name, "confidence": round(score, 3), "marked_at": ts_iso}
        self.recent_memory_logs.insert(0, entry)
        del self.recent_memory_logs[50:]

        if SUPABASE_URL and SUPABASE_KEY:
            payload: dict[str, Any] = {
                "name": name,
                "confidence": round(score, 3),
                "marked_at": ts_iso,
            }
            if student_id is not None:
                payload["student_id"] = student_id
            try:
                requests.post(
                    f"{SUPABASE_URL}/rest/v1/attendance",
                    headers={**sb_headers(), "Prefer": "return=minimal"},
                    json=payload,
                    timeout=6,
                )
            except Exception as exc:
                print("Supabase attendance insert error:", exc)
        return True

    def _face_quality_metrics(self, img: np.ndarray, face: np.ndarray) -> dict[str, float]:
        h, w = img.shape[:2]
        x, y, bw, bh = [int(v) for v in face[:4]]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        roi = img[y0:y1, x0:x1]
        if roi.size == 0:
            return {"luma": 0.0, "glare": 1.0, "lap": 0.0}
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        glare = float(np.mean((hsv[:, :, 2] > 250) & (hsv[:, :, 1] < 18)))
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        luma = float(np.mean(gray))
        return {"luma": luma, "glare": glare, "lap": lap}

    def _match_feature(self, feat: np.ndarray) -> tuple[str, Any, float]:
        best_name = "Unknown"
        best_id = None
        best_score = -1.0
        for ref in self.gallery:
            score = float(self.recognizer.match(feat, ref["feature"], cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_score:
                best_score = score
                if score >= MATCH_THRESHOLD:
                    best_name = ref["name"]
                    best_id = ref["student_id"]
        return best_name, best_id, best_score

    def _pose_signature(self, face: np.ndarray) -> tuple[float, float, float]:
        rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy = [float(v) for v in face[4:14]]
        ed = max(1.0, float(np.hypot(lx - rx, ly - ry)))
        return (
            (nx - 0.5 * (rx + lx)) / ed,
            (ny - 0.5 * (ry + ly)) / ed,
            float(np.hypot(lmx - rmx, lmy - rmy)) / ed,
        )

    def recognize_jpeg(self, jpeg_bytes: bytes, log: bool = True) -> dict[str, Any]:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "invalid_image", "detected": False, "matched": False, "liveness": False, "name": "Invalid"}

        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None or len(faces) == 0:
            return {"detected": False, "matched": False, "liveness": False, "name": "No Face", "confidence": 0.0, "logged": False}

        face = faces[0]
        box = [int(v) for v in face[:4]]
        qm = self._face_quality_metrics(img, face)
        ts_str = time.strftime("%H:%M:%S")
        if qm["glare"] > 0.15:
            self.latest_result = {
                "name": "Spoof: Screen Glare",
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": "Screen reflection/glare detected",
                "confidence": 0.0,
                "ts": ts_str,
            }
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": "Screen reflection/glare detected",
                "name": "Spoof: Screen Glare",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "ts": ts_str,
            }

        feat = self.recognizer.feature(self.recognizer.alignCrop(img, face))
        best_name, best_id, best_score = self._match_feature(feat)
        matched = best_name != "Unknown"
        logged = self._write_attendance(best_name, best_id, best_score) if (matched and log) else False
        if log:
            self.latest_result = {
                "name": best_name,
                "matched": matched,
                "liveness": True,
                "spoof": False,
                "spoof_reason": "",
                "confidence": round(best_score, 3),
                "ts": ts_str,
            }
        return {
            "detected": True,
            "matched": matched,
            "liveness": True,
            "spoof": False,
            "spoof_reason": "",
            "name": best_name,
            "confidence": round(best_score, 3),
            "logged": logged,
            "box": box,
            "img_w": w,
            "img_h": h,
            "ts": ts_str,
        }

    def recognize_fast(self, jpeg_bytes: bytes, flash_on: bool = False, probe: bool = False) -> dict[str, Any]:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        ts_str = time.strftime("%H:%M:%S")
        if img is None:
            return {"error": "invalid_image", "detected": False, "matched": False, "liveness": False, "name": "Invalid", "ts": ts_str}

        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None or len(faces) == 0:
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "confidence": 0.0, "logged": False, "img_w": w, "img_h": h, "ts": ts_str}

        face = faces[0]
        box = [int(v) for v in face[:4]]
        qm = self._face_quality_metrics(img, face)
        aligned = self.recognizer.alignCrop(img, face)
        gray_crop = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[16:96, 16:96].astype(np.float32)
        pose = self._pose_signature(face)
        now = time.time()

        spoof_reason = ""
        if qm["lap"] < 45.0:
            spoof_reason = "Blurry photo or screen detected"
        elif not flash_on:
            if qm["glare"] > 0.15:
                spoof_reason = "Screen reflection/glare detected"
            elif self.prev_ambient is not None and (now - self.prev_ambient["ts"]) <= 4.0:
                aligned_diff = float(np.mean(np.abs(self.prev_ambient["gray"] - gray_crop)))
                p_arr = np.array([self.prev_ambient["pose"], pose])
                pose_delta = float(np.max(np.ptp(p_arr, axis=0)))
                if aligned_diff < 2.2 and pose_delta < 0.012:
                    spoof_reason = "Static photo detected (no natural motion)"
            self.prev_ambient = {
                "gray": gray_crop,
                "pose": pose,
                "luma": qm["luma"],
                "glare": qm["glare"],
                "ts": now,
            }
        else:
            if self.prev_ambient is not None and (now - self.prev_ambient["ts"]) <= 4.0:
                flash_jump = qm["luma"] - self.prev_ambient["luma"]
                glare_jump = qm["glare"] - self.prev_ambient["glare"]
                if glare_jump > 0.16 or qm["glare"] > 0.25:
                    spoof_reason = "Flat glass screen glare under flash"
                elif flash_jump < 5.5:
                    spoof_reason = "No 3D flash light response (screen/replay)"

        if spoof_reason:
            self.latest_result = {
                "name": "Spoof Blocked",
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": spoof_reason,
                "confidence": 0.0,
                "ts": ts_str,
            }
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": spoof_reason,
                "name": "Spoof Blocked",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "img_w": w,
                "img_h": h,
                "ts": ts_str,
            }

        if probe:
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": False,
                "spoof_reason": "",
                "name": "Face Detected",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "img_w": w,
                "img_h": h,
                "ts": ts_str,
            }

        feat = self.recognizer.feature(aligned)
        best_name, best_id, best_score = self._match_feature(feat)
        matched = best_name != "Unknown"
        logged = self._write_attendance(best_name, best_id, best_score) if matched else False
        self.latest_result = {
            "name": best_name,
            "matched": matched,
            "liveness": True,
            "spoof": False,
            "spoof_reason": "",
            "confidence": round(best_score, 3),
            "ts": ts_str,
        }
        return {
            "detected": True,
            "matched": matched,
            "liveness": True,
            "spoof": False,
            "spoof_reason": "",
            "name": best_name,
            "confidence": round(best_score, 3),
            "logged": logged,
            "box": box,
            "img_w": w,
            "img_h": h,
            "ts": ts_str,
        }

    def recognize_burst(self, frames_bytes: list[bytes], flash_used: bool = False) -> dict[str, Any]:
        imgs: list[np.ndarray] = []
        for fb in frames_bytes:
            arr = np.frombuffer(fb, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is not None:
                imgs.append(im)
        if len(imgs) < 2:
            if len(imgs) == 1:
                return self.recognize_jpeg(frames_bytes[0], log=False)
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "logged": False}

        detections: list[dict[str, Any]] = []
        for idx, im in enumerate(imgs):
            h, w = im.shape[:2]
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(im)
            if faces is None or len(faces) == 0:
                detections.append({"found": False})
                continue
            face = faces[0]
            aligned = self.recognizer.alignCrop(im, face)
            gray_crop = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[16:96, 16:96].astype(np.float32)
            feat = self.recognizer.feature(aligned)
            qm = self._face_quality_metrics(im, face)
            detections.append({
                "found": True,
                "idx": idx,
                "face": face,
                "box": [int(v) for v in face[:4]],
                "gray": gray_crop,
                "feat": feat,
                "pose": self._pose_signature(face),
                **qm,
            })

        valid = [d for d in detections if d.get("found")]
        ts_str = time.strftime("%H:%M:%S")
        if len(valid) < 2:
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "logged": False, "ts": ts_str}

        ambient = [d for d in valid if not (flash_used and len(imgs) >= 3 and d["idx"] == 1)]
        if len(ambient) < 2:
            ambient = valid

        first, last = ambient[0], ambient[-1]
        self_sim = float(self.recognizer.match(first["feat"], last["feat"], cv2.FaceRecognizerSF_FR_COSINE))
        aligned_diff = float(np.mean(np.abs(first["gray"] - last["gray"])))
        pose_arr = np.array([d["pose"] for d in ambient])
        pose_delta = float(np.max(np.ptp(pose_arr, axis=0)))
        min_lap = min(d["lap"] for d in ambient)
        max_glare = max(d["glare"] for d in ambient)

        spoof_reason = ""
        if self_sim < 0.40:
            spoof_reason = "Face switched during check"
        elif max_glare > 0.15:
            spoof_reason = "Screen reflection/glare detected"
        elif min_lap < 45.0:
            spoof_reason = "Blurry photo or screen detected"
        elif aligned_diff < 2.2 and pose_delta < 0.012:
            spoof_reason = "Static photo detected (no natural motion)"

        if not spoof_reason and flash_used and len(detections) >= 3 and detections[1].get("found"):
            f_on = detections[1]
            avg_luma = 0.5 * (first["luma"] + last["luma"])
            avg_glare = 0.5 * (first["glare"] + last["glare"])
            flash_jump = f_on["luma"] - avg_luma
            min_jump = min(f_on["luma"] - first["luma"], f_on["luma"] - last["luma"])
            glare_jump = f_on["glare"] - avg_glare
            if glare_jump > 0.16:
                spoof_reason = "Flat glass screen glare under flash"
            elif flash_jump < 7.0 or min_jump < 5.0:
                spoof_reason = "No 3D flash light response (screen/replay)"

        if spoof_reason:
            self.latest_result = {
                "name": "Spoof Blocked",
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": spoof_reason,
                "confidence": 0.0,
                "ts": ts_str,
            }
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": spoof_reason,
                "name": "Spoof Blocked",
                "confidence": 0.0,
                "logged": False,
                "box": last["box"],
                "metrics": {"aligned_diff": round(aligned_diff, 2), "pose_delta": round(pose_delta, 4)},
                "ts": ts_str,
            }

        best_name, best_id, best_score = self._match_feature(last["feat"])
        matched = best_name != "Unknown"
        logged = self._write_attendance(best_name, best_id, best_score) if matched else False
        self.latest_result = {
            "name": best_name,
            "matched": matched,
            "liveness": True,
            "spoof": False,
            "spoof_reason": "",
            "confidence": round(best_score, 3),
            "ts": ts_str,
        }
        return {
            "detected": True,
            "matched": matched,
            "liveness": True,
            "spoof": False,
            "spoof_reason": "",
            "name": best_name,
            "confidence": round(best_score, 3),
            "logged": logged,
            "box": last["box"],
            "metrics": {"aligned_diff": round(aligned_diff, 2), "pose_delta": round(pose_delta, 4)},
            "ts": ts_str,
        }

    def get_attendance_rows(self) -> list[dict[str, Any]]:
        if SUPABASE_URL and SUPABASE_KEY:
            try:
                r = requests.get(
                    f"{SUPABASE_URL}/rest/v1/attendance?select=name,confidence,marked_at&order=marked_at.desc&limit=50",
                    headers=sb_headers(),
                    timeout=6,
                )
                if r.status_code == 200:
                    return r.json()
            except Exception as exc:
                print("Supabase attendance fetch warning:", exc)
        return self.recent_memory_logs


engine = AttendanceEngine()


def _unpack_burst(raw: bytes) -> tuple[list[bytes], bool]:
    if raw[:4] == b"BRST" and len(raw) >= 6:
        flags = raw[4]
        count = raw[5]
        flash_used = bool(flags & 0x01)
        pos = 6
        frames: list[bytes] = []
        for _ in range(min(count, 6)):
            if pos + 4 > len(raw):
                break
            flen = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
            if flen == 0 or pos + flen > len(raw):
                break
            frames.append(raw[pos : pos + flen])
            pos += flen
        return frames, flash_used
    return [raw], False


@app.post("/recognize")
async def recognize(request: Request, file: UploadFile | None = File(default=None), probe: int = 0):
    raw = await file.read() if file is not None else await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    return engine.recognize_jpeg(raw, log=(probe == 0))


@app.post("/recognize_fast")
async def recognize_fast_endpoint(request: Request, flash: int = 0, probe: int = 0):
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    return engine.recognize_fast(raw, flash_on=(flash == 1), probe=(probe == 1))


@app.post("/recognize_burst")
async def recognize_burst_endpoint(
    request: Request,
    files: list[UploadFile] | None = File(default=None),
    flash: int = 0,
):
    if files:
        frames = [await f.read() for f in files]
        return engine.recognize_burst(frames, flash_used=(flash == 1))
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    frames, flash_used = _unpack_burst(raw)
    return engine.recognize_burst(frames, flash_used=flash_used or (flash == 1))


@app.get("/latest")
def latest():
    return engine.latest_result


@app.get("/attendance")
def attendance():
    return {"source": engine.source_mode, "gallery_count": len(engine.gallery), "rows": engine.get_attendance_rows()}


@app.post("/reload")
def reload_gallery():
    count = engine.reload_gallery()
    return {"status": "ok", "source": engine.source_mode, "gallery_count": count}


@app.get("/health")
def health():
    return {"ok": True, "source": engine.source_mode, "gallery_count": len(engine.gallery)}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return f"""<!DOCTYPE html>
<html><head><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Smart Attendance Cloud Dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;max-width:760px;margin:24px auto;padding:0 16px}}
.card{{background:#1e293b;border-radius:12px;padding:18px;margin-bottom:16px;border:1px solid #334155}}
table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #334155}}
.badge{{display:inline-block;padding:4px 10px;border-radius:999px;background:#22c55e;color:#052e16;font-weight:700}}
button{{background:#3b82f6;color:#fff;border:none;padding:8px 14px;border-radius:8px;cursor:pointer}}
</style></head><body>
<h2>Smart Attendance Cloud Server</h2>
<div class='card'>
  <div>Storage Mode: <b>{engine.source_mode}</b> | Enrolled Photos: <b id='gcount'>{len(engine.gallery)}</b>
  <button style='float:right' onclick='reloadGallery()'>Reload Student Photos</button></div>
  <p style='margin-top:14px'>Latest Recognition: <span class='badge' id='latest'>Waiting...</span></p>
</div>
<div class='card'>
  <h3>Attendance Log</h3>
  <table><thead><tr><th>Name</th><th>Confidence</th><th>Time</th></tr></thead><tbody id='rows'></tbody></table>
</div>
<script>
async function refresh(){{
  const l = await (await fetch('/latest')).json();
  const el = document.getElementById('latest');
  if (l.spoof) {{
    el.style.background = '#ef4444';
    el.style.color = '#fff';
    el.textContent = l.name + (l.spoof_reason ? ' (' + l.spoof_reason + ')' : '');
  }} else {{
    el.style.background = '#22c55e';
    el.style.color = '#052e16';
    el.textContent = l.name + (l.confidence ? ' (' + l.confidence + ') [LIVE]' : '');
  }}
  const a = await (await fetch('/attendance')).json();
  document.getElementById('gcount').textContent = a.gallery_count;
  document.getElementById('rows').innerHTML = a.rows.map(r =>
    `<tr><td>${{r.name}}</td><td>${{r.confidence}}</td><td>${{r.marked_at}}</td></tr>`
  ).join('') || '<tr><td colspan=3>No entries yet</td></tr>';
}}
async function reloadGallery(){{
  await fetch('/reload', {{method:'POST'}});
  refresh();
}}
refresh(); setInterval(refresh, 2500);
</script></body></html>"""
