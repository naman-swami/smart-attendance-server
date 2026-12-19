"""
Cloud Smart Attendance Server v3.2 (FastAPI + OpenCV YuNet/SFace + Supabase)

Works out-of-the-box on Render, Hugging Face Spaces (Docker, port 7860),
and locally for testing.

Environment variables (for Supabase):
  SUPABASE_URL       e.g. https://xxxx.supabase.co
  SUPABASE_KEY       Supabase service_role or anon key (with RLS policy configured)
  SUPABASE_BUCKET    Storage bucket name (default: student-photos)
  MATCH_THRESHOLD    SFace cosine threshold (default: 0.47)
  MULTI_PHOTO_FLOOR  Avg top-2 cosine floor for multi-photo consensus (default: 0.40)
  CENTROID_FLOOR     Minimum similarity against student centroid prototype (default: 0.42)
  LOG_COOLDOWN       Seconds between duplicate logs per student (default: 30)
"""

import csv
import hashlib
import io
import os
import re
import struct
import threading
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))
if not os.path.exists(MODELS_DIR) and os.path.exists(os.path.join(BASE_DIR, "..", "models")):
    MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
FAS_V2_PATH = os.path.join(MODELS_DIR, "MiniFASNetV2.onnx")
FAS_V1SE_PATH = os.path.join(MODELS_DIR, "MiniFASNetV1SE.onnx")

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
FAS_V2_URL = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
FAS_V1SE_URL = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx"

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
SUPABASE_BUCKET = os.environ.get("SUPABASE_BUCKET", "student-photos")
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.47"))
MULTI_PHOTO_FLOOR = float(os.environ.get("MULTI_PHOTO_FLOOR", "0.40"))
CENTROID_FLOOR = float(os.environ.get("CENTROID_FLOOR", "0.42"))
LIVENESS_THRESHOLD = float(os.environ.get("LIVENESS_THRESHOLD", "0.46"))
LOG_COOLDOWN = float(os.environ.get("LOG_COOLDOWN", "30"))

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIM = 1920

LOCAL_PIC_DIR = os.path.join(BASE_DIR, "..", "pic")

app = FastAPI(title="Smart Attendance Cloud Server v3.3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_models() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    for url, dst in (
        (YUNET_URL, YUNET_PATH),
        (SFACE_URL, SFACE_PATH),
        (FAS_V2_URL, FAS_V2_PATH),
        (FAS_V1SE_URL, FAS_V1SE_PATH),
    ):
        if os.path.exists(dst) and os.path.getsize(dst) > 1024:
            continue
        tmp = dst + ".part"
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, dst)


def sb_headers(content_type: str | None = "application/json") -> dict[str, str]:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
    }
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _csv_safe(val: Any) -> str:
    s = str(val if val is not None else "")
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _decode_and_limit_image(raw: bytes) -> np.ndarray | None:
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    max_side = max(h, w)
    if max_side > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / float(max_side)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def _make_thumbnail_jpeg(img: np.ndarray, face: np.ndarray | None = None, size: int = 96) -> bytes | None:
    h, w = img.shape[:2]
    if face is not None:
        fx, fy, fw, fh = [int(v) for v in face[:4]]
        pad = int(max(fw, fh) * 0.35)
        cx, cy = fx + fw // 2, fy + fh // 2
        half = max(fw, fh) // 2 + pad
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(w, cx + half), min(h, cy + half)
        crop = img[y0:y1, x0:x1]
    else:
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        crop = img[y0 : y0 + side, x0 : x0 + side]
    if crop.size == 0:
        crop = img
    thumb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    return bytes(enc) if ok else None


class AttendanceEngine:
    def __init__(self) -> None:
        ensure_models()
        self.started_at = time.time()
        self._lock = threading.RLock()
        self._http = requests.Session()
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 240), 0.62, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        self.fas_v2 = cv2.dnn.readNetFromONNX(FAS_V2_PATH)
        self.fas_v1se = cv2.dnn.readNetFromONNX(FAS_V1SE_PATH)
        self.gallery: list[dict[str, Any]] = []
        self.prototypes: dict[str, np.ndarray] = {}
        self.thumbnails: dict[str, bytes] = {}
        self.last_logged: dict[str, float] = {}
        self.recent_memory_logs: list[dict[str, Any]] = []
        self.security_events: list[dict[str, Any]] = []
        self.stats_counters: dict[str, int] = {
            "total_scans": 0,
            "verified_scans": 0,
            "spoof_blocked": 0,
            "unknown_faces": 0,
        }
        self.latest_result: dict[str, Any] = {
            "name": "Waiting...",
            "matched": False,
            "liveness": False,
            "spoof": False,
            "spoof_reason": "",
            "confidence": 0.0,
            "ts": "",
            "seq": 0,
        }
        self._event_seq = 0
        self.client_state: dict[str, dict[str, Any]] = {}
        self.source_mode = "uninitialized"
        self.last_reload_ok = True
        self.reload_gallery()

    def _record_security_event(
        self,
        kind: str,
        name: str,
        detail: str,
        confidence: float = 0.0,
    ) -> None:
        with self._lock:
            self._event_seq += 1
            self.security_events.insert(
                0,
                {
                    "seq": self._event_seq,
                    "kind": kind,  # "match" | "spoof" | "unknown"
                    "name": name,
                    "detail": detail,
                    "confidence": round(confidence, 3),
                    "ts": time.strftime("%H:%M:%S"),
                    "iso": datetime.now(timezone.utc).isoformat(),
                },
            )
            del self.security_events[60:]

    def _select_primary_face(self, faces: np.ndarray, w: int, h: int) -> np.ndarray:
        if len(faces) == 1:
            return faces[0]
        cx_img, cy_img = w * 0.5, h * 0.5
        max_dist = max(1.0, float(np.hypot(cx_img, cy_img)))
        best_face = faces[0]
        best_rank = -1.0
        for f in faces:
            bw = max(1.0, float(f[2]))
            bh = max(1.0, float(f[3]))
            score = float(f[14]) if len(f) > 14 else 0.8
            cx = float(f[0]) + bw * 0.5
            cy = float(f[1]) + bh * 0.5
            dist_norm = float(np.hypot(cx - cx_img, cy - cy_img)) / max_dist
            center_weight = max(0.35, 1.15 - 0.8 * dist_norm)
            rank = score * float(np.sqrt(bw * bh)) * center_weight
            if rank > best_rank:
                best_rank = rank
                best_face = f
        return best_face

    def _rescue_dark_roi(self, img_bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Apply gentle LAB CLAHE only when the face ROI is dim/low-contrast."""
        h, w = img_bgr.shape[:2]
        x, y, bw, bh = [int(v) for v in face[:4]]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        roi = img_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return img_bgr
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray)) >= 92.0 and float(np.std(gray)) >= 28.0:
            return img_bgr
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6)).apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    def _detect_primary(self, img_bgr: np.ndarray) -> np.ndarray | None:
        h, w = img_bgr.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(img_bgr)
        if faces is None or len(faces) == 0:
            return None
        return self._select_primary_face(faces, w, h)

    def _extract_feature(
        self, img_bgr: np.ndarray, min_box: int = 32
    ) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
        face = self._detect_primary(img_bgr)
        if face is None:
            return None, None, "No clear face detected in the photo. Please use a front-facing photo."
        bw, bh = int(face[2]), int(face[3])
        if bw < min_box or bh < min_box:
            return None, face, "Face is too small or far away. Please move closer."
        if min_box >= 40:
            rx, ry, lx, ly = [float(v) for v in face[4:8]]
            eye_dist = float(np.hypot(lx - rx, ly - ry))
            if eye_dist < bw * 0.20:
                return None, face, "Please use a front-facing photo (both eyes clearly visible)."
        prepped = self._rescue_dark_roi(img_bgr, face)
        with self._lock:
            aligned = self.recognizer.alignCrop(prepped, face)
            feat = self.recognizer.feature(aligned)
        return feat, face, None

    @staticmethod
    def _build_prototypes(gallery: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        grouped: dict[str, list[np.ndarray]] = {}
        for ref in gallery:
            f = np.asarray(ref["feature"], dtype=np.float32).reshape(1, -1)
            norm = float(np.linalg.norm(f))
            if norm > 1e-6:
                f = f / norm
            grouped.setdefault(ref["name"], []).append(f)
        protos: dict[str, np.ndarray] = {}
        for name, feats in grouped.items():
            mean_f = np.mean(np.vstack(feats), axis=0, keepdims=True).astype(np.float32)
            norm = float(np.linalg.norm(mean_f))
            if norm > 1e-6:
                mean_f = mean_f / norm
            protos[name] = mean_f
        return protos

    def _entry_from_bytes(
        self,
        name: str,
        raw: bytes,
        student_id: Any,
        seen_hashes: set[str],
        thumbs: dict[str, bytes],
    ) -> dict[str, Any] | None:
        digest = hashlib.md5(raw).hexdigest()
        key = f"{name.lower()}::{digest}"
        if key in seen_hashes:
            return None
        img = _decode_and_limit_image(raw)
        if img is None:
            return None
        feat, face, _ = self._extract_feature(img, min_box=32)
        if feat is None:
            return None
        seen_hashes.add(key)
        if name not in thumbs:
            tb = _make_thumbnail_jpeg(img, face)
            if tb:
                thumbs[name] = tb
        return {"name": name, "student_id": student_id, "feature": feat}

    def _load_from_supabase(self) -> tuple[list[dict[str, Any]], dict[str, bytes], bool]:
        entries: list[dict[str, Any]] = []
        thumbs: dict[str, bytes] = {}
        seen_paths: set[str] = set()
        seen_hashes: set[str] = set()
        any_ok = False

        # 1. Load rows from `students` table if present
        try:
            r = self._http.get(
                f"{SUPABASE_URL}/rest/v1/students?select=id,name,photo_path",
                headers=sb_headers(),
                timeout=10,
            )
            if r.status_code == 200:
                any_ok = True
                for row in r.json():
                    photo_path = (row.get("photo_path") or "").lstrip("/")
                    row_name = str(row.get("name") or "").strip()
                    if not photo_path or not row_name:
                        continue
                    seen_paths.add(photo_path.lower())
                    encoded_path = quote(photo_path, safe="/")
                    img_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{encoded_path}"
                    ir = self._http.get(img_url, headers=sb_headers(None), timeout=10)
                    if ir.status_code == 200:
                        ent = self._entry_from_bytes(row_name, ir.content, row.get("id"), seen_hashes, thumbs)
                        if ent:
                            entries.append(ent)
        except Exception as exc:
            print("Supabase students table load warning:", exc)

        # 2. Also scan Storage bucket folders (`<StudentName>/<file.jpg>`) without duplicating `students` rows
        try:
            list_url = f"{SUPABASE_URL}/storage/v1/object/list/{SUPABASE_BUCKET}"
            r = self._http.post(list_url, headers=sb_headers(), json={"prefix": "", "limit": 500}, timeout=10)
            if r.status_code == 200:
                any_ok = True
                for item in r.json():
                    item_name = str(item.get("name", "")).strip()
                    if not item_name:
                        continue
                    if item.get("id") is None:
                        sub = self._http.post(
                            list_url,
                            headers=sb_headers(),
                            json={"prefix": f"{item_name}/", "limit": 100},
                            timeout=10,
                        )
                        if sub.status_code == 200:
                            for fobj in sub.json():
                                fname = str(fobj.get("name", "")).strip()
                                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                                    continue
                                rel_path = f"{item_name}/{fname}"
                                if rel_path.lower() in seen_paths:
                                    continue
                                seen_paths.add(rel_path.lower())
                                encoded_path = quote(rel_path, safe="/")
                                img_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{encoded_path}"
                                ir = self._http.get(img_url, headers=sb_headers(None), timeout=10)
                                if ir.status_code == 200:
                                    ent = self._entry_from_bytes(item_name, ir.content, None, seen_hashes, thumbs)
                                    if ent:
                                        entries.append(ent)
        except Exception as exc:
            print("Supabase storage bucket scan warning:", exc)

        return entries, thumbs, any_ok

    def _load_from_local_pic(self) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
        entries: list[dict[str, Any]] = []
        thumbs: dict[str, bytes] = {}
        seen_hashes: set[str] = set()
        if not os.path.isdir(LOCAL_PIC_DIR):
            return entries, thumbs
        for entry in sorted(os.listdir(LOCAL_PIC_DIR)):
            full = os.path.join(LOCAL_PIC_DIR, entry)
            if os.path.isdir(full):
                for fname in sorted(os.listdir(full)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        with open(os.path.join(full, fname), "rb") as f:
                            ent = self._entry_from_bytes(entry, f.read(), None, seen_hashes, thumbs)
                            if ent:
                                entries.append(ent)
            elif entry.lower().endswith((".jpg", ".jpeg", ".png")):
                student_name = os.path.splitext(entry)[0]
                with open(full, "rb") as f:
                    ent = self._entry_from_bytes(student_name, f.read(), None, seen_hashes, thumbs)
                    if ent:
                        entries.append(ent)
        return entries, thumbs

    def reload_gallery(self) -> int:
        if SUPABASE_URL and SUPABASE_KEY:
            entries, thumbs, sb_ok = self._load_from_supabase()
            mode = "supabase"
            if len(entries) == 0 and os.path.isdir(LOCAL_PIC_DIR):
                entries, thumbs = self._load_from_local_pic()
                mode = "supabase+local_fallback"
            protos = self._build_prototypes(entries)
            with self._lock:
                self.gallery = entries
                self.prototypes = protos
                self.thumbnails = thumbs
                self.source_mode = mode
                self.last_reload_ok = sb_ok
                return len(self.gallery)

        entries, thumbs = self._load_from_local_pic()
        protos = self._build_prototypes(entries)
        with self._lock:
            self.gallery = entries
            self.prototypes = protos
            self.thumbnails = thumbs
            self.source_mode = "local_pic"
            self.last_reload_ok = True
            return len(self.gallery)

    def enroll_student_photo(self, name: str, raw: bytes, filename: str = "photo.jpg") -> dict[str, Any]:
        clean_name = re.sub(r"[^A-Za-z0-9 _\-]", "", name).strip()
        if not clean_name:
            return {"ok": False, "error": "Please enter a valid student name (letters, numbers, spaces, - or _)."}
        if len(raw) > MAX_UPLOAD_BYTES:
            return {"ok": False, "error": "Photo is too large (max 8 MB)."}

        img = _decode_and_limit_image(raw)
        if img is None:
            return {"ok": False, "error": "Invalid image file. Upload a JPG or PNG photo."}

        feat, face, err = self._extract_feature(img, min_box=40)
        if feat is None or err is not None:
            return {"ok": False, "error": err or "No clear face detected in the photo."}

        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".jpg"
        stamp = int(time.time() * 1000)
        saved_to = "memory"

        if SUPABASE_URL and SUPABASE_KEY:
            storage_path = f"{clean_name}/enroll_{stamp}{ext}"
            upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{quote(storage_path, safe='/')}"
            ctype = "image/png" if ext == ".png" else "image/jpeg"
            try:
                r = self._http.post(
                    upload_url,
                    headers={**sb_headers(ctype), "x-upsert": "true"},
                    data=raw,
                    timeout=12,
                )
                if r.status_code in (200, 201):
                    saved_to = "supabase"
            except Exception as exc:
                print("Supabase enroll upload warning:", exc)

        if saved_to != "supabase":
            try:
                target_dir = os.path.join(LOCAL_PIC_DIR, clean_name)
                os.makedirs(target_dir, exist_ok=True)
                with open(os.path.join(target_dir, f"enroll_{stamp}{ext}"), "wb") as f:
                    f.write(raw)
                saved_to = "local_pic"
            except Exception as exc:
                print("Local enroll save warning:", exc)

        tb = _make_thumbnail_jpeg(img, face)
        with self._lock:
            self.gallery.append({"name": clean_name, "student_id": None, "feature": feat})
            self.prototypes = self._build_prototypes(self.gallery)
            if tb and clean_name not in self.thumbnails:
                self.thumbnails[clean_name] = tb
            g_count = len(self.gallery)
        return {
            "ok": True,
            "name": clean_name,
            "saved_to": saved_to,
            "gallery_count": g_count,
        }

    def _write_attendance(self, name: str, student_id: Any, score: float) -> bool:
        now = time.time()
        with self._lock:
            if now - self.last_logged.get(name, 0.0) < LOG_COOLDOWN:
                return False
            # Prune stale cooldown entries older than 24h
            if len(self.last_logged) > 250:
                cutoff = now - 86400.0
                self.last_logged = {k: v for k, v in self.last_logged.items() if v >= cutoff}

        ts_iso = datetime.now(timezone.utc).isoformat()
        if SUPABASE_URL and SUPABASE_KEY:
            payload: dict[str, Any] = {
                "name": name,
                "confidence": round(score, 3),
                "marked_at": ts_iso,
            }
            if student_id is not None:
                payload["student_id"] = student_id
            try:
                r = self._http.post(
                    f"{SUPABASE_URL}/rest/v1/attendance",
                    headers={**sb_headers(), "Prefer": "return=minimal"},
                    json=payload,
                    timeout=6,
                )
                if r.status_code not in (200, 201, 204):
                    print(f"Supabase attendance insert rejected ({r.status_code}): {r.text[:160]}")
                    return False
            except Exception as exc:
                print("Supabase attendance insert error:", exc)
                return False

        with self._lock:
            if now - self.last_logged.get(name, 0.0) < LOG_COOLDOWN:
                return False
            self.last_logged[name] = now
            entry = {"name": name, "confidence": round(score, 3), "marked_at": ts_iso}
            self.recent_memory_logs.insert(0, entry)
            del self.recent_memory_logs[200:]
        return True

    def _face_quality_metrics(self, img: np.ndarray, face: np.ndarray, aligned: np.ndarray | None = None) -> dict[str, float]:
        h, w = img.shape[:2]
        x, y, bw, bh = [int(v) for v in face[:4]]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        roi = img[y0:y1, x0:x1]
        if roi.size == 0:
            return {"luma": 0.0, "glare": 1.0, "lap": 0.0, "chroma_std": 0.0}
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        glare = float(np.mean((hsv[:, :, 2] > 250) & (hsv[:, :, 1] < 16)))
        lap_src = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY) if aligned is not None else gray
        lap = float(cv2.Laplacian(lap_src, cv2.CV_64F).var())
        luma = float(np.mean(gray))
        chroma_std = float(0.5 * (np.std(ycrcb[:, :, 1]) + np.std(ycrcb[:, :, 2])))
        return {"luma": luma, "glare": glare, "lap": lap, "chroma_std": chroma_std}

    def _match_feature(self, feat: np.ndarray) -> tuple[str, Any, float]:
        with self._lock:
            gallery_snap = list(self.gallery)
            protos_snap = dict(self.prototypes)
            recognizer = self.recognizer

        per_student: dict[str, dict[str, Any]] = {}
        overall_best = -1.0
        for ref in gallery_snap:
            with self._lock:
                score = float(recognizer.match(feat, ref["feature"], cv2.FaceRecognizerSF_FR_COSINE))
            if score > overall_best:
                overall_best = score
            st = per_student.setdefault(ref["name"], {"id": ref["student_id"], "scores": []})
            st["scores"].append(score)

        if not per_student:
            return "Unknown", None, overall_best

        ranked: list[tuple[float, float, float, str, Any, list[float]]] = []
        for nm, info in per_student.items():
            sc = sorted(info["scores"], reverse=True)
            proto = protos_snap.get(nm)
            if proto is not None:
                with self._lock:
                    p_score = float(recognizer.match(feat, proto, cv2.FaceRecognizerSF_FR_COSINE))
            else:
                p_score = sc[0]
            top_pair = 0.5 * (sc[0] + sc[1]) if len(sc) >= 2 else sc[0]
            combined = (0.65 * top_pair + 0.35 * p_score) if len(sc) >= 2 else sc[0]
            ranked.append((sc[0], combined, p_score, nm, info["id"], sc))
        ranked.sort(key=lambda t: (t[1], t[0]), reverse=True)

        top_score, top_combined, top_proto, top_name, top_id, top_scores = ranked[0]
        if top_score < MATCH_THRESHOLD:
            return "Unknown", None, top_score

        # Multi-photo + centroid prototype consensus blocks single-frame sibling/lookalike spikes
        if len(top_scores) >= 2:
            if (0.5 * (top_scores[0] + top_scores[1])) < MULTI_PHOTO_FLOOR:
                return "Unknown", None, top_score
            if top_proto < CENTROID_FLOOR:
                return "Unknown", None, top_score

        # Margin check when multiple distinct students are enrolled
        if len(ranked) >= 2 and (top_score - ranked[1][0]) < 0.05:
            return "Unknown", None, top_score

        return top_name, top_id, round(max(top_score, top_combined), 4)

    def _pose_signature(self, face: np.ndarray) -> tuple[float, float, float]:
        rx, ry, lx, ly, nx, ny, rmx, rmy, lmx, lmy = [float(v) for v in face[4:14]]
        ed = max(1.0, float(np.hypot(lx - rx, ly - ry)))
        return (
            (nx - 0.5 * (rx + lx)) / ed,
            (ny - 0.5 * (ry + ly)) / ed,
            float(np.hypot(lmx - rmx, lmy - rmy)) / ed,
        )

    def _update_latest(
        self,
        name: str,
        matched: bool,
        liveness: bool,
        spoof: bool,
        spoof_reason: str,
        confidence: float,
        ts_str: str,
    ) -> None:
        with self._lock:
            self._event_seq += 1
            self.latest_result = {
                "name": name,
                "matched": matched,
                "liveness": liveness,
                "spoof": spoof,
                "spoof_reason": spoof_reason,
                "confidence": round(confidence, 3),
                "ts": ts_str,
                "iso": datetime.now(timezone.utc).isoformat(),
                "seq": self._event_seq,
            }

    @staticmethod
    def _crop_fas(img_bgr: np.ndarray, box: list[int], scale: float) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        x, y, bw, bh = box
        sc = min((h - 1) / max(1, bh), (w - 1) / max(1, bw), scale)
        nw, nh = bw * sc, bh * sc
        cx, cy = x + bw * 0.5, y + bh * 0.5
        x1, y1 = max(0, int(cx - nw * 0.5)), max(0, int(cy - nh * 0.5))
        x2, y2 = min(w - 1, int(cx + nw * 0.5)), min(h - 1, int(cy + nh * 0.5))
        crop = img_bgr[y1 : y2 + 1, x1 : x2 + 1]
        if crop.size == 0:
            crop = img_bgr
        blob = cv2.resize(crop, (80, 80)).astype(np.float32)
        return np.expand_dims(np.transpose(blob, (2, 0, 1)), axis=0)

    def _check_neural_liveness(self, img_bgr: np.ndarray, box: list[int]) -> tuple[float, float, float, int]:
        """Run Silent-Face MiniFASNetV2 (2.7x) + MiniFASNetV1SE (4.0x) neural anti-spoofing."""
        b2 = self._crop_fas(img_bgr, box, 2.7)
        b1 = self._crop_fas(img_bgr, box, 4.0)
        with self._lock:
            self.fas_v2.setInput(b2)
            l2 = self.fas_v2.forward()
            self.fas_v1se.setInput(b1)
            l1 = self.fas_v1se.forward()

        def _sm(logits: np.ndarray) -> np.ndarray:
            e = np.exp(logits - np.max(logits))
            return (e / np.sum(e))[0]

        p2 = _sm(l2)
        p1 = _sm(l1)
        p_avg = 0.5 * (p2 + p1)
        pred_cls = int(np.argmax(p_avg))
        return float(p_avg[1]), float(p2[1]), float(p1[1]), pred_cls

    @staticmethod
    def _norm_crop_diff(g1: np.ndarray, g2: np.ndarray) -> float:
        g1z = g1 - float(np.mean(g1))
        g2z = g2 - float(np.mean(g2))
        return float(np.mean(np.abs(g1z - g2z)))

    def recognize_jpeg(self, jpeg_bytes: bytes, log: bool = True) -> dict[str, Any]:
        ts_str = time.strftime("%H:%M:%S")
        img = _decode_and_limit_image(jpeg_bytes)
        if img is None:
            return {"error": "invalid_image", "detected": False, "matched": False, "liveness": False, "name": "Invalid", "ts": ts_str}

        h, w = img.shape[:2]
        face = self._detect_primary(img)
        if face is None:
            return {"detected": False, "matched": False, "liveness": False, "name": "No Face", "confidence": 0.0, "logged": False, "img_w": w, "img_h": h, "ts": ts_str}

        with self._lock:
            self.stats_counters["total_scans"] += 1
        box = [int(v) for v in face[:4]]
        if box[2] < 32 or box[3] < 32:
            return {"detected": True, "matched": False, "liveness": False, "spoof": False, "name": "Move Closer", "confidence": 0.0, "logged": False, "box": box, "img_w": w, "img_h": h, "ts": ts_str}

        prepped = self._rescue_dark_roi(img, face)
        with self._lock:
            aligned = self.recognizer.alignCrop(prepped, face)
            feat = self.recognizer.feature(aligned)

        qm = self._face_quality_metrics(img, face, aligned)
        live_prob, live_v2, live_v1, fas_cls = self._check_neural_liveness(img, box)
        spoof_reason = ""
        if qm["glare"] > 0.22:
            spoof_reason = "Screen reflection/glare detected"
        elif live_prob < LIVENESS_THRESHOLD:
            spoof_reason = "Printed photo detected (AI liveness)" if fas_cls == 0 else "Photo or screen spoof detected (AI liveness)"

        if spoof_reason:
            with self._lock:
                self.stats_counters["spoof_blocked"] += 1
            self._update_latest("Spoof Blocked", False, False, True, spoof_reason, 0.0, ts_str)
            self._record_security_event("spoof", "Spoof Blocked", f"{spoof_reason} (live={int(live_prob*100)}% v2={int(live_v2*100)}% v1={int(live_v1*100)}%)")
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "liveness_score": round(live_prob, 3),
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

        best_name, best_id, best_score = self._match_feature(feat)
        matched = best_name != "Unknown"
        logged = self._write_attendance(best_name, best_id, best_score) if (matched and log) else False
        if log:
            if matched:
                with self._lock:
                    self.stats_counters["verified_scans"] += 1
                self._record_security_event("match", best_name, "Attendance marked" if logged else "Verified live", best_score)
            else:
                with self._lock:
                    self.stats_counters["unknown_faces"] += 1
                self._record_security_event("unknown", "Unknown Face", "Not in enrolled roster", max(0.0, best_score))
            self._update_latest(best_name, matched, True, False, "", best_score, ts_str)
        return {
            "detected": True,
            "matched": matched,
            "liveness": True,
            "liveness_score": round(live_prob, 3),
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

    def recognize_fast(self, jpeg_bytes: bytes, flash_on: bool = False, probe: bool = False, client_id: str = "default") -> dict[str, Any]:
        ts_str = time.strftime("%H:%M:%S")
        img = _decode_and_limit_image(jpeg_bytes)
        if img is None:
            return {"error": "invalid_image", "detected": False, "matched": False, "liveness": False, "name": "Invalid", "ts": ts_str}

        h, w = img.shape[:2]
        face = self._detect_primary(img)
        if face is None:
            with self._lock:
                st = self.client_state.get(client_id)
                if st:
                    st["match_name"] = ""
                    st["match_streak"] = 0
                    st["spoof_streak"] = 0
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "confidence": 0.0, "logged": False, "img_w": w, "img_h": h, "ts": ts_str}

        box = [int(v) for v in face[:4]]
        if box[2] < 32 or box[3] < 32:
            return {"detected": True, "matched": False, "liveness": False, "spoof": False, "name": "Move Closer", "confidence": 0.0, "logged": False, "box": box, "img_w": w, "img_h": h, "ts": ts_str}

        prepped = self._rescue_dark_roi(img, face)
        with self._lock:
            aligned = self.recognizer.alignCrop(prepped, face)
        qm = self._face_quality_metrics(img, face, aligned)
        gray_crop = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[16:96, 16:96].astype(np.float32)
        pose = self._pose_signature(face)
        now = time.time()

        with self._lock:
            cstate = self.client_state.setdefault(
                client_id,
                {"prev": None, "match_name": "", "match_streak": 0, "match_ts": 0.0, "spoof_streak": 0, "spoof_ts": 0.0},
            )
            # Prune inactive client entries occasionally
            if len(self.client_state) > 64:
                stale_keys = [k for k, v in self.client_state.items() if now - max(v.get("match_ts", 0.0), v.get("spoof_ts", 0.0)) > 60.0]
                for k in stale_keys:
                    del self.client_state[k]
            prev = cstate["prev"]

        # Probe frame only locks servo box & seeds ambient baseline without tripping spoof sirens
        if probe:
            with self._lock:
                cstate["prev"] = {"gray": gray_crop, "pose": pose, "luma": qm["luma"], "glare": qm["glare"], "ts": now}
                cstate["spoof_streak"] = 0
                cstate["match_streak"] = 0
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

        live_prob, live_v2, live_v1, fas_cls = self._check_neural_liveness(img, box)
        spoof_suspect = ""
        severe_spoof = False
        if qm["lap"] < 24.0:
            spoof_suspect = "Blurry photo or screen detected"
        elif live_prob < LIVENESS_THRESHOLD:
            spoof_suspect = "Printed photo detected (AI)" if fas_cls == 0 else "Photo or screen spoof (AI)"
        elif not flash_on:
            if qm["glare"] > 0.30:
                spoof_suspect = "Screen reflection/glare detected"
                severe_spoof = True
            elif qm["glare"] > 0.22:
                spoof_suspect = "Screen reflection/glare detected"
            elif qm["chroma_std"] < 1.8:
                spoof_suspect = "Flat monochrome print/screen detected"
            elif prev is not None and (now - prev["ts"]) <= 4.0:
                aligned_diff = self._norm_crop_diff(prev["gray"], gray_crop)
                p_arr = np.array([prev["pose"], pose])
                pose_delta = float(np.max(np.ptp(p_arr, axis=0)))
                if aligned_diff < 1.9 and pose_delta < 0.010:
                    spoof_suspect = "Static photo detected (no natural motion)"
            with self._lock:
                cstate["prev"] = {"gray": gray_crop, "pose": pose, "luma": qm["luma"], "glare": qm["glare"], "ts": now}
        else:
            if prev is not None and (now - prev["ts"]) <= 4.0:
                flash_jump = qm["luma"] - prev["luma"]
                glare_jump = qm["glare"] - prev["glare"]
                if glare_jump > 0.16 or qm["glare"] > 0.28:
                    spoof_suspect = "Flat glass screen glare under flash"
                    severe_spoof = True
                elif flash_jump < 5.5:
                    spoof_suspect = "No 3D flash light response (screen/replay)"

        confirmed_spoof = False
        if spoof_suspect:
            with self._lock:
                if (now - cstate["spoof_ts"]) <= 3.5:
                    cstate["spoof_streak"] += 1
                else:
                    cstate["spoof_streak"] = 1
                cstate["spoof_ts"] = now
                confirmed_spoof = severe_spoof or (cstate["spoof_streak"] >= 3)
        else:
            with self._lock:
                cstate["spoof_streak"] = 0

        if confirmed_spoof:
            with self._lock:
                cstate["match_name"] = ""
                cstate["match_streak"] = 0
                self.stats_counters["total_scans"] += 1
                self.stats_counters["spoof_blocked"] += 1
            self._update_latest("Spoof Blocked", False, False, True, spoof_suspect, 0.0, ts_str)
            self._record_security_event("spoof", "Spoof Blocked", f"{spoof_suspect} (live={int(live_prob*100)}% v2={int(live_v2*100)}% v1={int(live_v1*100)}%)")
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": True,
                "spoof_reason": spoof_suspect,
                "name": "Spoof Blocked",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "img_w": w,
                "img_h": h,
                "ts": ts_str,
            }

        # Soft blur/still single frame: ask client for another frame without false siren or false unknown
        if spoof_suspect:
            return {
                "detected": True,
                "matched": False,
                "liveness": False,
                "spoof": False,
                "spoof_reason": "",
                "name": "Checking Liveness...",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "img_w": w,
                "img_h": h,
                "ts": ts_str,
            }

        rx, ry, lx, ly = [float(v) for v in face[4:8]]
        eye_dist = float(np.hypot(lx - rx, ly - ry))
        if eye_dist < box[2] * 0.22:
            return {
                "detected": True,
                "matched": False,
                "liveness": True,
                "spoof": False,
                "spoof_reason": "",
                "name": "Look at Camera",
                "confidence": 0.0,
                "logged": False,
                "box": box,
                "img_w": w,
                "img_h": h,
                "ts": ts_str,
            }

        with self._lock:
            self.stats_counters["total_scans"] += 1
            feat = self.recognizer.feature(aligned)

        best_name, best_id, best_score = self._match_feature(feat)
        matched = best_name != "Unknown"

        logged = False
        if matched:
            with self._lock:
                if cstate["match_name"] == best_name and (now - cstate["match_ts"]) <= 4.0:
                    cstate["match_streak"] += 1
                else:
                    cstate["match_name"] = best_name
                    cstate["match_streak"] = 1
                cstate["match_ts"] = now
                streak = cstate["match_streak"]
            # Require 2 consecutive server matches (or >=0.58 confidence) before writing attendance
            if streak >= 2 or best_score >= 0.58:
                logged = self._write_attendance(best_name, best_id, best_score)
            with self._lock:
                self.stats_counters["verified_scans"] += 1
            self._record_security_event(
                "match",
                best_name,
                f"Attendance marked ({int(live_prob*100)}% live)" if logged else f"Live identity confirmed ({int(live_prob*100)}% live)",
                best_score,
            )
        else:
            with self._lock:
                cstate["match_name"] = ""
                cstate["match_streak"] = 0
                self.stats_counters["unknown_faces"] += 1
            self._record_security_event("unknown", "Unknown Face", "Not enrolled in system", max(0.0, best_score))

        self._update_latest(best_name, matched, True, False, "", best_score, ts_str)
        return {
            "detected": True,
            "matched": matched,
            "liveness": True,
            "liveness_score": round(live_prob, 3),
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
        imgs: list[tuple[bytes, np.ndarray]] = []
        for fb in frames_bytes[:6]:
            im = _decode_and_limit_image(fb)
            if im is not None:
                imgs.append((fb, im))
        ts_str = time.strftime("%H:%M:%S")
        if len(imgs) < 2:
            if len(imgs) == 1:
                return self.recognize_jpeg(imgs[0][0], log=True)
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "logged": False, "ts": ts_str}

        detections: list[dict[str, Any]] = []
        for idx, (_, im) in enumerate(imgs):
            face = self._detect_primary(im)
            if face is None:
                detections.append({"found": False})
                continue
            bw, bh = int(face[2]), int(face[3])
            if bw < 32 or bh < 32:
                detections.append({"found": False})
                continue
            prepped = self._rescue_dark_roi(im, face)
            with self._lock:
                aligned = self.recognizer.alignCrop(prepped, face)
                feat = self.recognizer.feature(aligned)
            gray_crop = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[16:96, 16:96].astype(np.float32)
            qm = self._face_quality_metrics(im, face, aligned)
            d_box = [int(v) for v in face[:4]]
            lp, lv2, _, _ = self._check_neural_liveness(im, d_box)
            detections.append({
                "found": True,
                "idx": idx,
                "face": face,
                "box": d_box,
                "gray": gray_crop,
                "feat": feat,
                "pose": self._pose_signature(face),
                "live_prob": lp,
                "live_v2": lv2,
                **qm,
            })

        valid = [d for d in detections if d.get("found")]
        if len(valid) < 2:
            return {"detected": False, "matched": False, "liveness": False, "spoof": False, "name": "No Face", "logged": False, "ts": ts_str}

        ambient = [d for d in valid if not (flash_used and len(imgs) >= 3 and d["idx"] == 1)]
        if len(ambient) < 2:
            ambient = valid

        first, last = ambient[0], ambient[-1]
        with self._lock:
            self_sim = float(self.recognizer.match(first["feat"], last["feat"], cv2.FaceRecognizerSF_FR_COSINE))
        aligned_diff = self._norm_crop_diff(first["gray"], last["gray"])
        pose_arr = np.array([d["pose"] for d in ambient])
        pose_delta = float(np.max(np.ptp(pose_arr, axis=0)))
        min_lap = min(d["lap"] for d in ambient)
        max_glare = max(d["glare"] for d in ambient)
        avg_live = float(np.mean([d["live_prob"] for d in ambient]))

        spoof_reason = ""
        if self_sim < 0.40:
            spoof_reason = "Face switched during check"
        elif max_glare > 0.20:
            spoof_reason = "Screen reflection/glare detected"
        elif min_lap < 24.0:
            spoof_reason = "Blurry photo or screen detected"
        elif avg_live < LIVENESS_THRESHOLD:
            spoof_reason = "Printed photo or screen spoof (AI liveness)"
        elif aligned_diff < 1.9 and pose_delta < 0.010:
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

        with self._lock:
            self.stats_counters["total_scans"] += 1
        if spoof_reason:
            with self._lock:
                self.stats_counters["spoof_blocked"] += 1
            self._update_latest("Spoof Blocked", False, False, True, spoof_reason, 0.0, ts_str)
            self._record_security_event("spoof", "Spoof Blocked", spoof_reason)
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
        if matched:
            with self._lock:
                self.stats_counters["verified_scans"] += 1
            self._record_security_event("match", best_name, "Burst liveness verified", best_score)
        else:
            with self._lock:
                self.stats_counters["unknown_faces"] += 1
            self._record_security_event("unknown", "Unknown Face", "Not enrolled in system", max(0.0, best_score))
        self._update_latest(best_name, matched, True, False, "", best_score, ts_str)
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

    def get_attendance_rows(self, limit: int = 100) -> list[dict[str, Any]]:
        if SUPABASE_URL and SUPABASE_KEY:
            try:
                r = self._http.get(
                    f"{SUPABASE_URL}/rest/v1/attendance?select=name,confidence,marked_at&order=marked_at.desc&limit={limit}",
                    headers=sb_headers(),
                    timeout=6,
                )
                if r.status_code == 200:
                    return r.json()
            except Exception as exc:
                print("Supabase attendance fetch warning:", exc)
        with self._lock:
            return list(self.recent_memory_logs[:limit])

    def get_dashboard_stats(self) -> dict[str, Any]:
        rows = self.get_attendance_rows(limit=1000)
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_rows = [r for r in rows if str(r.get("marked_at", "")).startswith(today_prefix)]
        present_map: dict[str, dict[str, Any]] = {}
        for r in today_rows:
            nm = r.get("name", "")
            if nm and nm not in present_map:
                present_map[nm] = r

        with self._lock:
            gallery_snap = list(self.gallery)
            thumbs_keys = set(self.thumbnails.keys())
            counters_snap = dict(self.stats_counters)
            latest_snap = dict(self.latest_result)
            sec_snap = list(self.security_events[:25])
            src_mode = self.source_mode

        unique_enrolled = sorted({g["name"] for g in gallery_snap})
        roster = []
        for nm in unique_enrolled:
            hit = present_map.get(nm)
            roster.append(
                {
                    "name": nm,
                    "present": hit is not None,
                    "confidence": hit.get("confidence") if hit else None,
                    "marked_at": hit.get("marked_at") if hit else None,
                    "photos": sum(1 for g in gallery_snap if g["name"] == nm),
                    "has_thumb": nm in thumbs_keys,
                }
            )

        confs = [float(r["confidence"]) for r in rows[:200] if r.get("confidence") is not None]
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

        return {
            "source": src_mode,
            "match_threshold": MATCH_THRESHOLD,
            "uptime_sec": int(time.time() - self.started_at),
            "gallery_count": len(gallery_snap),
            "enrolled_students": len(unique_enrolled),
            "present_today": len(present_map),
            "avg_confidence": avg_conf,
            "counters": counters_snap,
            "latest": latest_snap,
            "roster": roster,
            "rows": rows[:100],
            "security_events": sec_snap,
        }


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
            if flen == 0 or flen > MAX_UPLOAD_BYTES or pos + flen > len(raw):
                break
            frames.append(raw[pos : pos + flen])
            pos += flen
        return frames, flash_used
    return [raw], False


def _client_key(request: Request) -> str:
    dev = request.headers.get("X-Device-Id", "").strip()
    if dev:
        return dev[:64]
    return request.client.host if request.client else "default"


@app.post("/recognize")
async def recognize(request: Request, file: UploadFile | None = File(default=None), probe: int = 0):
    raw = await file.read() if file is not None else await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)
    return await run_in_threadpool(engine.recognize_jpeg, raw, probe == 0)


@app.post("/recognize_fast")
async def recognize_fast_endpoint(request: Request, flash: int = 0, probe: int = 0):
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)
    cid = _client_key(request)
    return await run_in_threadpool(engine.recognize_fast, raw, flash == 1, probe == 1, cid)


@app.post("/recognize_burst")
async def recognize_burst_endpoint(
    request: Request,
    files: list[UploadFile] | None = File(default=None),
    flash: int = 0,
):
    if files:
        frames = [await f.read() for f in files[:6]]
        return await run_in_threadpool(engine.recognize_burst, frames, flash == 1)
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty_body"}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES * 2:
        return JSONResponse({"error": "payload_too_large"}, status_code=413)
    frames, flash_used = _unpack_burst(raw)
    return await run_in_threadpool(engine.recognize_burst, frames, flash_used or (flash == 1))


@app.get("/latest")
def latest():
    with engine._lock:
        return dict(engine.latest_result)


@app.get("/attendance")
def attendance():
    return {"source": engine.source_mode, "gallery_count": len(engine.gallery), "rows": engine.get_attendance_rows()}


@app.get("/stats")
def stats():
    return engine.get_dashboard_stats()


@app.get("/student_photo/{student_name}")
def student_photo(student_name: str):
    with engine._lock:
        tb = engine.thumbnails.get(student_name)
    if not tb:
        return Response(status_code=404)
    return Response(content=tb, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=300"})


@app.post("/enroll")
async def enroll(name: str = Form(...), photo: UploadFile = File(...)):
    raw = await photo.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "Empty photo upload."}, status_code=400)
    res = await run_in_threadpool(engine.enroll_student_photo, name, raw, photo.filename or "photo.jpg")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.get("/export.csv")
def export_csv():
    rows = engine.get_attendance_rows(limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Name", "Confidence", "Marked At (UTC)"])
    for r in rows:
        writer.writerow([
            _csv_safe(r.get("name", "")),
            _csv_safe(r.get("confidence", "")),
            _csv_safe(r.get("marked_at", "")),
        ])
    buf.seek(0)
    fname = f"attendance_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@app.post("/reload")
def reload_gallery():
    count = engine.reload_gallery()
    return {
        "status": "ok" if engine.last_reload_ok else "partial",
        "ok": engine.last_reload_ok,
        "source": engine.source_mode,
        "gallery_count": count,
    }


@app.get("/health")
def health():
    return {"ok": True, "source": engine.source_mode, "gallery_count": len(engine.gallery)}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Attendance Studio</title>
<style>
  :root {
    --bg: #f6f5f1;
    --surface: #ffffff;
    --surface-2: #fbfaf7;
    --ink: #171717;
    --muted: #66635c;
    --border: #e6e3dc;
    --row-border: #f0ede7;
    --track: #ebe7df;
    --accent: #0f766e;
    --accent-soft: #e6f4f1;
    --green: #15803d;
    --green-soft: #e7f7ed;
    --red: #b91c1c;
    --red-soft: #fdecec;
    --amber: #b45309;
    --amber-soft: #fef4e4;
    --shadow: 0 1px 2px rgba(23, 23, 23, 0.04), 0 10px 28px rgba(23, 23, 23, 0.05);
    --radius: 18px;
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #172033;
    --ink: #f1f5f9;
    --muted: #94a3b8;
    --border: #243044;
    --row-border: #1d283b;
    --track: #1f2a3d;
    --accent: #2dd4bf;
    --accent-soft: rgba(45, 212, 191, 0.14);
    --green: #22c55e;
    --green-soft: rgba(34, 197, 94, 0.14);
    --red: #f87171;
    --red-soft: rgba(248, 113, 113, 0.14);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.14);
    --shadow: 0 4px 24px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
    transition: background 0.25s ease, color 0.25s ease;
  }
  .wrap { max-width: 1160px; margin: 0 auto; padding: 26px 20px 60px; }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; margin-bottom: 22px;
  }
  .brand { display: flex; align-items: center; gap: 13px; }
  .logo {
    width: 44px; height: 44px; border-radius: 13px;
    background: linear-gradient(135deg, #0f766e, #0284c7); color: #fff;
    display: grid; place-items: center;
    box-shadow: 0 6px 18px rgba(15, 118, 110, 0.28);
  }
  .brand h1 { font-size: 20px; font-weight: 800; margin: 0; letter-spacing: -0.025em; }
  .brand p { font-size: 12.5px; color: var(--muted); margin: 3px 0 0; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

  .btn {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 9px 14px; border-radius: 11px; font-size: 13px; font-weight: 600;
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    cursor: pointer; text-decoration: none; transition: all 0.18s ease;
  }
  .btn:hover { background: var(--surface-2); transform: translateY(-1px); }
  .btn:active { transform: translateY(0); }
  .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  [data-theme="dark"] .btn.primary { color: #042f2e; }
  .btn.primary:hover { filter: brightness(1.06); }
  .btn.icon-only { padding: 9px 10px; }
  .btn svg { width: 15px; height: 15px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
  .spin { animation: spin 0.9s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Hero Live Monitor */
  .hero {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    box-shadow: var(--shadow);
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 20px;
    align-items: center;
    margin-bottom: 18px;
    overflow: hidden;
    transition: border-color 0.35s ease, box-shadow 0.35s ease;
  }
  .hero::before {
    content: ""; position: absolute; inset: 0 auto 0 0; width: 4px;
    background: var(--accent); transition: background 0.3s ease;
  }
  .hero.state-match { border-color: rgba(34,197,94,0.45); box-shadow: 0 10px 30px rgba(21,128,61,0.12); }
  .hero.state-match::before { background: var(--green); }
  .hero.state-spoof { border-color: rgba(239,68,68,0.5); box-shadow: 0 10px 30px rgba(185,28,28,0.15); animation: shake 0.42s ease; }
  .hero.state-spoof::before { background: var(--red); }
  .hero.state-unknown { border-color: rgba(245,158,11,0.45); }
  .hero.state-unknown::before { background: var(--amber); }
  @keyframes shake {
    0%,100% { transform: translateX(0); }
    20% { transform: translateX(-5px); }
    60% { transform: translateX(5px); }
  }

  .radar {
    position: relative; width: 64px; height: 64px; border-radius: 50%;
    display: grid; place-items: center; background: var(--accent-soft); color: var(--accent);
    transition: background 0.3s ease, color 0.3s ease;
  }
  .radar::before, .radar::after {
    content: ""; position: absolute; inset: -4px; border-radius: 50%;
    border: 2px solid currentColor; opacity: 0.32;
    animation: pulseRing 2.4s cubic-bezier(0.2, 0.8, 0.2, 1) infinite;
  }
  .radar::after { animation-delay: 1.2s; }
  @keyframes pulseRing {
    0% { transform: scale(0.92); opacity: 0.55; }
    100% { transform: scale(1.36); opacity: 0; }
  }
  .hero.state-match .radar { background: var(--green-soft); color: var(--green); }
  .hero.state-spoof .radar { background: var(--red-soft); color: var(--red); }
  .hero.state-unknown .radar { background: var(--amber-soft); color: var(--amber); }
  .radar svg { width: 28px; height: 28px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }

  .hero-meta { min-width: 0; }
  .eyebrow {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted);
  }
  .live-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: blink 1.6s ease-in-out infinite; }
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.28; } }
  .hero-title { font-size: 25px; font-weight: 800; letter-spacing: -0.025em; margin: 5px 0 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hero-sub { font-size: 13px; color: var(--muted); }

  /* Radial SVG Gauge */
  .gauge-wrap { display: flex; align-items: center; gap: 14px; }
  .gauge { position: relative; width: 78px; height: 78px; flex-shrink: 0; }
  .gauge svg { width: 78px; height: 78px; transform: rotate(-90deg); }
  .gauge-bg { fill: none; stroke: var(--track); stroke-width: 7; }
  .gauge-arc {
    fill: none; stroke: var(--accent); stroke-width: 7; stroke-linecap: round;
    stroke-dasharray: 201.06; stroke-dashoffset: 201.06;
    transition: stroke-dashoffset 0.65s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.3s ease;
  }
  .hero.state-match .gauge-arc { stroke: var(--green); }
  .hero.state-spoof .gauge-arc { stroke: var(--red); }
  .hero.state-unknown .gauge-arc { stroke: var(--amber); }
  .gauge-txt {
    position: absolute; inset: 0; display: grid; place-items: center;
    font-size: 15px; font-weight: 800; font-variant-numeric: tabular-nums;
  }
  .gauge-meta { text-align: right; min-width: 112px; }
  .gauge-label { font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .gauge-time { font-size: 12px; color: var(--muted); margin-top: 4px; }

  /* KPI Grid */
  .kpis {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px; margin-bottom: 18px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px 18px; box-shadow: var(--shadow);
    transition: transform 0.18s ease;
  }
  .kpi:hover { transform: translateY(-2px); }
  .kpi-top { display: flex; justify-content: space-between; align-items: center; color: var(--muted); font-size: 12px; font-weight: 600; }
  .kpi-top svg { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 1.9; }
  .kpi-num { font-size: 29px; font-weight: 800; letter-spacing: -0.03em; margin-top: 7px; font-variant-numeric: tabular-nums; }
  .kpi-foot { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .kpi-bar { height: 5px; background: var(--track); border-radius: 99px; overflow: hidden; margin-top: 8px; }
  .kpi-bar i { display: block; height: 100%; width: 0%; background: var(--green); border-radius: 99px; transition: width 0.55s ease; }

  /* Main Split */
  .grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; align-items: start; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); box-shadow: var(--shadow); overflow: hidden;
  }
  .card-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 15px 18px; border-bottom: 1px solid var(--border);
  }
  .card-head h2 { font-size: 15px; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
  .search {
    padding: 7px 11px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--surface-2); font-size: 13px; color: var(--ink); outline: none; width: 195px;
  }
  .search:focus { border-color: var(--accent); }

  /* Hourly Sparkline */
  .spark-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 18px; border-bottom: 1px solid var(--row-border); background: var(--surface-2);
    font-size: 11.5px; color: var(--muted);
  }
  .spark-svg { width: 180px; height: 26px; display: block; }

  /* Table */
  .tbl-wrap { max-height: 455px; overflow: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th {
    position: sticky; top: 0; z-index: 2;
    text-align: left; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); padding: 11px 16px; background: var(--surface-2);
    border-bottom: 1px solid var(--border);
  }
  td { padding: 11px 16px; border-bottom: 1px solid var(--row-border); vertical-align: middle; }
  tr:last-child td { border-bottom: none; }
  tbody tr { transition: background 0.15s ease; }
  tbody tr:hover { background: var(--surface-2); }
  .row-new { animation: rowFade 1.4s ease forwards; }
  @keyframes rowFade { 0% { background: var(--green-soft); } 100% { background: transparent; } }

  .pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 99px; font-size: 11.5px; font-weight: 600;
  }
  .pill.green { background: var(--green-soft); color: var(--green); border: 1px solid rgba(34,197,94,0.35); }
  .pill.red { background: var(--red-soft); color: var(--red); border: 1px solid rgba(239,68,68,0.35); }
  .pill.amber { background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(245,158,11,0.35); }
  .pill.gray { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }

  .mini-bar { width: 64px; height: 6px; background: var(--track); border-radius: 99px; display: inline-block; vertical-align: middle; margin-right: 7px; overflow: hidden; }
  .mini-bar i { display: block; height: 100%; background: var(--accent); border-radius: 99px; transition: width 0.35s ease; }

  /* Side panels */
  .stack { display: flex; flex-direction: column; gap: 18px; }
  .list { padding: 8px 14px 14px; max-height: 290px; overflow-y: auto; }
  .item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 9px 8px; border-bottom: 1px solid var(--row-border);
  }
  .item.click { cursor: pointer; border-radius: 10px; transition: background 0.15s; }
  .item.click:hover { background: var(--surface-2); }
  .item.active { background: var(--accent-soft); }
  .item:last-child { border-bottom: none; }
  .avatar {
    width: 36px; height: 36px; border-radius: 50%; background: var(--accent-soft); color: var(--accent);
    font-size: 12px; font-weight: 700; display: grid; place-items: center; flex-shrink: 0;
    overflow: hidden; border: 1px solid var(--border);
  }
  .avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .item-main { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .item-name { font-size: 13.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item-sub { font-size: 12px; color: var(--muted); }
  .empty { padding: 28px 16px; text-align: center; color: var(--muted); font-size: 13px; }

  .seg { display: inline-flex; gap: 4px; background: var(--surface-2); padding: 3px; border-radius: 10px; border: 1px solid var(--border); }
  .seg button {
    border: 0; background: transparent; color: var(--muted); font-size: 11px; font-weight: 600;
    padding: 4px 8px; border-radius: 7px; cursor: pointer;
  }
  .seg button.on { background: var(--surface); color: var(--ink); box-shadow: 0 1px 3px rgba(0,0,0,0.08); }

  /* Modal & Webcam */
  .modal-bg {
    position: fixed; inset: 0; background: rgba(10,15,28,0.55); backdrop-filter: blur(5px);
    display: none; place-items: center; padding: 16px; z-index: 50;
  }
  .modal-bg.open { display: grid; animation: fadeIn 0.18s ease; }
  @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
  .modal {
    position: relative; width: 100%; max-width: 470px; background: var(--surface); border-radius: 18px;
    border: 1px solid var(--border); padding: 22px; box-shadow: 0 24px 60px rgba(0,0,0,0.26);
    max-height: 92vh; overflow-y: auto;
  }
  .modal-x {
    position: absolute; top: 14px; right: 14px; width: 32px; height: 32px; border-radius: 99px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--ink);
    font-size: 18px; line-height: 1; cursor: pointer; display: grid; place-items: center;
  }
  .tabs { display: flex; gap: 6px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .tab {
    padding: 6px 12px; border-radius: 9px; border: 1px solid transparent; background: transparent;
    color: var(--muted); font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .tab.on { background: var(--accent-soft); color: var(--accent); border-color: rgba(15,118,110,0.25); }
  .drop {
    border: 1.5px dashed var(--border); border-radius: 12px; background: var(--surface-2);
    padding: 16px; text-align: center; cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  .drop.drag { border-color: var(--accent); background: var(--accent-soft); }
  .thumbs { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 10px; }
  .thumbs img { width: 64px; height: 64px; border-radius: 10px; object-fit: cover; border: 1px solid var(--border); }
  video.cam-box { width: 100%; border-radius: 12px; background: #000; aspect-ratio: 4/3; object-fit: cover; display: block; margin-top: 8px; }
  .modal h3 { margin: 0 32px 6px 0; font-size: 17px; }
  .modal p { margin: 0 0 12px; font-size: 13px; color: var(--muted); }
  .field { margin-bottom: 12px; }
  .field label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 5px; }
  .field input[type="text"] {
    width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--surface-2); font-size: 14px; color: var(--ink);
  }
  .modal-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
  .msg { font-size: 13px; margin-top: 10px; font-weight: 600; }

  /* Toast */
  .toast {
    position: fixed; bottom: 20px; right: 20px; z-index: 80;
    background: var(--ink); color: var(--surface); padding: 10px 15px; border-radius: 12px;
    font-size: 13px; font-weight: 600; box-shadow: 0 12px 30px rgba(0,0,0,0.22);
    opacity: 0; transform: translateY(10px); pointer-events: none; transition: all 0.22s ease;
  }
  .toast.show { opacity: 1; transform: translateY(0); }

  @media (max-width: 900px) {
    .wrap { padding: 18px 12px 42px; }
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid { grid-template-columns: 1fr; }
    .hero { grid-template-columns: auto 1fr; padding: 16px; }
    .gauge-wrap { grid-column: 1 / -1; justify-content: space-between; }
    th, td { padding: 9px 10px; font-size: 12.5px; }
    .mini-bar { display: none; }
    .search { width: 100%; }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <div class="logo">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="10" r="3"/><path d="M7 18a5 5 0 0 1 10 0"/></svg>
      </div>
      <div>
        <h1>Smart Attendance Studio</h1>
        <p id="subMeta">Connecting to recognition engine...</p>
      </div>
    </div>
    <div class="actions">
      <button class="btn primary" onclick="openEnroll('enroll')">
        <svg viewBox="0 0 24 24"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><line x1="19" y1="8" x2="19" y2="14"/><line x1="22" y1="11" x2="16" y2="11"/></svg>
        Enroll / Test
      </button>
      <a class="btn" href="/export.csv">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        Export CSV
      </a>
      <button class="btn" id="reloadBtn" onclick="reloadGallery()">
        <svg id="reloadIcon" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
        Reload
      </button>
      <button class="btn icon-only" id="themeBtn" title="Toggle Dark Kiosk Mode" aria-label="Toggle theme" onclick="toggleTheme()">
        <svg viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      </button>
    </div>
  </header>

  <main>
  <section class="hero" id="heroCard" aria-live="polite">
    <div class="radar" id="heroIcon">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg>
    </div>
    <div class="hero-meta">
      <div class="eyebrow"><span class="live-dot"></span> <span id="heroBadge">Live Liveness Monitor</span></div>
      <div class="hero-title" id="heroName">Waiting for face scan...</div>
      <div class="hero-sub" id="heroSub">Point camera at a student to verify 3D liveness and mark attendance</div>
    </div>
    <div class="gauge-wrap">
      <div class="gauge">
        <svg viewBox="0 0 78 78">
          <circle class="gauge-bg" cx="39" cy="39" r="32"/>
          <circle class="gauge-arc" id="heroArc" cx="39" cy="39" r="32"/>
        </svg>
        <div class="gauge-txt" id="heroConf">--</div>
      </div>
      <div class="gauge-meta">
        <div class="gauge-label" id="heroMetricLabel">Match Score</div>
        <div class="gauge-time" id="heroTime">Standby</div>
      </div>
    </div>
  </section>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-top"><span>Present Today</span><svg viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg></div>
      <div class="kpi-num" id="kPresent">0</div>
      <div class="kpi-foot" id="kPresentRate">0% of roster</div>
      <div class="kpi-bar"><i id="kPresentBar"></i></div>
    </div>
    <div class="kpi">
      <div class="kpi-top"><span>Enrolled Roster</span><svg viewBox="0 0 24 24"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg></div>
      <div class="kpi-num" id="kEnrolled">0</div>
      <div class="kpi-foot" id="kPhotos">0 reference photos</div>
    </div>
    <div class="kpi">
      <div class="kpi-top"><span>Avg Confidence</span><svg viewBox="0 0 24 24"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg></div>
      <div class="kpi-num" id="kConf">0%</div>
      <div class="kpi-foot" id="kThresh">Threshold: 47% SFace</div>
    </div>
    <div class="kpi">
      <div class="kpi-top"><span>Spoofs Blocked</span><svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg></div>
      <div class="kpi-num" id="kSpoofs">0</div>
      <div class="kpi-foot" id="kScans">0 live scans since boot</div>
    </div>
  </section>

  <section class="grid">
    <div class="card">
      <div class="card-head">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <h2>Attendance Log</h2>
          <span class="pill gray" id="logCountPill">0</span>
          <button class="btn" id="limitBtn" style="padding:4px 10px;font-size:12px" onclick="toggleLimit()">Show All</button>
        </div>
        <input class="search" id="searchInput" type="search" placeholder="Filter by student name..." oninput="renderTable()">
      </div>
      <div class="spark-bar">
        <span id="sparkLabel">Today's check-in cadence (UTC/Local)</span>
        <svg class="spark-svg" id="sparkSvg" viewBox="0 0 180 26"></svg>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Student</th><th>Status</th><th>Confidence</th><th>Marked At</th></tr></thead>
          <tbody id="rowsBody"><tr><td colspan="4" class="empty">Loading attendance records...</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="stack">
      <div class="card">
        <div class="card-head"><h2>Today's Roster <span style="font-weight:400;font-size:12px;color:var(--muted)">(tap to filter)</span></h2><span class="pill gray" id="rosterCount">0</span></div>
        <div class="list" id="rosterList"><div class="empty">No enrolled students yet</div></div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Security &amp; Liveness</h2>
          <div style="display:flex;align-items:center;gap:6px">
            <div class="seg" id="secTabs">
              <button type="button" class="on" data-kind="all">All</button>
              <button type="button" data-kind="match">Live</button>
              <button type="button" data-kind="spoof">Spoof</button>
              <button type="button" data-kind="unknown">Unk</button>
            </div>
            <span class="pill green" id="syncBadge">Live</span>
          </div>
        </div>
        <div class="list" id="secList"><div class="empty">No scan events yet</div></div>
      </div>
    </div>
  </section>
  </main>
</div>

<div class="modal-bg" id="enrollModal" role="dialog" aria-modal="true" aria-labelledby="enrollTitle" onclick="if(event.target===this)closeEnroll()">
  <div class="modal">
    <button type="button" class="modal-x" aria-label="Close modal" onclick="closeEnroll()">&times;</button>
    <h3 id="enrollTitle">Student Enrollment &amp; Live Test</h3>
    <div class="tabs">
      <button type="button" class="tab on" id="tabEnroll" onclick="switchModalTab('enroll')">Enroll Student</button>
      <button type="button" class="tab" id="tabTest" onclick="switchModalTab('test')">Test Camera / Photo</button>
    </div>

    <div id="paneEnroll">
      <p>Upload 1-5 front-facing photos (or snap via webcam) so centroid matching rejects lookalikes reliably.</p>
      <form id="enrollForm" novalidate>
        <div class="field">
          <label for="stName">Student Full Name</label>
          <input id="stName" type="text" placeholder="e.g. Aarav Sharma" autocomplete="off">
        </div>
        <div class="field">
          <label>Reference Photos (JPG / PNG)</label>
          <div class="drop" id="dropZone" onclick="document.getElementById('stPhoto').click()">
            <div id="dropLabel" style="font-size:13px;color:var(--muted)">Click or drag &amp; drop up to 5 photos here</div>
            <div class="thumbs" id="previewThumbs"></div>
          </div>
          <input id="stPhoto" type="file" accept="image/jpeg,image/png" multiple style="display:none">
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button type="button" class="btn" id="camToggleEnroll" onclick="toggleWebcam('enroll')">Use Webcam</button>
          <button type="button" class="btn primary" id="snapEnroll" style="display:none" onclick="snapWebcamForEnroll()">Capture Photo</button>
        </div>
        <video id="camEnroll" class="cam-box" autoplay playsinline style="display:none"></video>
        <div class="msg" id="enrollMsg"></div>
        <div class="modal-foot">
          <button type="button" class="btn" onclick="closeEnroll()">Cancel</button>
          <button type="submit" class="btn primary" id="enrollSubmit">Save &amp; Enroll</button>
        </div>
      </form>
    </div>

    <div id="paneTest" style="display:none">
      <p>Run a live /recognize check using your webcam or an uploaded image to inspect match score &amp; liveness.</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px">
        <button type="button" class="btn" onclick="toggleWebcam('test')">Start / Stop Webcam</button>
        <button type="button" class="btn primary" id="snapTest" style="display:none" onclick="runWebcamTest()">Scan Now</button>
        <button type="button" class="btn" onclick="document.getElementById('testFile').click()">Upload Photo</button>
        <input id="testFile" type="file" accept="image/jpeg,image/png" style="display:none" onchange="runFileTest(this.files[0])">
      </div>
      <video id="camTest" class="cam-box" autoplay playsinline style="display:none"></video>
      <div class="msg" id="testMsg"></div>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let cachedRows = [];
let lastTopMarker = '';
let lastSeq = -1;
let showAllRows = false;
let isFetching = false;
let secFilter = 'all';
let enrollQueue = [];
let previewUrls = [];
let activeStream = null;
let lastKpi = {present: 0, enrolled: 0, conf: 0, spoofs: 0};

const ICONS = {
  idle: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg>',
  match: '<svg viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
  spoof: '<svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="9" y1="9" x2="15" y2="15"/><line x1="15" y1="9" x2="9" y2="15"/></svg>',
  unknown: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
};

(function initTheme(){
  if (localStorage.getItem('att_theme') === 'dark') document.documentElement.setAttribute('data-theme', 'dark');
})();

function toggleTheme() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  if (dark) { document.documentElement.removeAttribute('data-theme'); localStorage.setItem('att_theme', 'light'); }
  else { document.documentElement.setAttribute('data-theme', 'dark'); localStorage.setItem('att_theme', 'dark'); }
}

function showToast(text) {
  const el = document.getElementById('toast');
  el.textContent = text;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 2600);
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function fmtLocal(iso, fallbackTs) {
  if (!iso) return esc(fallbackTs || '--');
  const d = new Date(iso);
  if (isNaN(d.getTime())) return esc(fallbackTs || iso);
  const diffSec = Math.max(0, Math.round((Date.now() - d.getTime()) / 1000));
  const rel = diffSec < 60 ? `${diffSec}s ago` : (diffSec < 3600 ? `${Math.floor(diffSec / 60)}m ago` : '');
  const t = d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});
  const dt = d.toLocaleDateString([], {month:'short', day:'numeric'});
  return rel ? `${t} · ${dt} (${rel})` : `${t} · ${dt}`;
}

function fmtShortTime(iso, fallbackTs) {
  if (!iso) return esc(fallbackTs || '--');
  const d = new Date(iso);
  if (isNaN(d.getTime())) return esc(fallbackTs || iso);
  return d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});
}

function fmtUptime(sec) {
  if (!sec || sec < 60) return `${sec || 0}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m`;
  return `${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m`;
}

function initials(name) {
  return (name || '?').trim().split(/\\s+/).slice(0,2).map(w => w[0]?.toUpperCase() || '').join('') || '?';
}

function animateNum(el, fromVal, toVal, suffix = '') {
  if (fromVal === toVal) { el.textContent = `${toVal}${suffix}`; return; }
  const start = performance.now(), dur = 380;
  function step(ts) {
    const t = Math.min(1, (ts - start) / dur);
    const val = Math.round(fromVal + (toVal - fromVal) * (1 - Math.pow(1 - t, 3)));
    el.textContent = `${val}${suffix}`;
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function toggleLimit() {
  showAllRows = !showAllRows;
  document.getElementById('limitBtn').textContent = showAllRows ? 'Show 15' : 'Show All';
  renderTable(false);
}

function filterByStudent(name) {
  const inp = document.getElementById('searchInput');
  inp.value = (inp.value.trim().toLowerCase() === name.toLowerCase()) ? '' : name;
  renderTable(false);
}

function renderSparkline(rows) {
  const svg = document.getElementById('sparkSvg');
  const bins = new Array(12).fill(0);
  const now = Date.now();
  rows.forEach(r => {
    const t = new Date(r.marked_at || 0).getTime();
    if (!isNaN(t)) {
      const minsAgo = Math.floor((now - t) / 60000);
      if (minsAgo >= 0 && minsAgo < 720) {
        const idx = 11 - Math.min(11, Math.floor(minsAgo / 60));
        bins[idx]++;
      }
    }
  });
  const mx = Math.max(1, ...bins);
  svg.innerHTML = bins.map((v, i) => {
    const h = Math.max(3, Math.round((v / mx) * 22));
    const col = v > 0 ? 'var(--accent)' : 'var(--track)';
    return `<rect x="${i * 15 + 2}" y="${24 - h}" width="10" height="${h}" rx="3" fill="${col}"/>`;
  }).join('');
}

function renderTable(highlightTop = false) {
  const q = document.getElementById('searchInput').value.trim().toLowerCase();
  const filtered = q ? cachedRows.filter(r => String(r.name || '').toLowerCase().includes(q)) : cachedRows;
  const shown = showAllRows ? filtered : filtered.slice(0, 15);
  document.getElementById('logCountPill').textContent = q ? `${filtered.length} matching` : `${cachedRows.length} recent`;
  const tbody = document.getElementById('rowsBody');
  if (!shown.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="empty">No matching attendance entries</td></tr>';
    return;
  }
  tbody.innerHTML = shown.map((r, i) => {
    const pct = Math.min(100, Math.max(0, Math.round((Number(r.confidence) || 0) * 100)));
    return `<tr class="${(highlightTop && i === 0) ? 'row-new' : ''}">
      <td><strong>${esc(r.name)}</strong></td>
      <td><span class="pill green">Verified Live</span></td>
      <td><span class="mini-bar"><i style="width:${pct}%"></i></span>${pct}%</td>
      <td style="color:var(--muted);white-space:nowrap">${fmtLocal(r.marked_at)}</td>
    </tr>`;
  }).join('');
}

function renderSecurityFeed(events) {
  const secEl = document.getElementById('secList');
  const list = (events || []).filter(ev => secFilter === 'all' || ev.kind === secFilter).slice(0, 12);
  if (!list.length) {
    secEl.innerHTML = '<div class="empty">No matching verification events</div>';
    return;
  }
  secEl.innerHTML = list.map(ev => {
    const cls = ev.kind === 'match' ? 'green' : (ev.kind === 'spoof' ? 'red' : 'amber');
    const label = ev.kind === 'match' ? 'Live' : (ev.kind === 'spoof' ? 'Blocked' : 'Unknown');
    const pct = ev.confidence ? ` (${Math.round(ev.confidence * 100)}%)` : '';
    return `<div class="item">
      <div style="min-width:0">
        <div class="item-name">${esc(ev.name)}${pct}</div>
        <div class="item-sub">${esc(ev.detail)} · ${fmtShortTime(ev.iso, ev.ts)}</div>
      </div>
      <span class="pill ${cls}">${label}</span>
    </div>`;
  }).join('');
}

let cachedSecEvents = [];
document.getElementById('secTabs').addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-kind]');
  if (!btn) return;
  secFilter = btn.dataset.kind;
  document.querySelectorAll('#secTabs button').forEach(b => b.classList.toggle('on', b === btn));
  renderSecurityFeed(cachedSecEvents);
});

document.getElementById('rosterList').addEventListener('click', (e) => {
  const row = e.target.closest('.item[data-name]');
  if (row) {
    filterByStudent(row.dataset.name);
    refreshRosterSelection();
  }
});

function refreshRosterSelection() {
  const activeQ = document.getElementById('searchInput').value.trim().toLowerCase();
  document.querySelectorAll('#rosterList .item[data-name]').forEach(el => {
    el.classList.toggle('active', Boolean(activeQ && activeQ === el.dataset.name.toLowerCase()));
  });
}

async function refresh() {
  if (isFetching) return;
  isFetching = true;
  const badge = document.getElementById('syncBadge');
  try {
    const res = await fetch('/stats', {cache: 'no-store'});
    if (!res.ok) {
      badge.className = 'pill amber';
      badge.textContent = 'Retrying';
      return;
    }
    const d = await res.json();
    badge.className = 'pill green';
    badge.textContent = 'Live';

    document.getElementById('subMeta').textContent = `Storage: ${d.source} · ${d.gallery_count} photos · Uptime ${fmtUptime(d.uptime_sec)}`;

    const rate = d.enrolled_students ? Math.round((d.present_today / d.enrolled_students) * 100) : 0;
    const avgPct = Math.round((d.avg_confidence || 0) * 100);
    animateNum(document.getElementById('kPresent'), lastKpi.present, d.present_today);
    animateNum(document.getElementById('kEnrolled'), lastKpi.enrolled, d.enrolled_students);
    animateNum(document.getElementById('kConf'), lastKpi.conf, avgPct, '%');
    animateNum(document.getElementById('kSpoofs'), lastKpi.spoofs, d.counters.spoof_blocked);
    lastKpi = {present: d.present_today, enrolled: d.enrolled_students, conf: avgPct, spoofs: d.counters.spoof_blocked};

    document.getElementById('kPresentRate').textContent = `${rate}% of roster present`;
    document.getElementById('kPresentBar').style.width = `${Math.min(100, rate)}%`;
    document.getElementById('kPhotos').textContent = `${d.gallery_count} reference photos`;
    document.getElementById('kThresh').textContent = `Threshold: ${Math.round((d.match_threshold || 0.47) * 100)}% SFace`;
    document.getElementById('kScans').textContent = `${d.counters.total_scans} live scans since boot`;

    // Hero card + radial gauge
    const l = d.latest || {};
    const hero = document.getElementById('heroCard');
    hero.classList.remove('state-match', 'state-spoof', 'state-unknown');
    const confPct = l.confidence ? Math.min(100, Math.max(0, Math.round(l.confidence * 100))) : 0;
    const circ = 201.06;
    const arc = document.getElementById('heroArc');

    if (l.spoof) {
      hero.classList.add('state-spoof');
      document.getElementById('heroIcon').innerHTML = ICONS.spoof;
      document.getElementById('heroBadge').textContent = 'Spoof Attempt Blocked';
      document.getElementById('heroName').textContent = l.name || 'Spoof Blocked';
      document.getElementById('heroSub').textContent = l.spoof_reason || 'Liveness verification failed';
      document.getElementById('heroConf').textContent = 'STOP';
      document.getElementById('heroMetricLabel').textContent = 'Liveness Alert';
      arc.style.strokeDashoffset = (circ * 0.15).toFixed(1);
    } else if (l.matched) {
      hero.classList.add('state-match');
      document.getElementById('heroIcon').innerHTML = ICONS.match;
      document.getElementById('heroBadge').textContent = 'Liveness Verified · Present';
      document.getElementById('heroName').textContent = l.name;
      document.getElementById('heroSub').textContent = '3D liveness & centroid match confirmed · Synced';
      document.getElementById('heroConf').textContent = confPct + '%';
      document.getElementById('heroMetricLabel').textContent = 'Match Score';
      arc.style.strokeDashoffset = (circ * (1 - confPct / 100)).toFixed(1);
    } else if (l.name && l.name !== 'Waiting...') {
      hero.classList.add('state-unknown');
      document.getElementById('heroIcon').innerHTML = ICONS.unknown;
      document.getElementById('heroBadge').textContent = 'Unrecognized Face';
      document.getElementById('heroName').textContent = l.name;
      document.getElementById('heroSub').textContent = 'Face detected, did not pass identity threshold';
      document.getElementById('heroConf').textContent = confPct ? confPct + '%' : '--';
      document.getElementById('heroMetricLabel').textContent = 'Best Score';
      arc.style.strokeDashoffset = (circ * (1 - confPct / 100)).toFixed(1);
    } else {
      document.getElementById('heroIcon').innerHTML = ICONS.idle;
      document.getElementById('heroBadge').textContent = 'Live Liveness Monitor';
      document.getElementById('heroName').textContent = 'Waiting for face scan...';
      document.getElementById('heroSub').textContent = 'Point camera at a student to verify 3D liveness and mark attendance';
      document.getElementById('heroConf').textContent = '--';
      document.getElementById('heroMetricLabel').textContent = 'Match Score';
      arc.style.strokeDashoffset = circ;
    }
    document.getElementById('heroTime').textContent = (l.iso || l.ts) ? fmtShortTime(l.iso, l.ts) : 'Standby';

    const newRows = d.rows || [];
    const topMarker = newRows.length ? `${newRows[0].name}|${newRows[0].marked_at}` : '';
    const hasNewRow = Boolean(lastTopMarker && topMarker && topMarker !== lastTopMarker);
    lastTopMarker = topMarker;
    cachedRows = newRows;
    renderSparkline(newRows);
    renderTable(hasNewRow);

    // Roster with student photo thumbnails
    const activeQ = document.getElementById('searchInput').value.trim().toLowerCase();
    document.getElementById('rosterCount').textContent = `${d.present_today}/${d.enrolled_students}`;
    const rosterEl = document.getElementById('rosterList');
    if (!d.roster || !d.roster.length) {
      rosterEl.innerHTML = '<div class="empty">No enrolled students yet. Click Enroll / Test above.</div>';
    } else {
      rosterEl.innerHTML = d.roster.map(s => {
        const isAct = activeQ && activeQ === String(s.name || '').toLowerCase();
        const avHtml = s.has_thumb
          ? `<img src="/student_photo/${encodeURIComponent(s.name)}" alt="" onerror="this.remove()">`
          : esc(initials(s.name));
        return `<div class="item click ${isAct ? 'active' : ''}" data-name="${esc(s.name)}">
        <div class="item-main">
          <div class="avatar">${avHtml}</div>
          <div style="min-width:0">
            <div class="item-name">${esc(s.name)}</div>
            <div class="item-sub">${s.photos} photo${s.photos === 1 ? '' : 's'}</div>
          </div>
        </div>
        <span class="pill ${s.present ? 'green' : 'gray'}">${s.present ? 'Present' : 'Waiting'}</span>
      </div>`;
      }).join('');
    }

    cachedSecEvents = d.security_events || [];
    renderSecurityFeed(cachedSecEvents);
    lastSeq = l.seq ?? lastSeq;
  } catch (e) {
    badge.className = 'pill red';
    badge.textContent = 'Offline';
  } finally {
    isFetching = false;
  }
}

async function reloadGallery() {
  const icon = document.getElementById('reloadIcon');
  icon.classList.add('spin');
  try {
    const r = await fetch('/reload', {method: 'POST'});
    const j = await r.json();
    showToast(`Reloaded ${j.gallery_count} photos (${j.source})`);
  } catch (e) { showToast('Reload failed'); }
  await refresh();
  icon.classList.remove('spin');
}

function clearPreviews() {
  previewUrls.forEach(u => URL.revokeObjectURL(u));
  previewUrls = [];
  document.getElementById('previewThumbs').innerHTML = '';
}

function setEnrollFiles(fileList) {
  clearPreviews();
  enrollQueue = Array.from(fileList || []).filter(f => f && f.type && f.type.startsWith('image/')).slice(0, 5);
  const lbl = document.getElementById('dropLabel');
  const box = document.getElementById('previewThumbs');
  if (!enrollQueue.length) {
    lbl.textContent = 'Click or drag & drop up to 5 photos here';
    return;
  }
  lbl.textContent = `${enrollQueue.length} photo${enrollQueue.length > 1 ? 's' : ''} ready to enroll`;
  enrollQueue.forEach(f => {
    const u = URL.createObjectURL(f);
    previewUrls.push(u);
    const img = document.createElement('img');
    img.src = u;
    box.appendChild(img);
  });
}

function stopWebcam() {
  if (activeStream) {
    activeStream.getTracks().forEach(t => t.stop());
    activeStream = null;
  }
  ['camEnroll', 'camTest'].forEach(id => { const v = document.getElementById(id); v.srcObject = null; v.style.display = 'none'; });
  ['snapEnroll', 'snapTest'].forEach(id => { document.getElementById(id).style.display = 'none'; });
}

async function toggleWebcam(mode) {
  const vid = document.getElementById(mode === 'enroll' ? 'camEnroll' : 'camTest');
  const snapBtn = document.getElementById(mode === 'enroll' ? 'snapEnroll' : 'snapTest');
  if (activeStream && vid.style.display === 'block') {
    stopWebcam();
    return;
  }
  stopWebcam();
  try {
    activeStream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'user', width: 640, height: 480}});
    vid.srcObject = activeStream;
    vid.style.display = 'block';
    snapBtn.style.display = 'inline-flex';
  } catch (e) {
    showToast('Camera permission denied or unavailable');
  }
}

function grabVideoBlob(vidEl) {
  const c = document.createElement('canvas');
  c.width = vidEl.videoWidth || 640;
  c.height = vidEl.videoHeight || 480;
  c.getContext('2d').drawImage(vidEl, 0, 0, c.width, c.height);
  return new Promise(res => c.toBlob(b => res(b), 'image/jpeg', 0.9));
}

async function snapWebcamForEnroll() {
  const blob = await grabVideoBlob(document.getElementById('camEnroll'));
  if (!blob) return;
  const f = new File([blob], `webcam_${Date.now()}.jpg`, {type: 'image/jpeg'});
  const next = enrollQueue.concat([f]).slice(0, 5);
  setEnrollFiles(next);
}

async function sendTestBlob(blob) {
  const msg = document.getElementById('testMsg');
  msg.style.color = 'var(--muted)';
  msg.textContent = 'Running YuNet + SFace check...';
  const t0 = performance.now();
  const fd = new FormData();
  fd.append('file', blob, 'probe.jpg');
  try {
    const r = await fetch('/recognize?probe=1', {method: 'POST', body: fd});
    const j = await r.json();
    const ms = Math.round(performance.now() - t0);
    const lv = (j.liveness_score !== undefined) ? ` · ${Math.round(j.liveness_score * 100)}% live` : '';
    if (!j.detected) {
      msg.style.color = 'var(--amber)';
      msg.textContent = `No face detected (${ms}ms).`;
    } else if (j.spoof) {
      msg.style.color = 'var(--red)';
      msg.textContent = `Blocked: ${j.spoof_reason}${lv} (${ms}ms)`;
    } else if (j.matched) {
      msg.style.color = 'var(--green)';
      msg.textContent = `Matched ${j.name} (${Math.round(j.confidence * 100)}% ID${lv}, ${ms}ms)`;
    } else {
      msg.style.color = 'var(--amber)';
      msg.textContent = `${j.name} (${Math.round((j.confidence || 0) * 100)}% ID${lv}, ${ms}ms)`;
    }
  } catch (e) {
    msg.style.color = 'var(--red)';
    msg.textContent = 'Test request failed.';
  }
}

async function runWebcamTest() {
  const blob = await grabVideoBlob(document.getElementById('camTest'));
  if (blob) await sendTestBlob(blob);
}
function runFileTest(file) { if (file) sendTestBlob(file); }

function switchModalTab(tab) {
  stopWebcam();
  document.getElementById('tabEnroll').classList.toggle('on', tab === 'enroll');
  document.getElementById('tabTest').classList.toggle('on', tab === 'test');
  document.getElementById('paneEnroll').style.display = tab === 'enroll' ? 'block' : 'none';
  document.getElementById('paneTest').style.display = tab === 'test' ? 'block' : 'none';
}

function openEnroll(tab = 'enroll') {
  document.getElementById('enrollMsg').textContent = '';
  document.getElementById('testMsg').textContent = '';
  document.getElementById('enrollForm').reset();
  setEnrollFiles([]);
  switchModalTab(tab);
  document.getElementById('enrollModal').classList.add('open');
  setTimeout(() => document.getElementById('stName').focus(), 50);
}
function closeEnroll() {
  stopWebcam();
  clearPreviews();
  document.getElementById('enrollModal').classList.remove('open');
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.getElementById('enrollModal').classList.contains('open')) closeEnroll();
});
document.getElementById('stPhoto').addEventListener('change', (e) => setEnrollFiles(e.target.files));
const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', (e) => {
  e.preventDefault(); dz.classList.remove('drag');
  if (e.dataTransfer.files && e.dataTransfer.files.length) setEnrollFiles(e.dataTransfer.files);
});

document.getElementById('enrollForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('enrollSubmit');
  const msg = document.getElementById('enrollMsg');
  const nm = document.getElementById('stName').value.trim();
  if (!nm) { msg.style.color = 'var(--red)'; msg.textContent = 'Please enter the student name.'; return; }
  if (!enrollQueue.length) { msg.style.color = 'var(--red)'; msg.textContent = 'Please select or capture at least one photo.'; return; }
  btn.disabled = true;
  let okCount = 0, lastErr = '', savedTo = '';
  for (let i = 0; i < enrollQueue.length; i++) {
    msg.style.color = 'var(--muted)';
    msg.textContent = `Enrolling photo ${i + 1} of ${enrollQueue.length}...`;
    const fd = new FormData();
    fd.append('name', nm);
    fd.append('photo', enrollQueue[i]);
    try {
      const r = await fetch('/enroll', {method: 'POST', body: fd});
      const j = await r.json();
      if (r.ok && j.ok) { okCount++; savedTo = j.saved_to; }
      else lastErr = j.error || 'Failed';
    } catch (err) { lastErr = 'Network error'; }
  }
  if (okCount > 0) {
    msg.style.color = 'var(--green)';
    msg.textContent = `Enrolled ${okCount}/${enrollQueue.length} photo(s) for ${nm} (${savedTo}).`;
    showToast(`${nm} enrolled (${okCount} photo${okCount > 1 ? 's' : ''})`);
    await refresh();
    if (okCount === enrollQueue.length) setTimeout(closeEnroll, 1000);
  } else {
    msg.style.color = 'var(--red)';
    msg.textContent = lastErr || 'Enrollment failed.';
  }
  btn.disabled = false;
});

refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML
