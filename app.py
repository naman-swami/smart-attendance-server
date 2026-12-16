"""
Cloud Smart Attendance Server v3.0 (FastAPI + OpenCV YuNet/SFace + Supabase)

Works out-of-the-box on Render, Hugging Face Spaces (Docker, port 7860),
and locally for testing.

Environment variables (for Supabase):
  SUPABASE_URL    e.g. https://xxxx.supabase.co
  SUPABASE_KEY    Supabase service_role or anon key (with RLS policy configured)
  SUPABASE_BUCKET Storage bucket name (default: student-photos)
  MATCH_THRESHOLD SFace cosine threshold (default: 0.363)
  LOG_COOLDOWN    Seconds between duplicate logs per student (default: 30)
"""

import csv
import io
import os
import re
import struct
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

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
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.47"))
MULTI_PHOTO_FLOOR = float(os.environ.get("MULTI_PHOTO_FLOOR", "0.40"))
LOG_COOLDOWN = float(os.environ.get("LOG_COOLDOWN", "30"))

LOCAL_PIC_DIR = os.path.join(BASE_DIR, "..", "pic")

app = FastAPI(title="Smart Attendance Cloud Server v3.0")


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
        self.started_at = time.time()
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 240), 0.6, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        self.gallery: list[dict[str, Any]] = []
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
        self.prev_ambient: dict[str, Any] | None = None
        self.source_mode = "uninitialized"
        self.reload_gallery()

    def _record_security_event(
        self,
        kind: str,
        name: str,
        detail: str,
        confidence: float = 0.0,
    ) -> None:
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
        del self.security_events[40:]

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

    def enroll_student_photo(self, name: str, raw: bytes, filename: str = "photo.jpg") -> dict[str, Any]:
        clean_name = re.sub(r"[^A-Za-z0-9 _\-]", "", name).strip()
        if not clean_name:
            return {"ok": False, "error": "Please enter a valid student name."}

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "error": "Invalid image file. Upload a JPG or PNG photo."}

        feat = self._extract_feature(img)
        if feat is None:
            return {"ok": False, "error": "No clear face detected in the photo. Please use a front-facing photo."}

        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".jpg"
        stamp = int(time.time())
        saved_to = "memory"

        if SUPABASE_URL and SUPABASE_KEY:
            storage_path = f"{clean_name}/enroll_{stamp}{ext}"
            upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{storage_path}"
            ctype = "image/png" if ext == ".png" else "image/jpeg"
            try:
                r = requests.post(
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

        self.gallery.append({"name": clean_name, "student_id": None, "feature": feat})
        return {
            "ok": True,
            "name": clean_name,
            "saved_to": saved_to,
            "gallery_count": len(self.gallery),
        }

    def _write_attendance(self, name: str, student_id: Any, score: float) -> bool:
        now = time.time()
        if now - self.last_logged.get(name, 0.0) < LOG_COOLDOWN:
            return False
        self.last_logged[name] = now
        ts_iso = datetime.now(timezone.utc).isoformat()

        entry = {"name": name, "confidence": round(score, 3), "marked_at": ts_iso}
        self.recent_memory_logs.insert(0, entry)
        del self.recent_memory_logs[100:]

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
        per_student: dict[str, dict[str, Any]] = {}
        overall_best = -1.0
        for ref in self.gallery:
            score = float(self.recognizer.match(feat, ref["feature"], cv2.FaceRecognizerSF_FR_COSINE))
            if score > overall_best:
                overall_best = score
            st = per_student.setdefault(ref["name"], {"id": ref["student_id"], "scores": []})
            st["scores"].append(score)

        if not per_student:
            return "Unknown", None, overall_best

        ranked: list[tuple[float, str, Any, list[float]]] = []
        for nm, info in per_student.items():
            sc = sorted(info["scores"], reverse=True)
            ranked.append((sc[0], nm, info["id"], sc))
        ranked.sort(key=lambda t: t[0], reverse=True)

        top_score, top_name, top_id, top_scores = ranked[0]
        if top_score < MATCH_THRESHOLD:
            return "Unknown", None, top_score

        # Multi-photo consensus reduces accidental 1-frame family/sibling false positives
        if len(top_scores) >= 2 and (0.5 * (top_scores[0] + top_scores[1])) < MULTI_PHOTO_FLOOR:
            return "Unknown", None, top_score

        # Margin check when multiple distinct students are enrolled
        if len(ranked) >= 2 and (top_score - ranked[1][0]) < 0.045:
            return "Unknown", None, top_score

        return top_name, top_id, top_score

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

        self.stats_counters["total_scans"] += 1
        face = faces[0]
        box = [int(v) for v in face[:4]]
        if box[2] < 32 or box[3] < 32:
            return {"detected": True, "matched": False, "liveness": False, "spoof": False, "name": "Move Closer", "confidence": 0.0, "logged": False, "box": box, "img_w": w, "img_h": h, "ts": ts_str}
        qm = self._face_quality_metrics(img, face)
        ts_str = time.strftime("%H:%M:%S")
        if qm["glare"] > 0.15:
            self.stats_counters["spoof_blocked"] += 1
            self._update_latest("Spoof: Screen Glare", False, False, True, "Screen reflection/glare detected", 0.0, ts_str)
            self._record_security_event("spoof", "Spoof Blocked", "Screen reflection/glare detected")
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
            if matched:
                self.stats_counters["verified_scans"] += 1
                self._record_security_event("match", best_name, "Attendance marked" if logged else "Verified live", best_score)
            else:
                self.stats_counters["unknown_faces"] += 1
                self._record_security_event("unknown", "Unknown Face", "Not in enrolled roster", max(0.0, best_score))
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
        if box[2] < 32 or box[3] < 32:
            return {"detected": True, "matched": False, "liveness": False, "spoof": False, "name": "Move Closer", "confidence": 0.0, "logged": False, "box": box, "img_w": w, "img_h": h, "ts": ts_str}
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
            self.stats_counters["total_scans"] += 1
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

        self.stats_counters["total_scans"] += 1
        feat = self.recognizer.feature(aligned)
        best_name, best_id, best_score = self._match_feature(feat)
        matched = best_name != "Unknown"
        logged = self._write_attendance(best_name, best_id, best_score) if matched else False
        if matched:
            self.stats_counters["verified_scans"] += 1
            self._record_security_event("match", best_name, "Attendance marked" if logged else "Live identity confirmed", best_score)
        else:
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

        self.stats_counters["total_scans"] += 1
        if spoof_reason:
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
            self.stats_counters["verified_scans"] += 1
            self._record_security_event("match", best_name, "Burst liveness verified", best_score)
        else:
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
                r = requests.get(
                    f"{SUPABASE_URL}/rest/v1/attendance?select=name,confidence,marked_at&order=marked_at.desc&limit={limit}",
                    headers=sb_headers(),
                    timeout=6,
                )
                if r.status_code == 200:
                    return r.json()
            except Exception as exc:
                print("Supabase attendance fetch warning:", exc)
        return self.recent_memory_logs[:limit]

    def get_dashboard_stats(self) -> dict[str, Any]:
        rows = self.get_attendance_rows(limit=100)
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_rows = [r for r in rows if str(r.get("marked_at", "")).startswith(today_prefix)]
        present_map: dict[str, dict[str, Any]] = {}
        for r in today_rows:
            nm = r.get("name", "")
            if nm and nm not in present_map:
                present_map[nm] = r

        unique_enrolled = sorted({g["name"] for g in self.gallery})
        roster = []
        for nm in unique_enrolled:
            hit = present_map.get(nm)
            roster.append(
                {
                    "name": nm,
                    "present": hit is not None,
                    "confidence": hit.get("confidence") if hit else None,
                    "marked_at": hit.get("marked_at") if hit else None,
                    "photos": sum(1 for g in self.gallery if g["name"] == nm),
                }
            )

        confs = [float(r["confidence"]) for r in rows if r.get("confidence") is not None]
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

        return {
            "source": self.source_mode,
            "uptime_sec": int(time.time() - self.started_at),
            "gallery_count": len(self.gallery),
            "enrolled_students": len(unique_enrolled),
            "present_today": len(present_map),
            "avg_confidence": avg_conf,
            "counters": self.stats_counters,
            "latest": self.latest_result,
            "roster": roster,
            "rows": rows[:50],
            "security_events": self.security_events[:15],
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


@app.get("/stats")
def stats():
    return engine.get_dashboard_stats()


@app.post("/enroll")
async def enroll(name: str = Form(...), photo: UploadFile = File(...)):
    raw = await photo.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "Empty photo upload."}, status_code=400)
    res = engine.enroll_student_photo(name, raw, photo.filename or "photo.jpg")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.get("/export.csv")
def export_csv():
    rows = engine.get_attendance_rows(limit=500)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Name", "Confidence", "Marked At (UTC)"])
    for r in rows:
        writer.writerow([r.get("name", ""), r.get("confidence", ""), r.get("marked_at", "")])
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
    return {"status": "ok", "source": engine.source_mode, "gallery_count": count}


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
    --accent: #0f766e;
    --accent-soft: #e6f4f1;
    --green: #15803d;
    --green-soft: #e7f7ed;
    --red: #b91c1c;
    --red-soft: #fdecec;
    --amber: #b45309;
    --amber-soft: #fef4e4;
    --shadow: 0 1px 2px rgba(23, 23, 23, 0.04), 0 8px 24px rgba(23, 23, 23, 0.04);
    --radius: 16px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 28px 20px 56px; }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 24px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 40px; height: 40px; border-radius: 12px;
    background: var(--ink); color: #fff;
    display: grid; place-items: center;
    box-shadow: 0 4px 12px rgba(23,23,23,0.16);
  }
  .brand h1 { font-size: 20px; font-weight: 700; margin: 0; letter-spacing: -0.02em; }
  .brand p { font-size: 13px; color: var(--muted); margin: 2px 0 0; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

  .btn {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 9px 14px; border-radius: 10px; font-size: 13px; font-weight: 600;
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    cursor: pointer; text-decoration: none; transition: all 0.18s ease;
  }
  .btn:hover { background: var(--surface-2); border-color: #d4cfc5; transform: translateY(-1px); }
  .btn:active { transform: translateY(0); }
  .btn.primary { background: var(--ink); color: #fff; border-color: var(--ink); }
  .btn.primary:hover { background: #2b2b2b; }
  .btn svg { width: 15px; height: 15px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
  .spin { animation: spin 0.9s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Live Recognition Hero */
  .hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    box-shadow: var(--shadow);
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 20px;
    align-items: center;
    margin-bottom: 20px;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
  }
  .hero.state-match { border-color: #86efac; box-shadow: 0 8px 28px rgba(21,128,61,0.08); }
  .hero.state-spoof { border-color: #fca5a5; box-shadow: 0 8px 28px rgba(185,28,28,0.10); animation: shake 0.4s ease; }
  .hero.state-unknown { border-color: #fcd34d; }
  @keyframes shake {
    0%,100% { transform: translateX(0); }
    25% { transform: translateX(-4px); }
    75% { transform: translateX(4px); }
  }

  .radar {
    position: relative; width: 58px; height: 58px; border-radius: 50%;
    display: grid; place-items: center; background: var(--accent-soft); color: var(--accent);
  }
  .radar::after {
    content: ""; position: absolute; inset: -5px; border-radius: 50%;
    border: 2px solid currentColor; opacity: 0.35;
    animation: pulseRing 2.2s cubic-bezier(0.2, 0.8, 0.2, 1) infinite;
  }
  @keyframes pulseRing {
    0% { transform: scale(0.92); opacity: 0.55; }
    100% { transform: scale(1.28); opacity: 0; }
  }
  .hero.state-match .radar { background: var(--green-soft); color: var(--green); }
  .hero.state-spoof .radar { background: var(--red-soft); color: var(--red); }
  .hero.state-unknown .radar { background: var(--amber-soft); color: var(--amber); }
  .radar svg { width: 26px; height: 26px; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }

  .hero-meta { min-width: 0; }
  .eyebrow {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted);
  }
  .live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); animation: blink 1.6s ease-in-out infinite; }
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .hero-title { font-size: 24px; font-weight: 700; letter-spacing: -0.025em; margin: 4px 0 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hero-sub { font-size: 13px; color: var(--muted); }

  .conf-box { min-width: 170px; text-align: right; }
  .conf-val { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .conf-bar { height: 7px; background: #edeae3; border-radius: 99px; overflow: hidden; margin-top: 6px; }
  .conf-fill { height: 100%; width: 0%; border-radius: 99px; background: var(--accent); transition: width 0.55s cubic-bezier(0.22,1,0.36,1), background 0.3s ease; }
  .hero.state-match .conf-fill { background: var(--green); }
  .hero.state-spoof .conf-fill { background: var(--red); }
  .hero.state-unknown .conf-fill { background: var(--amber); }

  /* KPI Grid */
  .kpis {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px; margin-bottom: 20px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px 18px; box-shadow: var(--shadow);
  }
  .kpi-top { display: flex; justify-content: space-between; align-items: center; color: var(--muted); font-size: 12px; font-weight: 600; }
  .kpi-top svg { width: 16px; height: 16px; stroke: currentColor; fill: none; stroke-width: 1.9; }
  .kpi-num { font-size: 28px; font-weight: 700; letter-spacing: -0.03em; margin-top: 8px; font-variant-numeric: tabular-nums; }
  .kpi-foot { font-size: 12px; color: var(--muted); margin-top: 4px; }

  /* Main Split */
  .grid { display: grid; grid-template-columns: 1.6fr 1fr; gap: 18px; align-items: start; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); box-shadow: var(--shadow); overflow: hidden;
  }
  .card-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 16px 20px; border-bottom: 1px solid var(--border);
  }
  .card-head h2 { font-size: 15px; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
  .search {
    padding: 7px 11px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--surface-2); font-size: 13px; color: var(--ink); outline: none; width: 190px;
  }
  .search:focus { border-color: var(--ink); background: #fff; }

  /* Table */
  .tbl-wrap { max-height: 460px; overflow: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th {
    position: sticky; top: 0; z-index: 2;
    text-align: left; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); padding: 11px 16px; background: var(--surface-2);
    border-bottom: 1px solid var(--border);
  }
  td { padding: 11px 16px; border-bottom: 1px solid #f0ede7; vertical-align: middle; }
  tr:last-child td { border-bottom: none; }
  tbody tr { transition: background 0.15s ease; }
  tbody tr:hover { background: var(--surface-2); }
  .row-new { animation: rowFade 0.6s ease; background: #f3fbf6; }
  @keyframes rowFade { from { background: var(--green-soft); } to { background: #f3fbf6; } }

  .pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 99px; font-size: 11.5px; font-weight: 600;
  }
  .pill.green { background: var(--green-soft); color: var(--green); border: 1px solid #bbf7d0; }
  .pill.red { background: var(--red-soft); color: var(--red); border: 1px solid #fecaca; }
  .pill.amber { background: var(--amber-soft); color: var(--amber); border: 1px solid #fde68a; }
  .pill.gray { background: #efede8; color: var(--muted); border: 1px solid #e2dfd7; }

  .mini-bar { width: 64px; height: 6px; background: #edeae3; border-radius: 99px; display: inline-block; vertical-align: middle; margin-right: 7px; overflow: hidden; }
  .mini-bar i { display: block; height: 100%; background: var(--accent); border-radius: 99px; }

  /* Side panels */
  .stack { display: flex; flex-direction: column; gap: 18px; }
  .list { padding: 8px 14px 14px; max-height: 290px; overflow-y: auto; }
  .item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 8px; border-bottom: 1px solid #f2efe9;
  }
  .item.click { cursor: pointer; border-radius: 10px; transition: background 0.15s; }
  .item.click:hover { background: var(--surface-2); }
  .item.active { background: var(--accent-soft); }
  .item:last-child { border-bottom: none; }
  .avatar {
    width: 32px; height: 32px; border-radius: 50%; background: #efede8; color: var(--ink);
    font-size: 12px; font-weight: 700; display: grid; place-items: center; flex-shrink: 0;
  }
  .item-main { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .item-name { font-size: 13.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item-sub { font-size: 12px; color: var(--muted); }
  .empty { padding: 28px 16px; text-align: center; color: var(--muted); font-size: 13px; }
  .thresh-wrap { position: relative; }
  .thresh-mark { position: absolute; left: 36%; top: -2px; bottom: -2px; width: 2px; background: var(--ink); opacity: 0.35; }

  /* Modal */
  .modal-bg {
    position: fixed; inset: 0; background: rgba(23,23,23,0.45); backdrop-filter: blur(4px);
    display: none; place-items: center; padding: 16px; z-index: 50;
  }
  .modal-bg.open { display: grid; }
  .modal {
    position: relative; width: 100%; max-width: 430px; background: var(--surface); border-radius: 18px;
    border: 1px solid var(--border); padding: 22px; box-shadow: 0 24px 60px rgba(0,0,0,0.18);
  }
  .modal-x {
    position: absolute; top: 14px; right: 14px; width: 32px; height: 32px; border-radius: 99px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--ink);
    font-size: 18px; line-height: 1; cursor: pointer; display: grid; place-items: center;
  }
  .drop {
    border: 1.5px dashed #cfc9bd; border-radius: 12px; background: var(--surface-2);
    padding: 16px; text-align: center; cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  .drop.drag { border-color: var(--accent); background: var(--accent-soft); }
  .drop img { max-width: 120px; max-height: 120px; border-radius: 10px; margin-top: 10px; object-fit: cover; border: 1px solid var(--border); }
  .modal h3 { margin: 0 32px 6px 0; font-size: 17px; }
  .modal p { margin: 0 0 16px; font-size: 13px; color: var(--muted); }
  .field { margin-bottom: 14px; }
  .field label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 5px; }
  .field input[type="text"] {
    width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--surface-2); font-size: 14px; color: var(--ink);
  }
  .modal-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; }
  .msg { font-size: 13px; margin-top: 10px; font-weight: 600; }

  @media (max-width: 900px) {
    .wrap { padding: 18px 12px 42px; }
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid { grid-template-columns: 1fr; }
    .hero { grid-template-columns: auto 1fr; padding: 16px; }
    .conf-box { grid-column: 1 / -1; text-align: left; }
    th, td { padding: 9px 10px; font-size: 12.5px; }
    .mini-bar { display: none; }
    .search { width: 100%; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <div class="logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="10" r="3"/><path d="M7 18a5 5 0 0 1 10 0"/></svg>
      </div>
      <div>
        <h1>Smart Attendance Studio</h1>
        <p id="subMeta">Connecting to recognition engine...</p>
      </div>
    </div>
    <div class="actions">
      <button class="btn primary" onclick="openEnroll()">
        <svg viewBox="0 0 24 24"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><line x1="19" y1="8" x2="19" y2="14"/><line x1="22" y1="11" x2="16" y2="11"/></svg>
        Enroll Student
      </button>
      <a class="btn" href="/export.csv">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        Export CSV
      </a>
      <button class="btn" id="reloadBtn" onclick="reloadGallery()">
        <svg id="reloadIcon" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
        Reload Photos
      </button>
    </div>
  </header>

  <main>
  <section class="hero" id="heroCard">
    <div class="radar" id="heroIcon">
      <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg>
    </div>
    <div class="hero-meta">
      <div class="eyebrow"><span class="live-dot"></span> <span id="heroBadge">Live Liveness Monitor</span></div>
      <div class="hero-title" id="heroName">Waiting for face scan...</div>
      <div class="hero-sub" id="heroSub">Point camera at a student to verify liveness and mark attendance</div>
    </div>
    <div class="conf-box">
      <div class="item-sub" style="font-weight:600">Match Confidence</div>
      <div class="conf-val" id="heroConf">--</div>
      <div class="item-sub" id="heroTime">Standby</div>
      <div class="conf-bar thresh-wrap"><div class="conf-fill" id="heroFill"></div><div class="thresh-mark" style="left:47%" title="Match threshold 47%"></div></div>
    </div>
  </section>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-top"><span>Present Today</span><svg viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg></div>
      <div class="kpi-num" id="kPresent">0</div>
      <div class="kpi-foot" id="kPresentRate">0% of roster</div>
    </div>
    <div class="kpi">
      <div class="kpi-top"><span>Enrolled Roster</span><svg viewBox="0 0 24 24"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg></div>
      <div class="kpi-num" id="kEnrolled">0</div>
      <div class="kpi-foot" id="kPhotos">0 reference photos</div>
    </div>
    <div class="kpi">
      <div class="kpi-top"><span>Avg Confidence</span><svg viewBox="0 0 24 24"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg></div>
      <div class="kpi-num" id="kConf">0%</div>
      <div class="kpi-foot">Threshold: 47% SFace</div>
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
        <div class="card-head"><h2>Security &amp; Liveness Feed</h2><span class="pill green" id="syncBadge">Live</span></div>
        <div class="list" id="secList"><div class="empty">No scan events yet</div></div>
      </div>
    </div>
  </section>
  </main>
</div>

<div class="modal-bg" id="enrollModal" role="dialog" aria-modal="true" aria-labelledby="enrollTitle" onclick="if(event.target===this)closeEnroll()">
  <div class="modal">
    <button type="button" class="modal-x" aria-label="Close modal" onclick="closeEnroll()">&times;</button>
    <h3 id="enrollTitle">Enroll New Student</h3>
    <p>Upload a clear, well-lit front-facing photo. The face embedding is added immediately.</p>
    <form id="enrollForm">
      <div class="field">
        <label for="stName">Student Full Name</label>
        <input id="stName" type="text" placeholder="e.g. Aarav Sharma" required>
      </div>
      <div class="field">
        <label for="stPhoto">Face Photo (JPG / PNG)</label>
        <div class="drop" id="dropZone" onclick="document.getElementById('stPhoto').click()">
          <div id="dropLabel" style="font-size:13px;color:var(--muted)">Click or drag &amp; drop student photo here</div>
          <img id="previewImg" alt="Preview" style="display:none">
        </div>
        <input id="stPhoto" type="file" accept="image/jpeg,image/png" required style="display:none">
      </div>
      <div class="msg" id="enrollMsg"></div>
      <div class="modal-foot">
        <button type="button" class="btn" onclick="closeEnroll()">Cancel</button>
        <button type="submit" class="btn primary" id="enrollSubmit">Save &amp; Enroll</button>
      </div>
    </form>
  </div>
</div>

<script>
let cachedRows = [];
let lastSeq = -1;
let showAllRows = false;
let isFetching = false;
let lastSyncMs = Date.now();

const ICONS = {
  idle: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg>',
  match: '<svg viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
  spoof: '<svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="9" y1="9" x2="15" y2="15"/><line x1="15" y1="9" x2="9" y2="15"/></svg>',
  unknown: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
};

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

function initials(name) {
  return (name || '?').trim().split(/\s+/).slice(0,2).map(w => w[0]?.toUpperCase() || '').join('') || '?';
}

function toggleLimit() {
  showAllRows = !showAllRows;
  document.getElementById('limitBtn').textContent = showAllRows ? 'Show 15' : 'Show All';
  renderTable();
}

function filterByStudent(name) {
  const inp = document.getElementById('searchInput');
  inp.value = (inp.value.trim().toLowerCase() === name.toLowerCase()) ? '' : name;
  renderTable();
}

function renderTable() {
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
    return `<tr class="${i === 0 ? 'row-new' : ''}">
      <td><strong>${esc(r.name)}</strong></td>
      <td><span class="pill green">Verified Live</span></td>
      <td><span class="mini-bar"><i style="width:${pct}%"></i></span>${pct}%</td>
      <td style="color:var(--muted);white-space:nowrap">${fmtLocal(r.marked_at)}</td>
    </tr>`;
  }).join('');
}

async function refresh() {
  if (isFetching) return;
  isFetching = true;
  try {
    const res = await fetch('/stats', {cache: 'no-store'});
    if (!res.ok) return;
    const d = await res.json();
    lastSyncMs = Date.now();

    document.getElementById('subMeta').textContent = `Storage: ${d.source} · ${d.gallery_count} photos indexed · Live sync`;
    document.getElementById('syncBadge').textContent = 'Synced just now';
    document.getElementById('kPresent').textContent = d.present_today;
    const rate = d.enrolled_students ? Math.round((d.present_today / d.enrolled_students) * 100) : 0;
    document.getElementById('kPresentRate').textContent = `${rate}% of roster present`;
    document.getElementById('kEnrolled').textContent = d.enrolled_students;
    document.getElementById('kPhotos').textContent = `${d.gallery_count} reference photos`;
    document.getElementById('kConf').textContent = `${Math.round((d.avg_confidence || 0) * 100)}%`;
    document.getElementById('kSpoofs').textContent = d.counters.spoof_blocked;
    document.getElementById('kScans').textContent = `${d.counters.total_scans} live scans since boot`;

    // Hero card
    const l = d.latest || {};
    const hero = document.getElementById('heroCard');
    hero.classList.remove('state-match', 'state-spoof', 'state-unknown');
    const confPct = l.confidence ? Math.min(100, Math.max(0, Math.round(l.confidence * 100))) : 0;

    if (l.spoof) {
      hero.classList.add('state-spoof');
      document.getElementById('heroIcon').innerHTML = ICONS.spoof;
      document.getElementById('heroBadge').textContent = 'Spoof Attempt Blocked';
      document.getElementById('heroName').textContent = l.name || 'Spoof Blocked';
      document.getElementById('heroSub').textContent = l.spoof_reason || 'Liveness verification failed';
      document.getElementById('heroConf').textContent = 'BLOCKED';
      document.getElementById('heroFill').style.width = '100%';
    } else if (l.matched) {
      hero.classList.add('state-match');
      document.getElementById('heroIcon').innerHTML = ICONS.match;
      document.getElementById('heroBadge').textContent = 'Liveness Verified · Present';
      document.getElementById('heroName').textContent = l.name;
      document.getElementById('heroSub').textContent = '3D liveness confirmed · Attendance synced';
      document.getElementById('heroConf').textContent = confPct + '%';
      document.getElementById('heroFill').style.width = confPct + '%';
    } else if (l.name && l.name !== 'Waiting...') {
      hero.classList.add('state-unknown');
      document.getElementById('heroIcon').innerHTML = ICONS.unknown;
      document.getElementById('heroBadge').textContent = 'Unrecognized Face';
      document.getElementById('heroName').textContent = l.name;
      document.getElementById('heroSub').textContent = 'Face detected, not matched to an enrolled student';
      document.getElementById('heroConf').textContent = confPct ? confPct + '%' : '--';
      document.getElementById('heroFill').style.width = confPct + '%';
    } else {
      document.getElementById('heroIcon').innerHTML = ICONS.idle;
      document.getElementById('heroBadge').textContent = 'Live Liveness Monitor';
      document.getElementById('heroName').textContent = 'Waiting for face scan...';
      document.getElementById('heroSub').textContent = 'Point camera at a student to verify liveness and mark attendance';
      document.getElementById('heroConf').textContent = '--';
      document.getElementById('heroFill').style.width = '0%';
    }
    document.getElementById('heroTime').textContent = (l.iso || l.ts) ? `Last scan: ${fmtLocal(l.iso, l.ts)}` : 'Standby';

    cachedRows = d.rows || [];
    renderTable();

    // Roster (clickable to filter table)
    const activeQ = document.getElementById('searchInput').value.trim().toLowerCase();
    document.getElementById('rosterCount').textContent = `${d.present_today}/${d.enrolled_students}`;
    const rosterEl = document.getElementById('rosterList');
    if (!d.roster || !d.roster.length) {
      rosterEl.innerHTML = '<div class="empty">No enrolled students yet. Click Enroll Student above.</div>';
    } else {
      rosterEl.innerHTML = d.roster.map(s => {
        const isAct = activeQ && activeQ === String(s.name || '').toLowerCase();
        return `<div class="item click ${isAct ? 'active' : ''}" onclick="filterByStudent('${esc(s.name).replace(/'/g, "\\'")}')">
        <div class="item-main">
          <div class="avatar">${esc(initials(s.name))}</div>
          <div style="min-width:0">
            <div class="item-name">${esc(s.name)}</div>
            <div class="item-sub">${s.photos} photo${s.photos === 1 ? '' : 's'}</div>
          </div>
        </div>
        <span class="pill ${s.present ? 'green' : 'gray'}">${s.present ? 'Present' : 'Waiting'}</span>
      </div>`;
      }).join('');
    }

    // Security Feed (unified local time)
    const secEl = document.getElementById('secList');
    if (!d.security_events || !d.security_events.length) {
      secEl.innerHTML = '<div class="empty">No live verification events yet</div>';
    } else {
      secEl.innerHTML = d.security_events.slice(0, 10).map(ev => {
        const cls = ev.kind === 'match' ? 'green' : (ev.kind === 'spoof' ? 'red' : 'amber');
        const label = ev.kind === 'match' ? 'Live' : (ev.kind === 'spoof' ? 'Blocked' : 'Unknown');
        return `<div class="item">
          <div style="min-width:0">
            <div class="item-name">${esc(ev.name)}</div>
            <div class="item-sub">${esc(ev.detail)} · ${fmtShortTime(ev.iso, ev.ts)}</div>
          </div>
          <span class="pill ${cls}">${label}</span>
        </div>`;
      }).join('');
    }

    lastSeq = l.seq ?? lastSeq;
  } catch (e) {} finally {
    isFetching = false;
  }
}

async function reloadGallery() {
  const icon = document.getElementById('reloadIcon');
  icon.classList.add('spin');
  try { await fetch('/reload', {method: 'POST'}); } catch (e) {}
  await refresh();
  icon.classList.remove('spin');
}

function showPreview(file) {
  const img = document.getElementById('previewImg');
  const lbl = document.getElementById('dropLabel');
  if (!file) { img.style.display = 'none'; lbl.textContent = 'Click or drag & drop student photo here'; return; }
  lbl.textContent = file.name;
  img.src = URL.createObjectURL(file);
  img.style.display = 'inline-block';
}

function openEnroll() {
  document.getElementById('enrollMsg').textContent = '';
  document.getElementById('enrollForm').reset();
  showPreview(null);
  document.getElementById('enrollModal').classList.add('open');
  setTimeout(() => document.getElementById('stName').focus(), 50);
}
function closeEnroll() {
  document.getElementById('enrollModal').classList.remove('open');
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.getElementById('enrollModal').classList.contains('open')) closeEnroll();
});
document.getElementById('stPhoto').addEventListener('change', (e) => showPreview(e.target.files[0]));
const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', (e) => {
  e.preventDefault(); dz.classList.remove('drag');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    document.getElementById('stPhoto').files = e.dataTransfer.files;
    showPreview(e.dataTransfer.files[0]);
  }
});

document.getElementById('enrollForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('enrollSubmit');
  const msg = document.getElementById('enrollMsg');
  btn.disabled = true;
  msg.style.color = 'var(--muted)';
  msg.textContent = 'Extracting face embedding...';
  const fd = new FormData();
  fd.append('name', document.getElementById('stName').value.trim());
  fd.append('photo', document.getElementById('stPhoto').files[0]);
  try {
    const r = await fetch('/enroll', {method: 'POST', body: fd});
    const j = await r.json();
    if (r.ok && j.ok) {
      msg.style.color = 'var(--green)';
      msg.textContent = `Enrolled ${j.name} (${j.saved_to}). Gallery now has ${j.gallery_count} photos.`;
      await refresh();
      setTimeout(closeEnroll, 1100);
    } else {
      msg.style.color = 'var(--red)';
      msg.textContent = j.error || 'Enrollment failed.';
    }
  } catch (err) {
    msg.style.color = 'var(--red)';
    msg.textContent = 'Network error while enrolling.';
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