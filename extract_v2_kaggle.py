"""
Improved MediaPipe keypoint extraction for ISL-CSLTR (run on Kaggle; GPU not required).

Same output format as the original notebook (frames x 1662 float32, file name
"<sentence_label>__<video_name>.npy"), so isl_cv.py runs on it unchanged.

What is improved, and why
  1. Lower detection / presence / tracking thresholds (0.5 -> 0.3): small or motion-blurred
     hands are kept instead of dropped.
  2. Hands are assigned to the LEFT/RIGHT slot by distance to the pose wrists (landmarks 15/16),
     not by MediaPipe's handedness label. The original label-based code overwrote one hand when
     both detections carried the same label, and can swap hands on non-mirrored video.
  3. Wrist-crop re-detection: if a hand is still missing but the pose wrist is visible, the region
     around that wrist is cropped, up-scaled and passed to the hand model again; the landmarks are
     mapped back to full-frame coordinates.
  No interpolation is applied: missing hands stay zero (in our tests, interpolating gaps hurt
  accuracy because a disappearing hand is itself informative).

Usage in a Kaggle notebook cell:
  !pip install -q --upgrade mediapipe opencv-python-headless tqdm
  !wget -q -nc -O pose_landmarker.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
  !wget -q -nc -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  !wget -q -nc -O face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
  !python extract_v2_kaggle.py --video_dir "/kaggle/input/.../Videos_Sentence_Level" --out ./dataset/extracted_features_v2
Then:
  !python isl_cv.py --data ./dataset/extracted_features_v2 --out ./cv_out_v2 --epochs 60
"""
import argparse, os, json
import cv2, numpy as np, mediapipe as mp
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--video_dir", required=True)
ap.add_argument("--out", default="./dataset/extracted_features_v2")
ap.add_argument("--conf", type=float, default=0.3, help="detection/presence/tracking threshold")
ap.add_argument("--crop_scale", type=float, default=0.9, help="crop side as a multiple of shoulder width")
ap.add_argument("--crop_px", type=int, default=256, help="crop is resized to this many pixels")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

V = mp.tasks.vision; Base = mp.tasks.BaseOptions; RM = V.RunningMode
pose_opt = V.PoseLandmarkerOptions(base_options=Base(model_asset_path="pose_landmarker.task"), running_mode=RM.VIDEO,
                                   min_pose_detection_confidence=a.conf, min_pose_presence_confidence=a.conf, min_tracking_confidence=a.conf)
hand_opt = V.HandLandmarkerOptions(base_options=Base(model_asset_path="hand_landmarker.task"), running_mode=RM.VIDEO, num_hands=2,
                                   min_hand_detection_confidence=a.conf, min_hand_presence_confidence=a.conf, min_tracking_confidence=a.conf)
crop_opt = V.HandLandmarkerOptions(base_options=Base(model_asset_path="hand_landmarker.task"), running_mode=RM.IMAGE, num_hands=1,
                                   min_hand_detection_confidence=a.conf, min_hand_presence_confidence=a.conf)
face_opt = V.FaceLandmarkerOptions(base_options=Base(model_asset_path="face_landmarker.task"), running_mode=RM.VIDEO, num_faces=1,
                                   min_face_detection_confidence=a.conf, min_face_presence_confidence=a.conf, min_tracking_confidence=a.conf)

def arr(lms, n, dims):
    if lms is None: return np.zeros(n * dims, np.float32)
    if dims == 4: x = np.array([[l.x, l.y, l.z, l.visibility] for l in lms], np.float32)
    else: x = np.array([[l.x, l.y, l.z] for l in lms], np.float32)
    x = x.flatten()[: n * dims]
    return np.pad(x, (0, n * dims - len(x)))

def hand_from_crop(lm_crop, x0, y0, cw, ch, W, H):
    """Map crop-normalised landmarks back to full-frame normalised coordinates."""
    return np.array([[(x0 + l.x * cw) / W, (y0 + l.y * ch) / H, l.z * cw / W] for l in lm_crop], np.float32).flatten()

stats = dict(videos=0, frames=0, lh_full=0, rh_full=0, lh_crop=0, rh_crop=0, lh_missing=0, rh_missing=0)
videos = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.video_dir) for f in fs if f.lower().endswith(".mp4"))
print("videos found:", len(videos))
with V.PoseLandmarker.create_from_options(pose_opt) as P, V.HandLandmarker.create_from_options(hand_opt) as Hd, \
     V.HandLandmarker.create_from_options(crop_opt) as Hc, V.FaceLandmarker.create_from_options(face_opt) as Fc:
    for vi, path in enumerate(tqdm(videos)):
        label = os.path.basename(os.path.dirname(path)).replace(" ", "_")
        out = os.path.join(a.out, f"{label}__{os.path.splitext(os.path.basename(path))[0]}.npy")
        if os.path.exists(out): continue
        cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; seq = []; fi = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            H, W = frame.shape[:2]; rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = vi * 1_000_000_000 + int(fi / fps * 1000); fi += 1
            pr, hr, fr = P.detect_for_video(img, ts), Hd.detect_for_video(img, ts), Fc.detect_for_video(img, ts)
            pose = pr.pose_landmarks[0] if pr.pose_landmarks else None
            slots = {"L": None, "R": None}; src = {"L": None, "R": None}
            if pose is not None:
                wr = {"L": np.array([pose[15].x, pose[15].y]), "R": np.array([pose[16].x, pose[16].y])}
                vis = {"L": pose[15].visibility, "R": pose[16].visibility}
                # assign each detected hand to the nearest free wrist (closest pair first)
                cands = []
                for h in (hr.hand_landmarks or []):
                    w0 = np.array([h[0].x, h[0].y])
                    for s in ("L", "R"): cands.append((np.linalg.norm(w0 - wr[s]), s, h))
                used = set()
                for d, s, h in sorted(cands, key=lambda c: c[0]):
                    if slots[s] is None and id(h) not in used:
                        slots[s] = arr(h, 21, 3); src[s] = "full"; used.add(id(h))
                # wrist-crop re-detection for still-missing hands
                sw = np.hypot((pose[11].x - pose[12].x) * W, (pose[11].y - pose[12].y) * H)
                for s in ("L", "R"):
                    if slots[s] is not None or vis[s] < 0.3 or sw < 5: continue
                    side = int(max(32, a.crop_scale * sw)); cx, cy = int(wr[s][0] * W), int(wr[s][1] * H)
                    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2); x1, y1 = min(W, x0 + side), min(H, y0 + side)
                    if x1 - x0 < 16 or y1 - y0 < 16: continue
                    crop = cv2.resize(rgb[y0:y1, x0:x1], (a.crop_px, a.crop_px))
                    cr = Hc.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
                    if cr.hand_landmarks:
                        slots[s] = hand_from_crop(cr.hand_landmarks[0], x0, y0, x1 - x0, y1 - y0, W, H); src[s] = "crop"
            else:   # no pose: fall back to handedness labels
                for h, hd in zip(hr.hand_landmarks or [], hr.handedness or []):
                    s = "L" if hd[0].category_name.lower() == "left" else "R"
                    if slots[s] is None: slots[s] = arr(h, 21, 3); src[s] = "full"
            for s, k in (("L", "lh"), ("R", "rh")):
                if src[s] == "full": stats[k + "_full"] += 1
                elif src[s] == "crop": stats[k + "_crop"] += 1
                else: stats[k + "_missing"] += 1
            face = fr.face_landmarks[0] if fr.face_landmarks else None
            seq.append(np.concatenate([arr(pose, 33, 4), arr(face, 468, 3),
                                       slots["L"] if slots["L"] is not None else np.zeros(63, np.float32),
                                       slots["R"] if slots["R"] is not None else np.zeros(63, np.float32)]))
        cap.release()
        if seq:
            np.save(out, np.stack(seq).astype(np.float32)); stats["videos"] += 1; stats["frames"] += len(seq)
n = max(stats["frames"], 1)
print(json.dumps(stats, indent=1))
print("left hand missing %.1f%%, right hand missing %.1f%% (original extraction: 54.5%% / 41.9%%)" % (100 * stats["lh_missing"] / n, 100 * stats["rh_missing"] / n))
json.dump(stats, open(os.path.join(a.out, "_extraction_stats.json"), "w"), indent=1)
