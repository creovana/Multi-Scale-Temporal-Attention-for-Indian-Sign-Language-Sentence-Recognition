"""
time_mediapipe.py - measure MediaPipe landmark-extraction time per frame (for Section 5.7 / Table 11).

Run it in the SAME environment that produced your ISL-CSLTR features (e.g. the Kaggle notebook),
on the same kind of CPU you used for the other timings, with one thread:

    !pip install mediapipe==<the version you used> opencv-python-headless
    !python time_mediapipe.py --video_dir "/kaggle/input/<dataset>/.../Videos_Sentence_Level" --n_videos 20

It prints the MediaPipe version, the settings used, and the median time per frame and per 95-frame video.
Edit DET/TRK below if your extraction notebook used other thresholds.
"""
import argparse, glob, os, statistics, time
os.environ["OMP_NUM_THREADS"] = "1"
import cv2, mediapipe as mp

DET, TRK = 0.5, 0.5          # <- set to the values in your original extraction notebook
ap = argparse.ArgumentParser()
ap.add_argument("--video_dir", required=True); ap.add_argument("--n_videos", type=int, default=20)
a = ap.parse_args()
cv2.setNumThreads(1)
videos = sorted(glob.glob(os.path.join(a.video_dir, "**", "*.mp4"), recursive=True))[: a.n_videos]
print("mediapipe", mp.__version__, "| videos timed:", len(videos), "| detection/tracking confidence:", DET, TRK)

per_frame = []
with mp.solutions.holistic.Holistic(min_detection_confidence=DET, min_tracking_confidence=TRK) as hol:
    for v in videos:
        cap = cv2.VideoCapture(v)
        while True:
            ok, frame = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter(); hol.process(rgb); per_frame.append((time.perf_counter() - t0) * 1000)
        cap.release()
per_frame = per_frame[10:]   # drop warm-up frames
m = statistics.median(per_frame)
print(f"frames timed: {len(per_frame)}")
print(f"median time per frame: {m:.1f} ms  ->  about {m * 95 / 1000:.2f} s for a median-length video of 95 frames")
