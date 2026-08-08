"""
vision_engine.py — Edge Perception Layer for Neuro-Fit
======================================================

Pipeline:
  • BlazePose via PoseLandmarker (Tasks API, VIDEO mode)
  • **PyTorch exercise classifier** — predicts the current exercise from
    99 world-landmark features.  Falls back to ``"unknown"`` when the
    checkpoint is absent (Mac dev mode / first run).
  • **Generic rep counter** — per-exercise angle-threshold config selects
    which joint to track; a two-phase state machine (EXTENDED ↔ CONTRACTED)
    counts reps for any exercise without hardcoded curl logic.
  • Fatigue flag: current rep > FATIGUE_DURATION_RATIO × the baseline
    locked over the warmup reps (NOT a rolling mean — a rolling baseline
    drifts upward as the lifter slows, so fatigue would mask itself).
    All thresholds live in ``utils.biomech``.
  • JSON-serializable telemetry dict
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import statistics
import time
import urllib.request
import warnings
from collections import deque
from enum import IntEnum
from pathlib import Path
from typing import Optional

os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
warnings.filterwarnings("ignore", category=UserWarning)

import certifi
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Lazy torch import — populated once by _load_classifier() ─────────
_torch_available = False
try:
    import torch
    import torch.nn as nn
    _torch_available = True
except ImportError:
    pass

from mediapipe.tasks.python.core import base_options as base_options_lib
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarksConnections,
    RunningMode,
)
from mediapipe.tasks.python.vision.core import image as mp_image_module
from mediapipe.tasks.python.vision.core.image import ImageFormat

# ---------------------------------------------------------------------------
# BlazePose landmark indices
# ---------------------------------------------------------------------------


class LM(IntEnum):
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28


JOINT_TRIPLETS: dict[str, tuple[int, int, int]] = {
    "left_elbow": (LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST),
    "right_elbow": (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST),
    "left_knee": (LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE),
    "right_knee": (LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE),
    "left_shoulder": (LM.LEFT_HIP, LM.LEFT_SHOULDER, LM.LEFT_ELBOW),
    "right_shoulder": (LM.RIGHT_HIP, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW),
    "left_hip": (LM.LEFT_SHOULDER, LM.LEFT_HIP, LM.LEFT_KNEE),
    "right_hip": (LM.RIGHT_SHOULDER, LM.RIGHT_HIP, LM.RIGHT_KNEE),
}

# ---------------------------------------------------------------------------
# Rep counting / fatigue — re-exported from perception.rep_counter
# ---------------------------------------------------------------------------
# The state machine, per-exercise angle thresholds and fatigue estimator all
# live in ``perception.rep_counter`` so they can be unit-tested without
# importing MediaPipe/OpenCV/PyTorch.  They are re-exported here to preserve
# this module's public API (``app.py`` imports CLASSIFIER_LABEL_TO_REP_KEY
# from ``vision_engine``).

from perception.rep_counter import (  # noqa: E402
    CLASSIFIER_LABEL_TO_REP_KEY,
    DEFAULT_REP_CONFIG,
    EXERCISE_REP_CONFIG,
    Phase,
    RepCounter,
    RepEvent,
    RepState,
    resolve_rep_config,
)
from utils.biomech import (  # noqa: E402
    FATIGUE_DURATION_RATIO,
    FATIGUE_WARMUP_REPS,
    REP_HISTORY_SIZE,
)

#: Backwards-compatible alias.  Prefer ``FATIGUE_DURATION_RATIO``.
FATIGUE_MULTIPLIER: float = FATIGUE_DURATION_RATIO

# ---------------------------------------------------------------------------
# MediaPipe model download
# ---------------------------------------------------------------------------

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def _download_https(url: str, dest: Path, timeout_sec: int = 120) -> None:
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(
        url, headers={"User-Agent": "Neuro-Fit/1.0 (pose model download)"},
    )
    with urllib.request.urlopen(req, context=ctx, timeout=timeout_sec) as resp:
        with dest.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)


def ensure_pose_model_path(cache_dir: Optional[Path] = None) -> Path:
    root = cache_dir or (Path(__file__).resolve().parent / "models")
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "pose_landmarker_lite.task"
    if not dest.is_file():
        _download_https(POSE_MODEL_URL, dest)
    return dest


# ---------------------------------------------------------------------------
# PyTorch exercise classifier (mirrored architecture from training script)
# ---------------------------------------------------------------------------


if _torch_available:

    class ExerciseClassifier(nn.Module):
        """MLP with BatchNorm + Dropout — identical architecture to the
        training script so ``load_state_dict`` works without remapping."""

        def __init__(
            self,
            n_features: int = 99,
            n_classes: int = 6,
            hidden_dims: list[int] | None = None,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            dims = hidden_dims or [256, 128, 64]
            layers: list[nn.Module] = []
            in_dim = n_features
            for h in dims:
                layers.extend([
                    nn.Linear(in_dim, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ])
                in_dim = h
            layers.append(nn.Linear(in_dim, n_classes))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def angle_between_3d_points(
    a: np.ndarray, b: np.ndarray, c: np.ndarray,
) -> float:
    """Angle ∠ABC in degrees (b is the vertex)."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ---------------------------------------------------------------------------
# Drawing helper
# ---------------------------------------------------------------------------


def _draw_pose_skeleton(frame_bgr: np.ndarray, landmarks_norm: list) -> None:
    h, w = frame_bgr.shape[:2]
    for conn in PoseLandmarksConnections.POSE_LANDMARKS:
        if conn.start >= len(landmarks_norm) or conn.end >= len(landmarks_norm):
            continue
        a, b = landmarks_norm[conn.start], landmarks_norm[conn.end]
        if a.x is None or a.y is None or b.x is None or b.y is None:
            continue
        cv2.line(
            frame_bgr,
            (int(a.x * w), int(a.y * h)),
            (int(b.x * w), int(b.y * h)),
            (0, 220, 0), 2, lineType=cv2.LINE_AA,
        )
    for lm in landmarks_norm:
        if lm.x is None or lm.y is None:
            continue
        cv2.circle(
            frame_bgr, (int(lm.x * w), int(lm.y * h)),
            4, (0, 165, 255), -1, lineType=cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# PoseTracker
# ---------------------------------------------------------------------------


def _print_exercise_lock(exercise: str, *, auto: bool = False) -> None:
    """Bold terminal banner when the active exercise changes."""
    tag = "AUTO-DETECT" if auto else "LOCKED"
    print(
        f"\n\033[1m\033[96m🎯 [{tag}]: "
        f"{exercise.upper().replace('_', ' ')}\033[0m\n",
        flush=True,
    )


class PoseTracker:
    """Real-time pose tracking with PyTorch exercise classification and
    generic angle-based rep counting."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        classifier_path: Optional[Path | str] = None,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # ── MediaPipe PoseLandmarker ──────────────────────────────────
        path = Path(model_path) if model_path else ensure_pose_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"Pose model not found: {path}")

        options = PoseLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(
                model_asset_path=str(path),
            ),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._video_ts_ms: int = 0

        # ── PyTorch exercise classifier (optional) ────────────────────
        self._classifier = None
        self._idx_to_label: dict[int, str] = {}
        self._norm_mean: Optional[np.ndarray] = None
        self._norm_std: Optional[np.ndarray] = None
        self._device = "cpu"
        self._load_classifier(classifier_path)

        # ── Rep tracking state ────────────────────────────────────────
        # The counter owns the state machine; ``rep_state`` is exposed as a
        # property so existing callers (app.py) keep working unchanged.
        self._counter = RepCounter()
        self.latest_telemetry: Optional[dict] = None
        self._frame_counter: int = 0
        self._pred_buffer: deque[str] = deque(maxlen=15)
        self._last_locked_exercise: str = ""
        self._active_rep_key: str = ""
        self._last_world_landmarks: Optional[list] = None
        #: Screen-space (normalised) landmarks from the most recent frame.
        #: World landmarks are metric and hip-centred, so they cannot be
        #: projected to pixels; overlays that need to point AT a joint
        #: require these.
        self._last_norm_landmarks: Optional[list] = None

    # -- classifier loading ------------------------------------------------

    def _load_classifier(self, override_path: Optional[Path | str]) -> None:
        """Attempt to load the exercise classifier checkpoint.

        Gracefully no-ops when torch is unavailable or the file is missing
        (Mac dev mode) — exercise defaults to ``"unknown"``.
        """
        if not _torch_available:
            return

        ckpt_path = Path(override_path) if override_path else (
            Path(__file__).resolve().parent / "models" / "exercise_classifier.pth"
        )
        if not ckpt_path.is_file():
            logger.info(
                "Classifier checkpoint not found at %s — "
                "exercise classification disabled.", ckpt_path,
            )
            return

        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = torch.load(
                ckpt_path, map_location=self._device, weights_only=False,
            )
            model = ExerciseClassifier(
                n_features=ckpt["n_features"],
                n_classes=ckpt["n_classes"],
                hidden_dims=ckpt["hidden_dims"],
                dropout=ckpt["dropout"],
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self._device)
            model.eval()

            self._classifier = model
            self._idx_to_label = ckpt["idx_to_label"]

            if "norm_mean" in ckpt:
                self._norm_mean = np.array(ckpt["norm_mean"], dtype=np.float32)
                self._norm_std = np.array(ckpt["norm_std"], dtype=np.float32)

            logger.info(
                "Exercise classifier loaded (%d classes, device=%s): %s",
                ckpt["n_classes"], self._device,
                list(self._idx_to_label.values()),
            )
        except Exception as exc:
            logger.warning("Classifier load failed: %s", exc)

    # -- public API --------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        tracking_active: bool = True,
        locked_exercise: str = "",
        classify_stride: int = 5,
        allowed_labels: Optional[set[str]] = None,
    ) -> tuple[np.ndarray, Optional[dict]]:
        """Run pose estimation on a BGR frame, optionally with full tracking.

        Parameters
        ----------
        tracking_active:
            ``False`` = setup mode — skeleton drawn, but classifier / rep
            counter / fatigue evaluator are all skipped.
        locked_exercise:
            When non-empty, the rep counter uses this ``EXERCISE_REP_CONFIG``
            key exclusively and the PyTorch classifier is skipped entirely.
            This prevents random exercise guesses during an active set.
        classify_stride:
            When ``locked_exercise`` is empty, the PyTorch classifier only
            runs every *N*-th frame.  Intermediate frames reuse the last
            prediction, keeping the WebRTC callback fast (~5 ms vs ~25 ms).

        Returns ``(annotated_bgr_frame, telemetry_dict_or_None)``.
        """
        self._frame_counter += 1

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp_image_module.Image(
            image_format=ImageFormat.SRGB, data=rgb,
        )

        self._video_ts_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._video_ts_ms)

        if not result.pose_landmarks:
            return frame, None

        norm = result.pose_landmarks[0]
        self._last_norm_landmarks = norm
        _draw_pose_skeleton(frame, norm)

        if not result.pose_world_landmarks:
            return frame, None

        world = result.pose_world_landmarks[0]
        self._last_world_landmarks = world
        angles = self._compute_angles(world)

        if tracking_active:
            if locked_exercise:
                if locked_exercise != self._last_locked_exercise:
                    self._last_locked_exercise = locked_exercise
                    self._pred_buffer.clear()
                    _print_exercise_lock(locked_exercise)
                self.rep_state.detected_exercise = locked_exercise
                self.rep_state.exercise_confidence = 1.0
            elif self._frame_counter % classify_stride == 0:
                exercise, confidence = self._classify_exercise(
                    world, allowed_labels=allowed_labels,
                )
                self._pred_buffer.append(exercise)
                try:
                    smoothed = statistics.mode(self._pred_buffer)
                except statistics.StatisticsError:
                    smoothed = exercise
                if smoothed != self.rep_state.detected_exercise:
                    _print_exercise_lock(smoothed, auto=True)
                self.rep_state.detected_exercise = smoothed
                self.rep_state.exercise_confidence = confidence

            event = self._counter.update(
                angles, self.rep_state.detected_exercise,
            )
            if event is not None:
                self._log_rep(event, angles)
            if self._frame_counter % 90 == 0:
                self._log_state(angles)

        telemetry = self._counter.telemetry(angles)
        self.latest_telemetry = telemetry
        return frame, telemetry

    @property
    def rep_state(self) -> RepState:
        """The live rep/fatigue state owned by the internal counter."""
        return self._counter.state

    def reset(self) -> None:
        """Reset rep counter, fatigue state, and telemetry for a new session."""
        self._counter.reset()
        self.latest_telemetry = None
        self._frame_counter = 0
        self._pred_buffer.clear()
        self._last_locked_exercise = ""

    def close(self) -> None:
        self._landmarker.close()

    # -- exercise classification -------------------------------------------

    def _classify_exercise(
        self, world_landmarks: list,
        *, allowed_labels: Optional[set[str]] = None,
    ) -> tuple[str, float]:
        """Run the PyTorch MLP on the 99 world-landmark features.

        When *allowed_labels* is provided, logits for classes outside the set
        are masked to ``-inf`` before softmax so the prediction is constrained
        to the user's selected muscle group.

        Returns ``(exercise_name, confidence)`` or ``("unknown", 0.0)`` when
        the classifier is unavailable.
        """
        if self._classifier is None:
            return "unknown", 0.0

        features = []
        for lm in world_landmarks:
            features.extend([
                float(lm.x or 0.0),
                float(lm.y or 0.0),
                float(lm.z or 0.0),
            ])

        feat_np = np.array(features, dtype=np.float32)

        if self._norm_mean is not None and self._norm_std is not None:
            feat_np = (feat_np - self._norm_mean) / self._norm_std

        tensor = torch.tensor(feat_np, dtype=torch.float32).unsqueeze(0).to(
            self._device,
        )

        with torch.no_grad():
            logits = self._classifier(tensor)
            if allowed_labels:
                for i in range(logits.shape[1]):
                    if self._idx_to_label.get(i, "") not in allowed_labels:
                        logits[0, i] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            conf, idx = probs.max(dim=-1)

        label = self._idx_to_label.get(idx.item(), "unknown")
        return label, round(conf.item(), 3)

    def classify_exercise_topk(
        self,
        world_landmarks: list,
        *,
        allowed_labels: Optional[set[str]] = None,
        k: int = 3,
    ) -> list[tuple[str, float]]:
        """Return the top-*k* ``(label, confidence)`` pairs.

        Uses the same feature extraction and optional logit masking as
        ``_classify_exercise`` but calls ``torch.topk`` instead of argmax.
        Returns an empty list when the classifier is unavailable.
        """
        if self._classifier is None or not _torch_available:
            return []

        features = []
        for lm in world_landmarks:
            features.extend([
                float(lm.x or 0.0),
                float(lm.y or 0.0),
                float(lm.z or 0.0),
            ])

        feat_np = np.array(features, dtype=np.float32)

        if self._norm_mean is not None and self._norm_std is not None:
            feat_np = (feat_np - self._norm_mean) / self._norm_std

        tensor = torch.tensor(feat_np, dtype=torch.float32).unsqueeze(0).to(
            self._device,
        )

        with torch.no_grad():
            logits = self._classifier(tensor)
            if allowed_labels:
                for i in range(logits.shape[1]):
                    if self._idx_to_label.get(i, "") not in allowed_labels:
                        logits[0, i] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            n_valid = min(k, probs.shape[1])
            top_confs, top_idxs = torch.topk(probs, n_valid, dim=-1)

        results: list[tuple[str, float]] = []
        for c, i in zip(
            top_confs.squeeze(0).tolist(),
            top_idxs.squeeze(0).tolist(),
        ):
            label = self._idx_to_label.get(i, "unknown")
            results.append((label, round(c, 3)))
        return results

    # -- internals ---------------------------------------------------------

    def _xyz(self, lm) -> np.ndarray:
        return np.array(
            [float(lm.x or 0.0), float(lm.y or 0.0), float(lm.z or 0.0)],
            dtype=np.float64,
        )

    def _compute_angles(self, world_landmarks: list) -> dict[str, float]:
        angles: dict[str, float] = {}
        for name, (ia, ib, ic) in JOINT_TRIPLETS.items():
            a = self._xyz(world_landmarks[ia])
            b = self._xyz(world_landmarks[ib])
            c = self._xyz(world_landmarks[ic])
            angles[name] = round(angle_between_3d_points(a, b, c), 1)
        return angles

    # -- logging (state machine itself lives in perception.rep_counter) -----

    def _log_state(self, angles: dict[str, float]) -> None:
        """Periodic one-line state dump for live debugging."""
        state = self.rep_state
        rep_key, config = resolve_rep_config(state.detected_exercise)
        angle = self._counter.driving_angle(angles, config)
        print(
            f"[STATE] exercise={state.detected_exercise}  rep_key={rep_key}  "
            f"angle={angle:.1f}  "
            f"thresh=[{config['contracted']}, {config['extended']}]  "
            f"phase={state.phase.name}  reps={state.rep_count}",
            flush=True,
        )

    def _log_rep(self, event: RepEvent, angles: dict[str, float]) -> None:
        """Structured per-rep record, printed as JSON for offline analysis."""
        state = self.rep_state

        payload = {
            "exercise": event.exercise,
            "exercise_confidence": state.exercise_confidence,
            "rep": event.rep_number,
            "angles_deg": {k: round(v, 1) for k, v in angles.items()},
            "rep_time_sec": event.total_sec,
            "concentric_sec": event.concentric_sec,
            "eccentric_sec": event.eccentric_sec,
            "avg_rep_time_sec": round(float(np.mean(state.rep_durations)), 3),
            "baseline_avg_sec": event.baseline_avg_sec,
            "fatigue_threshold_sec": (
                round(FATIGUE_DURATION_RATIO * event.baseline_avg_sec, 3)
                if event.baseline_avg_sec > 0 else None
            ),
            "neuromuscular_fatigue": event.neuromuscular_fatigue,
        }

        b, r = "\033[1m", "\033[0m"
        tag = " (warmup)" if event.is_warmup else ""
        print(f"\n{b}── REP {event.rep_number}{tag} ──{r}", flush=True)
        print(json.dumps(payload, indent=2), flush=True)

        if event.is_warmup and event.rep_number == FATIGUE_WARMUP_REPS:
            print(
                f"\033[92m{b}✓ Warmup complete — baseline locked at "
                f"{event.baseline_avg_sec:.3f}s  (fatigue threshold: "
                f"{FATIGUE_DURATION_RATIO * event.baseline_avg_sec:.3f}s){r}",
                flush=True,
            )
        if event.neuromuscular_fatigue:
            print(
                f"\033[91m{b}>>> NEUROMUSCULAR FATIGUE DETECTED{r}",
                flush=True,
            )
