import math
import time
from typing import Any, Dict, List, Optional
import numpy as np


class EARCalibrator:
    """Адаптивная калибровка порога EAR в начале поездки.

    Собирает значения EAR только на валидных фронтальных кадрах лица в течение
    заданного временного окна (начиная с первого валидного кадра, чтобы дать
    зазор при запуске системы до посадки водителя). После завершения вычисляет
    индивидуальные границы (по перцентилям) и безопасный порог закрытия глаз.
    """

    def __init__(
        self,
        duration_sec: float = 60.0,
        default_threshold: float = 0.20,
        min_samples: int = 150,
        max_yaw: float = 15.0,
        max_pitch: float = 15.0,
        max_roll: float = 15.0,
        low_percentile: float = 2.0,
        high_percentile: float = 90.0,
        threshold_ratio: float = 0.30,
        min_spread: float = 0.05,
        open_eye_fallback_ratio: float = 0.72,
        min_threshold: float = 0.14,
        max_threshold: float = 0.28,
        min_valid_ear: float = 0.02,
        max_valid_ear: float = 0.80,
    ):
        if duration_sec <= 0:
            raise ValueError(f"duration_sec должен быть > 0, получено {duration_sec}")
        if min_samples < 2:
            raise ValueError(f"min_samples должен быть >= 2, получено {min_samples}")
        if not (0.0 <= low_percentile < high_percentile <= 100.0):
            raise ValueError("Должно выполняться 0 <= low_percentile < high_percentile <= 100")
        if not (0.0 < threshold_ratio < 1.0):
            raise ValueError(f"threshold_ratio должен быть в (0, 1), получено {threshold_ratio}")
        if not (0.0 < min_threshold <= max_threshold):
            raise ValueError("Должно выполняться 0 < min_threshold <= max_threshold")

        self.duration_sec = float(duration_sec)
        self.default_threshold = float(default_threshold)
        self.min_samples = int(min_samples)

        self.max_yaw = float(max_yaw)
        self.max_pitch = float(max_pitch)
        self.max_roll = float(max_roll)

        self.low_percentile = float(low_percentile)
        self.high_percentile = float(high_percentile)
        self.threshold_ratio = float(threshold_ratio)
        self.min_spread = float(min_spread)
        self.open_eye_fallback_ratio = float(open_eye_fallback_ratio)
        self.min_threshold = float(min_threshold)
        self.max_threshold = float(max_threshold)
        self.min_valid_ear = float(min_valid_ear)
        self.max_valid_ear = float(max_valid_ear)

        self._samples: List[float] = []
        self._start_time: Optional[float] = None
        self._last_time: Optional[float] = None
        self._is_calibrated: bool = False
        self._ear_threshold: float = self.default_threshold
        self._ear_min: Optional[float] = None
        self._ear_max: Optional[float] = None
        self._used_fallback_ratio: bool = False
        self._collected_count: int = 0

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def is_started(self) -> bool:
        return self._start_time is not None

    @property
    def ear_threshold(self) -> float:
        return self._ear_threshold

    @property
    def ear_min(self) -> Optional[float]:
        return self._ear_min

    @property
    def ear_max(self) -> Optional[float]:
        return self._ear_max

    @property
    def sample_count(self) -> int:
        return self._collected_count

    @property
    def used_fallback_ratio(self) -> bool:
        return self._used_fallback_ratio

    def _is_valid_sample(
        self,
        ear: Optional[float],
        pitch: Optional[float],
        yaw: Optional[float],
        roll: Optional[float],
    ) -> bool:
        if ear is None or not math.isfinite(ear):
            return False
        if not (self.min_valid_ear <= ear <= self.max_valid_ear):
            return False
        if yaw is not None and (not math.isfinite(yaw) or abs(yaw) > self.max_yaw):
            return False
        if pitch is not None and (not math.isfinite(pitch) or abs(pitch) > self.max_pitch):
            return False
        if roll is not None and (not math.isfinite(roll) or abs(roll) > self.max_roll):
            return False
        return True

    def update(
        self,
        ear: Optional[float],
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
        roll: Optional[float] = None,
        current_time: Optional[float] = None,
    ) -> bool:
        """Обрабатывает очередной кадр во время калибровки.

        Возвращает True ровно один раз — в момент успешного завершения калибровки.
        """
        if self._is_calibrated:
            return False

        now = time.time() if current_time is None else float(current_time)
        self._last_time = now

        if self._is_valid_sample(ear, pitch, yaw, roll):
            if self._start_time is None:
                self._start_time = now
            self._samples.append(float(ear))
            self._collected_count = len(self._samples)

        if (
            self._start_time is not None
            and (now - self._start_time) >= self.duration_sec
            and len(self._samples) >= self.min_samples
        ):
            self._finalize()
            return True

        return False

    def _finalize(self) -> None:
        arr = np.asarray(self._samples, dtype=np.float64)
        ear_min = float(np.percentile(arr, self.low_percentile))
        ear_max = float(np.percentile(arr, self.high_percentile))
        spread = ear_max - ear_min

        if spread >= self.min_spread:
            raw_threshold = ear_min + self.threshold_ratio * spread
            self._used_fallback_ratio = False
        else:
            raw_threshold = ear_max * self.open_eye_fallback_ratio
            self._used_fallback_ratio = True

        clamped_threshold = max(self.min_threshold, min(self.max_threshold, raw_threshold))

        self._ear_min = ear_min
        self._ear_max = ear_max
        self._ear_threshold = float(clamped_threshold)
        self._is_calibrated = True
        self._collected_count = len(self._samples)
        self._samples.clear()

    def get_progress(self, current_time: Optional[float] = None) -> float:
        """Возвращает прогресс калибровки в диапазоне [0.0, 1.0]."""
        if self._is_calibrated:
            return 1.0
        if self._start_time is None:
            return 0.0

        now = self._last_time if current_time is None else float(current_time)
        if now is None:
            now = time.time()

        elapsed = max(0.0, now - self._start_time)
        time_progress = min(1.0, elapsed / self.duration_sec)
        sample_progress = min(1.0, self._collected_count / self.min_samples)
        return min(time_progress, sample_progress)

    def get_remaining_seconds(self, current_time: Optional[float] = None) -> float:
        """Возвращает оставшееся время калибровки в секундах."""
        if self._is_calibrated:
            return 0.0
        if self._start_time is None:
            return self.duration_sec

        now = self._last_time if current_time is None else float(current_time)
        if now is None:
            now = time.time()

        elapsed = max(0.0, now - self._start_time)
        return max(0.0, self.duration_sec - elapsed)

    def get_status(self, current_time: Optional[float] = None) -> Dict[str, Any]:
        return {
            "is_calibrated": self._is_calibrated,
            "is_started": self._start_time is not None,
            "progress": self.get_progress(current_time),
            "remaining_seconds": self.get_remaining_seconds(current_time),
            "sample_count": self._collected_count,
            "ear_threshold": self._ear_threshold,
            "ear_min": self._ear_min,
            "ear_max": self._ear_max,
            "used_fallback_ratio": self._used_fallback_ratio,
        }

    def reset(self) -> None:
        """Сброс калибровки (например, при смене водителя без перезапуска)."""
        self._samples.clear()
        self._start_time = None
        self._last_time = None
        self._is_calibrated = False
        self._ear_threshold = self.default_threshold
        self._ear_min = None
        self._ear_max = None
        self._used_fallback_ratio = False
        self._collected_count = 0
