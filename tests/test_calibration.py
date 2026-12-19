import math
import unittest
from src.calibration import EARCalibrator
from src.alerts import DrowsinessAlertSystem
from src.fatigue_decision import FatigueDecisionMaker


class TestEARCalibrator(unittest.TestCase):

    def test_initial_state_uses_default_threshold(self):
        cal = EARCalibrator(duration_sec=60.0, default_threshold=0.20)
        self.assertFalse(cal.is_calibrated)
        self.assertFalse(cal.is_started)
        self.assertEqual(cal.ear_threshold, 0.20)
        self.assertIsNone(cal.ear_min)
        self.assertIsNone(cal.ear_max)
        self.assertEqual(cal.get_progress(), 0.0)
        self.assertEqual(cal.get_remaining_seconds(), 60.0)

    def test_boot_buffer_waits_for_first_valid_frontal_frame(self):
        cal = EARCalibrator(duration_sec=60.0, default_threshold=0.20, min_samples=10)

        # 40 секунд система загружена, но водитель ещё не сел или отвёрнут
        for sec in range(40):
            self.assertFalse(cal.update(None, current_time=float(sec)))
            self.assertFalse(cal.update(0.30, pitch=0.0, yaw=30.0, roll=0.0, current_time=sec + 0.5))

        self.assertFalse(cal.is_started)
        self.assertEqual(cal.sample_count, 0)
        self.assertEqual(cal.get_remaining_seconds(40.0), 60.0)

        # На 45-й секунде водитель садится прямо перед камерой — отсчёт 60с стартует отсюда
        self.assertFalse(cal.update(0.32, pitch=0.0, yaw=0.0, roll=0.0, current_time=45.0))
        self.assertTrue(cal.is_started)
        self.assertEqual(cal.sample_count, 1)
        self.assertEqual(cal.get_remaining_seconds(45.0), 60.0)

        # На 104-й секунде (прошло 59с) калибровка ещё не завершена
        for i in range(1, 20):
            self.assertFalse(cal.update(0.32, pitch=0.0, yaw=0.0, roll=0.0, current_time=45.0 + i))
        self.assertFalse(cal.update(0.32, pitch=0.0, yaw=0.0, roll=0.0, current_time=104.0))
        self.assertFalse(cal.is_calibrated)

        # На 105-й секунде (прошло ровно 60с с момента первого валидного кадра) завершается
        self.assertTrue(cal.update(0.32, pitch=0.0, yaw=0.0, roll=0.0, current_time=105.0))
        self.assertTrue(cal.is_calibrated)

    def test_normal_calibration_with_blinks(self):
        cal = EARCalibrator(duration_sec=60.0, min_samples=150)

        # Симулируем 60 секунд при 30 FPS (1800 кадров): ~95% открыты (0.34), ~5% моргания (0.14)
        fps = 30.0
        completed_count = 0
        for frame_idx in range(1801):
            t = frame_idx / fps
            ear = 0.14 if (frame_idx % 60) < 3 else 0.34
            if cal.update(ear, pitch=2.0, yaw=-3.0, roll=1.0, current_time=t):
                completed_count += 1

        self.assertEqual(completed_count, 1)
        self.assertTrue(cal.is_calibrated)
        self.assertFalse(cal.used_fallback_ratio)
        self.assertAlmostEqual(cal.ear_min, 0.14, places=3)
        self.assertAlmostEqual(cal.ear_max, 0.34, places=3)
        # 0.14 + 0.30 * (0.34 - 0.14) = 0.20
        self.assertAlmostEqual(cal.ear_threshold, 0.20, places=3)
        self.assertEqual(cal.get_progress(), 1.0)
        self.assertEqual(cal.get_remaining_seconds(), 0.0)

        # Повторные вызовы после завершения не меняют состояние и возвращают False
        self.assertFalse(cal.update(0.10, pitch=0.0, yaw=0.0, roll=0.0, current_time=70.0))
        self.assertAlmostEqual(cal.ear_threshold, 0.20, places=3)

    def test_outliers_and_non_frontal_frames_are_filtered(self):
        cal = EARCalibrator(duration_sec=10.0, min_samples=100)

        # 100 валидных кадров: 5 морганий (0.15) и 95 открытых глаз (0.35)
        for i in range(100):
            t = i * 0.1
            ear = 0.15 if i < 5 else 0.35
            cal.update(ear, pitch=0.0, yaw=0.0, roll=0.0, current_time=t)

        # Добавляем мусорные кадры: повёрнутая голова, NaN, inf, выход за физические пределы
        cal.update(0.05, pitch=0.0, yaw=25.0, roll=0.0, current_time=10.0)
        cal.update(0.55, pitch=25.0, yaw=0.0, roll=0.0, current_time=10.0)
        cal.update(0.05, pitch=0.0, yaw=0.0, roll=-25.0, current_time=10.0)
        cal.update(math.nan, pitch=0.0, yaw=0.0, roll=0.0, current_time=10.0)
        cal.update(math.inf, pitch=0.0, yaw=0.0, roll=0.0, current_time=10.0)
        cal.update(0.005, pitch=0.0, yaw=0.0, roll=0.0, current_time=10.0)
        cal.update(0.95, pitch=0.0, yaw=0.0, roll=0.0, current_time=10.0)

        # Первый вызов на t=10.0 уже завершил калибровку на 100 валидных кадрах
        self.assertTrue(cal.is_calibrated)
        self.assertEqual(cal.sample_count, 100)
        self.assertAlmostEqual(cal.ear_min, 0.15, places=3)
        self.assertAlmostEqual(cal.ear_max, 0.35, places=3)
        self.assertAlmostEqual(cal.ear_threshold, 0.21, places=3)

    def test_fallback_ratio_when_driver_barely_blinks(self):
        cal = EARCalibrator(duration_sec=10.0, min_samples=50, open_eye_fallback_ratio=0.72)

        for i in range(60):
            cal.update(0.32, pitch=0.0, yaw=0.0, roll=0.0, current_time=i * 0.2)

        self.assertTrue(cal.is_calibrated)
        self.assertTrue(cal.used_fallback_ratio)
        # 0.32 * 0.72 = 0.2304
        self.assertAlmostEqual(cal.ear_threshold, 0.2304, places=3)

    def test_threshold_clamped_to_safe_bounds(self):
        # Слишком узкие / полузакрытые глаза -> нижняя граница min_threshold
        cal_low = EARCalibrator(duration_sec=5.0, min_samples=20, min_threshold=0.14, max_threshold=0.28)
        for i in range(30):
            cal_low.update(0.10 if i < 2 else 0.16, current_time=i * 0.2)
        self.assertTrue(cal_low.is_calibrated)
        self.assertEqual(cal_low.ear_threshold, 0.14)

        # Очень широко открытые глаза -> верхняя граница max_threshold
        cal_high = EARCalibrator(duration_sec=5.0, min_samples=20, min_threshold=0.14, max_threshold=0.28)
        for i in range(30):
            cal_high.update(0.26 if i < 2 else 0.50, current_time=i * 0.2)
        self.assertTrue(cal_high.is_calibrated)
        self.assertEqual(cal_high.ear_threshold, 0.28)

    def test_waits_for_min_samples_even_after_duration_elapsed(self):
        cal = EARCalibrator(duration_sec=10.0, min_samples=20)

        # Всего 5 кадров в начале, затем водитель отошёл на 20 секунд
        for i in range(5):
            self.assertFalse(cal.update(0.30, current_time=float(i)))

        self.assertFalse(cal.update(None, current_time=25.0))
        self.assertFalse(cal.is_calibrated)
        self.assertAlmostEqual(cal.get_progress(25.0), 5 / 20, places=3)

        # Добираем оставшиеся 15 кадров -> на 20-м кадре завершается
        for i in range(14):
            self.assertFalse(cal.update(0.30, current_time=26.0 + i * 0.1))
        self.assertTrue(cal.update(0.30, current_time=27.5))
        self.assertTrue(cal.is_calibrated)

    def test_reset_restores_default_and_recalibrates(self):
        cal = EARCalibrator(duration_sec=5.0, default_threshold=0.20, min_samples=20)
        for i in range(30):
            cal.update(0.36, current_time=i * 0.2)
        self.assertTrue(cal.is_calibrated)
        self.assertNotEqual(cal.ear_threshold, 0.20)

        cal.reset()
        self.assertFalse(cal.is_calibrated)
        self.assertFalse(cal.is_started)
        self.assertEqual(cal.ear_threshold, 0.20)
        self.assertIsNone(cal.ear_min)
        self.assertIsNone(cal.ear_max)
        self.assertEqual(cal.sample_count, 0)

    def test_integration_with_alert_system_and_fatigue_decision(self):
        cal = EARCalibrator(duration_sec=5.0, default_threshold=0.20, min_samples=50)
        alerts = DrowsinessAlertSystem(ear_threshold=cal.ear_threshold, consecutive_frames=3)
        decision = FatigueDecisionMaker(fps=10.0, ear_threshold=cal.ear_threshold, microsleep_duration=0.3)

        # Водитель с широкими глазами: открытые ~0.40, закрытые ~0.20 -> порог ~0.26
        for i in range(60):
            ear = 0.20 if (i % 20) == 0 else 0.40
            if cal.update(ear, pitch=0.0, yaw=0.0, roll=0.0, current_time=i * 0.1):
                alerts.set_ear_threshold(cal.ear_threshold)
                decision.set_ear_threshold(cal.ear_threshold)

        self.assertTrue(cal.is_calibrated)
        self.assertAlmostEqual(alerts.ear_threshold, 0.26, places=2)
        self.assertAlmostEqual(decision.ear_threshold, 0.26, places=2)
        self.assertEqual(decision.get_diagnostics()["ear_threshold"], decision.ear_threshold)

        # При EAR = 0.22 (выше старого 0.20, но ниже калиброванного 0.26) тревога должна сработать
        for idx in range(3):
            is_sleeping = decision.process(ear=0.22, mar=0.20, pitch=0.0)
            status = alerts.process_metrics(ear=0.22, mar=0.20, pitch=0.0, yaw=0.0, roll=0.0, current_time=10.0 + idx * 0.1)

        self.assertTrue(is_sleeping)
        self.assertTrue(status["sleep_danger_alert"])

        with self.assertRaises(ValueError):
            alerts.set_ear_threshold(0.0)
        with self.assertRaises(ValueError):
            decision.set_ear_threshold(-0.1)


if __name__ == "__main__":
    unittest.main()
