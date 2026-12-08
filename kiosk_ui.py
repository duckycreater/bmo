"""Touch-friendly 800x480 HDMI kiosk renderer.

Pillow gives us readable Vietnamese text and rounded cards, but rebuilding a
full Pillow scene for every camera frame is expensive on a Pi 4. The static
dashboard is cached and rebuilt only when displayed data changes; the camera,
zones and boxes are composited with OpenCV on every frame.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bin_zones import BinZones, STUDENT_LEFT, STUDENT_RIGHT
from utils import BadgeInfo, Detection, WastePick, WASTE_LIKE_CLASSES
from waste_label_vi import to_vietnamese
from reflectance_scanner import render_pattern


class KioskUI:
    WIDTH = 800
    HEIGHT = 480
    CAMERA_RECT = (14, 60, 486, 414)
    CALIBRATE_BUTTON = (638, 443, 789, 473)
    EXIT_BUTTON = (505, 443, 630, 473)
    CONFIRM_BINS_BUTTON = (520, 365, 646, 402)
    RETRY_BINS_BUTTON = (654, 365, 778, 402)

    BG = (238, 247, 243)
    CARD = (255, 255, 255)
    TEXT = (23, 38, 34)
    MUTED = (112, 128, 122)
    GREEN = (8, 177, 126)
    GREEN_DARK = (3, 132, 96)
    GREEN_SOFT = (225, 249, 240)
    RED = (229, 73, 83)
    RED_SOFT = (255, 237, 239)
    AMBER = (244, 166, 45)

    def __init__(
        self, maintenance_debug: bool = False, bin_tracking_enabled: bool = True
    ) -> None:
        self.font = self._font(14)
        self.font_small = self._font(11)
        self.font_tiny = self._font(9)
        self.font_bold = self._font(14, bold=True)
        self.font_title = self._font(18, bold=True)
        self.font_big = self._font(27, bold=True)
        self.calibrating = False
        self.calibration_points: list[tuple[float, float]] = []
        self.exit_requested = False
        self.confirm_bins_requested = False
        self.retry_bins_requested = False
        self._has_bin_candidate = False
        self._exit_pressed_at: Optional[float] = None
        self._last_frame_size = (640, 480)
        self._background: Optional[np.ndarray] = None
        self._background_key = None
        self._background_built_at = 0.0
        self.maintenance_debug = maintenance_debug
        self.bin_tracking_enabled = bin_tracking_enabled

    @staticmethod
    def _font(size: int, bold: bool = False):
        filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates = [
            Path("/usr/share/fonts/truetype/dejavu") / filename,
            Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
        ]
        for path in candidates:
            if path.exists():
                return ImageFont.truetype(str(path), size)
        return ImageFont.load_default()

    def _rr(self, draw: ImageDraw.ImageDraw, box, radius=16, fill=CARD, outline=None, width=1):
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

    def _text(self, draw, xy, text, font=None, fill=None, anchor=None):
        draw.text(xy, str(text), font=font or self.font, fill=fill or self.TEXT, anchor=anchor)

    def render(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        waste: Optional[WastePick],
        badge: BadgeInfo,
        last_event: Optional[dict],
        inference_seconds: float,
        zones: BinZones,
        processing: bool = False,
        tracking_state: str = "ready",
        bin_candidate: Optional[dict[str, list[tuple[float, float]]]] = None,
        evidence_state: str = "IDLE",
        scan_pattern: Optional[str] = None,
        identity_node_state: str = "scanning",
    ) -> np.ndarray:
        if scan_pattern is not None:
            return render_pattern(scan_pattern, self.WIDTH, self.HEIGHT)
        frame_h, frame_w = frame.shape[:2]
        self._last_frame_size = (frame_w, frame_h)
        now = time.monotonic()
        recent = last_event is not None and now - last_event.get("_ts", 0) < 12.0
        event_key = last_event.get("event_key") if recent and last_event else None
        detected_names: list[str] = []
        for item in sorted(detections, key=lambda det: det.confidence, reverse=True):
            name = item.class_name.lower().strip()
            if name not in WASTE_LIKE_CLASSES:
                continue
            translated = to_vietnamese(item.class_name)
            if translated not in detected_names:
                detected_names.append(translated)
            if len(detected_names) == 3:
                break
        detected_names_key = tuple(detected_names)
        self._has_bin_candidate = bin_candidate is not None and not zones.calibrated
        zone_key = tuple(
            round(value, 3)
            for side in (STUDENT_LEFT, STUDENT_RIGHT)
            for point in zones.zones[side]
            for value in point
        )
        key = (
            badge.found, badge.student_name, badge.class_name,
            waste.class_name if waste else None,
            int(waste.confidence * 10) if waste else 0,
            event_key, recent, processing, zones.calibrated, zone_key,
            self.calibrating, len(self.calibration_points),
            tracking_state, self._has_bin_candidate, evidence_state,
            detected_names_key, identity_node_state,
        )
        critical = (
            self._background_key is None
            or key[0:3] != self._background_key[0:3]
            or key[5:8] != self._background_key[5:8]
            or key[-3:] != self._background_key[-3:]
        )
        if self._background is None or (
            key != self._background_key
            and (critical or now - self._background_built_at >= 0.25)
        ):
            self._background = self._build_background(
                badge, waste, last_event if recent else None, zones, processing,
                tracking_state, self._has_bin_candidate, evidence_state,
                detected_names_key, identity_node_state,
            )
            self._background_key = key
            self._background_built_at = now

        output = self._background.copy()
        preview_detections = detections
        if not self.maintenance_debug:
            preview_detections = (
                [Detection(waste.class_name, waste.confidence, waste.bbox, -1)]
                if waste is not None else []
            )
        preview = self._camera_preview(frame, preview_detections, zones, bin_candidate)
        x1, y1, x2, y2 = self.CAMERA_RECT
        output[y1:y2, x1:x2] = preview

        fps = (1.0 / inference_seconds) if inference_seconds > 0 else 0.0
        cv2.rectangle(output, (24, 70), (164, 94), (30, 34, 32), -1)
        cv2.putText(
            output, f"AI {fps:.1f} FPS  |  {len(detections)} vat", (34, 86),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA,
        )
        if self.calibrating:
            self._draw_calibration_preview(output)
        return output

    def _build_background(
        self, badge, waste, event, zones, processing, tracking_state,
        has_bin_candidate=False, evidence_state="IDLE", detected_names=(),
        identity_node_state="scanning",
    ) -> np.ndarray:
        canvas = Image.new("RGB", (self.WIDTH, self.HEIGHT), self.BG)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, self.WIDTH, 48), fill=self.CARD)
        draw.ellipse((14, 9, 44, 39), fill=self.GREEN_SOFT)
        self._text(draw, (29, 24), "AI", self.font_tiny, self.GREEN_DARK, "mm")
        self._text(draw, (54, 16), "ECO SORT AI", self.font_bold)
        self._text(draw, (54, 33), "Trạm phân loại rác thông minh", self.font_tiny, self.MUTED)
        if not self.bin_tracking_enabled:
            ready_fill, ready_color = self.GREEN_SOFT, self.GREEN_DARK
            ready_text = "NHẬN DIỆN RÁC"
        else:
            ready_fill = self.GREEN_SOFT if zones.calibrated else (255, 246, 225)
            ready_color = self.GREEN_DARK if zones.calibrated else (183, 112, 5)
            ready_text = (
                "HỆ THỐNG SẴN SÀNG" if zones.calibrated
                else "ĐANG BÁM 2 THÙNG"
            )
        self._rr(draw, (654, 11, 786, 37), 13, ready_fill)
        draw.ellipse((666, 20, 674, 28), fill=ready_color)
        self._text(draw, (681, 24), ready_text, self.font_tiny, ready_color, "lm")

        self._rr(draw, (8, 54, 492, 420), 18, self.CARD)
        self._rr(draw, (14, 60, 486, 414), 10, (35, 45, 41))
        x1, x2 = 502, 790
        self._rr(draw, (x1, 54, x2, 154), 18, self.CARD)
        self._text(draw, (518, 72), "HỌC SINH", self.font_tiny, self.MUTED)
        draw.ellipse((516, 88, 564, 136), fill=self.GREEN_SOFT)
        initials = "?"
        if badge.found and badge.student_name:
            initials = "".join(p[0] for p in badge.student_name.split()[-2:]).upper()[:2]
        self._text(draw, (540, 112), initials, self.font_bold, self.GREEN_DARK, "mm")
        name = badge.student_name if badge.found else {
            "offline": "Mất kết nối Pi 4",
            "uncertain": "Không đủ chắc chắn",
            "connecting": "Đang kết nối Pi 4",
        }.get(identity_node_state, "Đang quét phù hiệu")
        school_class = f"Lớp {badge.class_name}" if badge.found else {
            "offline": "Kiểm tra Wi-Fi của hai Raspberry Pi",
            "uncertain": "Đưa phù hiệu rõ hơn trước camera Pi 4",
            "connecting": "Đang chờ node nhận diện danh tính",
        }.get(identity_node_state, "Nhìn vào camera Pi 4 để nhận diện")
        self._text(draw, (575, 101), name or "Chưa xác định", self.font_bold, self.TEXT, "lm")
        self._text(draw, (575, 125), school_class, self.font_small, self.MUTED, "lm")

        self._rr(draw, (x1, 164, x2, 257), 18, self.CARD)
        self._text(draw, (518, 182), "VẬT ĐANG NHẬN DIỆN", self.font_tiny, self.MUTED)
        current_name = to_vietnamese(waste.class_name) if waste else "Chưa có vật"
        self._text(draw, (518, 213), current_name, self.font_title, self.TEXT, "lm")
        if waste:
            if len(detected_names) > 1:
                other = " • ".join(detected_names[1:])
                self._text(draw, (518, 238), f"Còn thấy: {other}", self.font_tiny, self.GREEN_DARK, "lm")
            else:
                self._text(draw, (518, 238), f"Độ tin cậy {waste.confidence * 100:.0f}%", self.font_small, self.GREEN_DARK, "lm")
        else:
            idle_hint = (
                "Đưa một vật rác rõ trước camera"
                if not self.bin_tracking_enabled
                else "Đưa vật vào một trong hai miệng thùng"
            )
            self._text(draw, (518, 238), idle_hint, self.font_tiny, self.MUTED, "lm")

        tracking_messages = {
            "tracking_hand": "ĐÃ THẤY VẬT TRÊN TAY",
            "entering_bin": "ĐANG XÁC NHẬN VẬT VÀO THÙNG",
            "wait_clear": "ĐÃ GHI NHẬN — CHỜ MIỆNG THÙNG TRỐNG",
            "INFLOW": "ĐANG XÁC NHẬN VẬT VÀO THÙNG",
            "WAIT_RETURN": "ĐANG KIỂM TRA VẬT CÓ Ở LẠI",
            "SCANNING": "ĐANG QUÉT VẬT LIỆU",
        }
        visible_state = "SCANNING" if evidence_state == "SCANNING" else tracking_state
        if visible_state in tracking_messages:
            self._rr(draw, (510, 247, 782, 264), 8, self.GREEN_SOFT)
            self._text(draw, (646, 255), tracking_messages[visible_state], self.font_tiny, self.GREEN_DARK, "mm")

        self._draw_result_card(
            draw, event, processing, zones.calibrated, has_bin_candidate,
            detection_only=not self.bin_tracking_enabled,
        )
        draw.rectangle((0, 432, self.WIDTH, self.HEIGHT), fill=self.CARD)
        self._text(draw, (24, 456), "● Camera", self.font_small, self.GREEN_DARK, "lm")
        zone_text = (
            "Ưu tiên nhận diện nhiều loại rác"
            if not self.bin_tracking_enabled
            else (
                "Hai vùng miệng thùng đã khóa" if zones.calibrated
                else "AI đang tự tìm và bám hai miệng thùng"
            )
        )
        self._text(draw, (124, 456), zone_text, self.font_tiny, self.MUTED, "lm")
        self._rr(draw, self.CALIBRATE_BUTTON, 14, self.GREEN_SOFT)
        mode_text = "QUÉT RÁC" if not self.bin_tracking_enabled else "AUTO TRACK"
        self._text(draw, (714, 458), mode_text, self.font_small, self.GREEN_DARK, "mm")
        self._rr(draw, self.EXIT_BUTTON, 14, self.RED_SOFT)
        self._text(draw, (568, 458), "GIỮ 3S THOÁT", self.font_tiny, self.RED, "mm")
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def _camera_preview(self, frame, detections, zones, bin_candidate=None) -> np.ndarray:
        x1, y1, x2, y2 = self.CAMERA_RECT
        width, height = x2 - x1, y2 - y1
        preview = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        fh, fw = frame.shape[:2]
        sx, sy = width / fw, height / fh
        # Bin polygons and acquisition candidates remain internal inputs for
        # tracking/Flux Gate. The public camera preview never draws them.
        # Show every portable object the detector can use. Person and hand
        # detections stay internal because their large boxes obscure the item
        # a student is holding. Bin polygons are also intentionally hidden.
        hidden = {"person", "hand", "hands", "left_hand", "right_hand", "wrist"}
        for det in detections:
            name = det.class_name.lower().strip()
            if name in hidden:
                continue
            # In public mode render() already passes only the selected primary
            # object. Its class may be a Vietnamese label returned by vision
            # LLM, so do not discard it merely because it is absent from the
            # detector's fixed class list.
            bx1, by1, bx2, by2 = det.bbox
            p1 = (max(0, int(bx1 * sx)), max(0, int(by1 * sy)))
            p2 = (min(width - 1, int(bx2 * sx)), min(height - 1, int(by2 * sy)))
            if p2[0] <= p1[0] or p2[1] <= p1[1]:
                continue
            color = (57, 218, 151)
            cv2.rectangle(preview, p1, p2, color, 2, cv2.LINE_AA)
            label = f"{to_vietnamese(det.class_name)}  {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            label_y = max(th + 8, p1[1])
            cv2.rectangle(
                preview,
                (p1[0], label_y - th - 8),
                (min(width - 1, p1[0] + tw + 8), label_y + 2),
                color,
                -1,
            )
            cv2.putText(
                preview, label, (p1[0] + 4, label_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (18, 55, 42), 1, cv2.LINE_AA,
            )
        return preview

    def _draw_result_card(
        self, draw, event, processing, bins_ready=True, has_bin_candidate=False,
        detection_only=False,
    ):
        box = (502, 267, 790, 420)
        if detection_only and event is None:
            if processing:
                self._rr(draw, box, 18, (236, 245, 255))
                self._text(draw, (646, 302), "ĐANG HỎI AI...", self.font_title, (48, 111, 190), "mm")
                self._text(draw, (646, 333), "Phân tích ảnh crop của vật thể", self.font_small, self.MUTED, "mm")
                self._text(draw, (646, 360), "Camera vẫn tiếp tục chạy", self.font_tiny, (48, 111, 190), "mm")
            else:
                self._rr(draw, box, 18, self.GREEN_SOFT)
                self._text(draw, (646, 302), "ĐANG QUÉT RÁC", self.font_title, self.GREEN_DARK, "mm")
                self._text(draw, (646, 332), "Cầm từng vật rõ trước camera", self.font_small, self.MUTED, "mm")
                self._text(draw, (646, 360), "Không cần thấy miệng thùng", self.font_tiny, self.GREEN_DARK, "mm")
            return
        if not bins_ready:
            self._rr(draw, box, 18, (255, 246, 225))
            if has_bin_candidate:
                self._text(draw, (646, 292), "ĐÃ TÌM THẤY 2 THÙNG", self.font_bold, (183, 112, 5), "mm")
                self._text(draw, (646, 320), "Khung đang bám đúng hai miệng thùng?", self.font_small, self.MUTED, "mm")
                self._rr(draw, self.CONFIRM_BINS_BUTTON, 12, self.GREEN_SOFT)
                self._text(draw, (583, 384), "XÁC NHẬN", self.font_small, self.GREEN_DARK, "mm")
                self._rr(draw, self.RETRY_BINS_BUTTON, 12, self.RED_SOFT)
                self._text(draw, (716, 384), "QUÉT LẠI", self.font_small, self.RED, "mm")
            else:
                self._text(draw, (646, 302), "ĐANG TỰ BÁM 2 THÙNG", self.font_bold, (183, 112, 5), "mm")
                self._text(draw, (646, 330), "Đưa cả hai miệng thùng vào khung", self.font_small, self.MUTED, "mm")
                self._text(draw, (646, 357), "Không cần căn hoặc xác nhận", self.font_tiny, (183, 112, 5), "mm")
            return
        if processing:
            self._rr(draw, box, 18, (236, 245, 255))
            self._text(draw, (646, 302), "ĐANG PHÂN TÍCH...", self.font_bold, (48, 111, 190), "mm")
            self._text(draw, (646, 330), "AI đang đọc phù hiệu và loại rác", self.font_small, self.MUTED, "mm")
            return
        if event is None:
            self._rr(draw, box, 18, self.GREEN_SOFT)
            self._text(draw, (646, 302), "SẴN SÀNG", self.font_title, self.GREEN_DARK, "mm")
            self._text(draw, (646, 330), "Bỏ rác vào đúng miệng thùng", self.font_small, self.MUTED, "mm")
            self._text(draw, (646, 357), "TRÁI: VÔ CƠ   •   PHẢI: HỮU CƠ", self.font_tiny, self.GREEN_DARK, "mm")
            return
        if event.get("evidence_status") == "UNCERTAIN":
            self._rr(draw, box, 18, (255, 246, 225))
            self._text(draw, (646, 302), "KHÔNG ĐỦ CHẮC CHẮN", self.font_bold, (183, 112, 5), "mm")
            self._text(draw, (646, 332), "Không cộng hoặc trừ điểm", self.font_small, self.MUTED, "mm")
            self._text(draw, (646, 360), "Đã lưu bằng chứng để kiểm tra", self.font_tiny, (183, 112, 5), "mm")
            return
        correct = event.get("is_correct")
        good = correct is True
        fill = self.GREEN_SOFT if good else (self.RED_SOFT if correct is False else (245, 245, 245))
        accent = self.GREEN_DARK if good else (self.RED if correct is False else self.MUTED)
        self._rr(draw, box, 18, fill)
        if good and not event.get("identity_verified", True):
            title = "ĐÚNG — CHƯA CÓ DANH TÍNH"
        else:
            title = "PHÂN LOẠI ĐÚNG" if good else ("SAI THÙNG" if correct is False else "ĐÃ GHI NHẬN")
        self._text(draw, (522, 290), title, self.font_bold, accent)
        waste_name = event.get("waste_type_vi") or event.get("waste_name") or "Rác chưa rõ"
        category = "HỮU CƠ" if event.get("waste_category") == "organic" else "VÔ CƠ"
        self._text(draw, (522, 322), waste_name, self.font_title, self.TEXT)
        self._text(draw, (522, 348), category, self.font_small, self.MUTED)
        delta = event.get("score_delta", 0)
        delta_text = f"{delta:+d}" if delta else "0"
        self._text(draw, (754, 311), delta_text, self.font_big, accent, "mm")
        total = event.get("score_total", 0)
        self._text(draw, (522, 390), f"Tổng điểm học sinh: {total:+d}", self.font_small, self.TEXT)

    def _draw_calibration_preview(self, output: np.ndarray) -> None:
        count = len(self.calibration_points)
        title = "CAN THUNG VO CO - BEN TRAI" if count < 4 else "CAN THUNG HUU CO - BEN PHAI"
        step = count + 1 if count < 4 else count - 3
        cv2.rectangle(output, (38, 105), (462, 150), (30, 34, 32), -1)
        cv2.putText(output, title, (58, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(output, f"Cham goc {step}/4 quanh MIENG thung", (104, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 235, 225), 1, cv2.LINE_AA)
        cx1, cy1, cx2, cy2 = self.CAMERA_RECT
        fw, fh = self._last_frame_size
        for px, py in self.calibration_points:
            sx = round(cx1 + px / fw * (cx2 - cx1))
            sy = round(cy1 + py / fh * (cy2 - cy1))
            cv2.circle(output, (sx, sy), 6, (45, 166, 244), -1, cv2.LINE_AA)
            cv2.circle(output, (sx, sy), 7, (255, 255, 255), 1, cv2.LINE_AA)

    def handle_mouse(self, event: int, x: int, y: int, zones: BinZones) -> None:
        ex1, ey1, ex2, ey2 = self.EXIT_BUTTON
        inside_exit = ex1 <= x <= ex2 and ey1 <= y <= ey2
        if event == cv2.EVENT_LBUTTONDOWN and inside_exit:
            self._exit_pressed_at = time.monotonic()
            return
        if event == cv2.EVENT_LBUTTONUP:
            if (
                inside_exit
                and self._exit_pressed_at is not None
                and time.monotonic() - self._exit_pressed_at >= 3.0
            ):
                self.exit_requested = True
            self._exit_pressed_at = None
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self._has_bin_candidate and not zones.calibrated:
            cx1, cy1, cx2, cy2 = self.CONFIRM_BINS_BUTTON
            if cx1 <= x <= cx2 and cy1 <= y <= cy2:
                self.confirm_bins_requested = True
                return
            rx1, ry1, rx2, ry2 = self.RETRY_BINS_BUTTON
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                self.retry_bins_requested = True
                return
        # Bin calibration is deliberately non-interactive. AUTO TRACK follows
        # the two mouths even when the camera moves.
        if not self.calibrating:
            return
        cx1, cy1, cx2, cy2 = self.CAMERA_RECT
        if not (cx1 <= x <= cx2 and cy1 <= y <= cy2):
            return
        fw, fh = self._last_frame_size
        px = (x - cx1) / max(1, cx2 - cx1) * fw
        py = (y - cy1) / max(1, cy2 - cy1) * fh
        self.calibration_points.append((px, py))
        self._background_key = None
        if len(self.calibration_points) == 8:
            zones.set_zone(STUDENT_LEFT, self.calibration_points[:4], fw, fh)
            zones.set_zone(STUDENT_RIGHT, self.calibration_points[4:], fw, fh)
            zones.save()
            self.calibrating = False
            self.calibration_points = []
            self._background_key = None
