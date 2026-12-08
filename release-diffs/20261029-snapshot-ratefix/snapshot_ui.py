"""Touch-first 800x480 UI for still-image recognition and bin calibration."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from snapshot_recognition import SnapshotCandidate, SnapshotResult


SCREEN_W = 800
SCREEN_H = 480
CAMERA_PANEL = (10, 52, 546, 470)


class SnapshotUI:
    def __init__(self) -> None:
        self.state = "PREVIEW"
        self.result: Optional[SnapshotResult] = None
        self.identity: dict = {}
        self.bin_status = "ĐANG TÌM THÙNG"
        self.bins_ready = False
        self.calibration_points: list[tuple[float, float]] = []
        self._actions: deque[str] = deque()
        self._image_rect = CAMERA_PANEL
        self._source_shape = (480, 640)
        self._font_path = _find_font()

    def set_state(self, state: str, result: Optional[SnapshotResult] = None) -> None:
        self.state = state
        self.result = result

    def pop_action(self) -> Optional[str]:
        return self._actions.popleft() if self._actions else None

    def reset_calibration(self) -> None:
        self.calibration_points.clear()

    def on_mouse(self, event: int, x: int, y: int, _flags=0, _param=None) -> None:
        if event != cv2.EVENT_LBUTTONUP:
            return
        if self.state == "CALIBRATION" and _inside((10, 52, 546, 470), x, y):
            point = self.screen_to_normalized(x, y)
            if point is not None and len(self.calibration_points) < 8:
                self.calibration_points.append(point)
            return
        if self.state == "SELECT_OBJECT" and self.result:
            point = self.screen_to_normalized(x, y)
            if point is not None:
                for index, candidate in enumerate(self.result.candidates):
                    if _point_in_bbox(point, candidate.bbox):
                        self._actions.append(f"select:{index}")
                        return
        for action, rect in self._buttons().items():
            if _inside(rect, x, y):
                self._actions.append(action)
                return

    def screen_to_normalized(self, x: int, y: int) -> Optional[tuple[float, float]]:
        left, top, right, bottom = self._image_rect
        if not (left <= x <= right and top <= y <= bottom):
            return None
        return (
            min(1.0, max(0.0, (x - left) / max(1, right - left))),
            min(1.0, max(0.0, (y - top) / max(1, bottom - top))),
        )

    def render(self, frame_bgr: np.ndarray) -> np.ndarray:
        canvas = Image.new("RGB", (SCREEN_W, SCREEN_H), "#f4f8f7")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, SCREEN_W, 44), fill="#ffffff")
        draw.text((16, 11), "BMO • NHẬN DIỆN ẢNH TĨNH", font=self.font(19, True), fill="#17352f")
        draw.ellipse((744, 15, 754, 25), fill="#16b88a")
        draw.text((760, 11), "SẴN", font=self.font(12, True), fill="#537069")

        self._draw_camera(canvas, frame_bgr)
        self._draw_right_panel(draw)
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def _draw_camera(self, canvas: Image.Image, frame_bgr: np.ndarray) -> None:
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._source_shape = frame_bgr.shape[:2]
        panel_w = CAMERA_PANEL[2] - CAMERA_PANEL[0]
        panel_h = CAMERA_PANEL[3] - CAMERA_PANEL[1]
        scale = min(panel_w / image.width, panel_h / image.height)
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        left = CAMERA_PANEL[0] + (panel_w - new_size[0]) // 2
        top = CAMERA_PANEL[1] + (panel_h - new_size[1]) // 2
        self._image_rect = (left, top, left + new_size[0], top + new_size[1])
        background = Image.new("RGB", (panel_w, panel_h), "#0e1917")
        background.paste(image, (left - CAMERA_PANEL[0], top - CAMERA_PANEL[1]))
        canvas.paste(background, CAMERA_PANEL[:2])
        draw = ImageDraw.Draw(canvas)

        if self.state in {"RESULT", "UNCERTAIN", "ERROR"} and self.result and self.result.bbox:
            self._draw_bbox(draw, self.result.bbox, "VẬT ĐÃ CHỌN", "#00d99a", 3)
        elif self.state == "SELECT_OBJECT" and self.result:
            for index, candidate in enumerate(self.result.candidates):
                self._draw_bbox(draw, candidate.bbox, str(index + 1), "#ffd44a", 3)
        if self.state == "CALIBRATION":
            self._draw_calibration(draw)

    def _draw_bbox(self, draw: ImageDraw.ImageDraw, bbox, label, color, width) -> None:
        left, top, right, bottom = self._image_rect
        x1 = left + bbox[0] * (right - left)
        y1 = top + bbox[1] * (bottom - top)
        x2 = left + bbox[2] * (right - left)
        y2 = top + bbox[3] * (bottom - top)
        draw.rounded_rectangle((x1, y1, x2, y2), radius=7, outline=color, width=width)
        tw = draw.textlength(label, font=self.font(13, True))
        draw.rounded_rectangle((x1, max(top, y1 - 25), x1 + tw + 14, y1), radius=5, fill=color)
        draw.text((x1 + 7, max(top, y1 - 23)), label, font=self.font(13, True), fill="#10231f")

    def _draw_calibration(self, draw: ImageDraw.ImageDraw) -> None:
        left, top, right, bottom = self._image_rect
        groups = [self.calibration_points[:4], self.calibration_points[4:8]]
        colors = ("#22d3a0", "#ffcc4d")
        labels = ("TRÁI ẢNH • HỮU CƠ", "PHẢI ẢNH • VÔ CƠ")
        for group, color, label in zip(groups, colors, labels):
            pixels = [
                (left + x * (right - left), top + y * (bottom - top))
                for x, y in group
            ]
            if len(pixels) >= 2:
                draw.line(pixels, fill=color, width=3)
            if len(pixels) == 4:
                draw.line((pixels[-1], pixels[0]), fill=color, width=3)
            for number, (x, y) in enumerate(pixels, 1):
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline="#10231f", width=2)
                draw.text((x - 4, y - 7), str(number), font=self.font(10, True), fill="#10231f")
            if pixels:
                x, y = pixels[0]
                draw.rounded_rectangle((x, y + 12, x + 155, y + 36), radius=5, fill=color)
                draw.text((x + 6, y + 16), label, font=self.font(11, True), fill="#10231f")

    def _draw_right_panel(self, draw: ImageDraw.ImageDraw) -> None:
        draw.rounded_rectangle((556, 52, 790, 470), radius=18, fill="#ffffff", outline="#dbe8e4")
        identity_name = self.identity.get("student_name") or "Chưa đọc phù hiệu"
        identity_class = self.identity.get("class_name") or "—"
        draw.text((572, 68), "HỌC SINH", font=self.font(11, True), fill="#8a9e98")
        _fit_text(draw, identity_name, (572, 87, 775, 116), self._font_path, 17, "#18342f", True)
        draw.text((572, 116), f"Lớp {identity_class}", font=self.font(13), fill="#789089")
        bin_color = "#0aa77a" if self.bins_ready else "#c18a14"
        draw.text((572, 134), f"THÙNG • {self.bin_status}", font=self.font(10, True), fill=bin_color)
        draw.line((572, 151, 774, 151), fill="#e1ebe8", width=1)

        state_title, state_body = self._state_copy()
        draw.text((572, 163), state_title, font=self.font(18, True), fill="#123d34")
        _multiline(draw, state_body, (572, 193), 27, self.font(13), "#647d76", 27)

        if self.state == "RESULT" and self.result:
            category = "HỮU CƠ" if self.result.category == "organic" else "VÔ CƠ"
            color = "#0aa77a" if self.result.category == "organic" else "#d49b13"
            draw.rounded_rectangle((572, 250, 774, 324), radius=12, fill="#edf9f5")
            _fit_text(draw, self.result.waste_name, (584, 260, 762, 283), self._font_path, 17, "#12352f", True)
            draw.text((584, 289), category, font=self.font(13, True), fill=color)
            side = "THÙNG TRÁI ẢNH" if self.result.bin_recommendation == "image_left" else "THÙNG PHẢI ẢNH"
            draw.text((584, 307), side, font=self.font(11, True), fill="#57716a")

        for label, rect in self._buttons().items():
            text, fill, ink = self._button_style(label)
            draw.rounded_rectangle(rect, radius=12, fill=fill, outline="#cdded9", width=1)
            tw = draw.textlength(text, font=self.font(14, True))
            tx = rect[0] + (rect[2] - rect[0] - tw) / 2
            ty = rect[1] + (rect[3] - rect[1] - 17) / 2
            draw.text((tx, ty), text, font=self.font(14, True), fill=ink)

    def _state_copy(self) -> tuple[str, str]:
        if self.state == "PREVIEW":
            return "Đưa vật vào khung", "Giữ vật tương đối gần camera rồi bấm Chụp nhận diện."
        if self.state == "CAPTURING":
            return "Đang lấy nét…", "Giữ nguyên vật trong giây lát."
        if self.state == "ANALYZING":
            return "Đang phân tích…", "Ảnh đã được giữ nguyên. Gemini đang kiểm tra vật và vật liệu."
        if self.state == "SELECT_OBJECT":
            return "Chọn một vật", "Chạm trực tiếp vào khung của vật muốn nhận diện."
        if self.state == "RESULT":
            return "Kết quả", "Đây là hướng dẫn chọn thùng; lượt này chưa cộng hoặc trừ điểm."
        if self.state == "CALIBRATION":
            count = len(self.calibration_points)
            target = "miệng thùng HỮU CƠ bên trái" if count < 4 else "miệng thùng VÔ CƠ bên phải"
            return "Căn thùng cố định", f"Hạ giấy che miệng thùng. Chạm 4 góc {target} ({count}/8)."
        if self.state == "ERROR":
            return "Không thể nhận diện", self.result.reason if self.result else "Lỗi không xác định."
        return "Chưa xác định", self.result.reason if self.result else "Hãy chụp lại với vật rõ hơn."

    def _buttons(self) -> dict[str, tuple[int, int, int, int]]:
        if self.state == "CALIBRATION":
            return {
                "cal_save": (568, 354, 774, 399),
                "cal_undo": (568, 405, 666, 454),
                "cal_cancel": (676, 405, 774, 454),
            }
        primary = "capture" if self.state == "PREVIEW" else "retake"
        return {
            primary: (568, 342, 774, 397),
            "calibrate": (568, 405, 666, 454),
            "exit": (676, 405, 774, 454),
        }

    @staticmethod
    def _button_style(action: str) -> tuple[str, str, str]:
        styles = {
            "capture": ("CHỤP NHẬN DIỆN", "#04c995", "#082f27"),
            "retake": ("CHỤP LẠI", "#04c995", "#082f27"),
            "calibrate": ("CĂN THÙNG", "#edf5f2", "#315b52"),
            "exit": ("THOÁT", "#fff0ed", "#a33f31"),
            "cal_save": ("LƯU 2 MIỆNG THÙNG", "#04c995", "#082f27"),
            "cal_undo": ("HOÀN TÁC", "#edf5f2", "#315b52"),
            "cal_cancel": ("HỦY", "#fff0ed", "#a33f31"),
        }
        return styles[action]

    def font(self, size: int, bold: bool = False):
        path = self._font_path[1 if bold else 0]
        return ImageFont.truetype(path, size) if path else ImageFont.load_default()


def _find_font() -> tuple[Optional[str], Optional[str]]:
    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ]
    for regular, bold in candidates:
        if Path(regular).exists() and Path(bold).exists():
            return regular, bold
    return None, None


def _fit_text(draw, text, rect, font_paths, max_size, fill, bold=False) -> None:
    path = font_paths[1 if bold else 0]
    for size in range(max_size, 9, -1):
        font = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        if draw.textlength(str(text), font=font) <= rect[2] - rect[0]:
            draw.text((rect[0], rect[1]), str(text), font=font, fill=fill)
            return


def _multiline(draw, text, origin, max_chars, font, fill, line_height) -> None:
    words = str(text).split()
    lines: list[str] = []
    line = ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if len(candidate) > max_chars and line:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    for index, value in enumerate(lines[:4]):
        draw.text((origin[0], origin[1] + index * line_height), value, font=font, fill=fill)


def _inside(rect, x, y) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _point_in_bbox(point, bbox) -> bool:
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]
