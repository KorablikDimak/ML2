"""SmolVLM2-500M video classifier (zero-shot).

Вместо обученной головы модель генерирует текстовый ответ о содержимом
кадра, а ответ сопоставляется с классом из pets_metadata (только точное
совпадение названия класса без учёта регистра). Для нераспознанных ответов
равномерно распределяется вероятность между всеми классами.
Формат ответа задаётся выбранным файлом промпта из директории prompts/.

Зависимости: torch, transformers>=4.47, Pillow, numpy, opencv-python, tqdm,
matplotlib.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, SmolVLMForConditionalGeneration

# Категории category_2 из pets_metadata с числом видео больше 5.
PET_CLASSES: list[str] = [
    "Birds",  # 28
    "Bugs",  # 13
    "Cats",  # 23
    "Dogs",  # 51
    "Fish",  # 21
    "Horses",  # 27
    "Rabbits",  # 8
    "Reptiles",  # 8
]

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DEFAULT_SAMPLE_FPS = 0.1  # как DEFAULT_FPS в extract_frames.py
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}


def normalize_text(value: str) -> str:
    """Нормализация ответа модели: нижний регистр, без пунктуации."""
    value = value.casefold().strip()
    value = re.sub(r"[^a-z0-9 ]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def match_class(text: str, classes: list[str]) -> str | None:
    """Сопоставление текстового ответа с классом из pets_metadata.

    Разрешено только точное совпадение с названием класса (без учёта
    регистра и пунктуации). Любой другой ответ считается нераспознанным.
    """
    normalized = normalize_text(text)
    if not normalized:
        return None

    for class_name in classes:
        if normalized == normalize_text(class_name):
            return class_name

    return None


def capture_prop_frames(video_path: Path) -> int:
    """Общее число кадров в видео (метаданные, без декодирования)."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return int(count) if math.isfinite(count) and count > 0 else 0
    finally:
        capture.release()


def _iter_frames(video_path: Path, sample_fps: float) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise IOError(f"Unreadable video: {video_path}")

    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Invalid FPS: {video_path}")

        effective_fps = min(sample_fps, source_fps)
        frame_interval = source_fps / effective_fps

        frame_index = 0
        sample_index = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            target_frame = round(sample_index * frame_interval)
            if frame_index >= target_frame:
                yield frame
                sample_index += 1
            frame_index += 1
    finally:
        capture.release()


def _prepare_image(frame: np.ndarray) -> Image.Image:
    """Нормализация кадра: BGR uint8 -> RGB PIL -> float [0, 1]."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).convert("RGB")
    image.thumbnail((512, 512), Image.LANCZOS)
    return image


class SmolVLMVideoClassifier:
    """Загружает SmolVLM2-500M внутри себя и классифицирует видео (zero-shot)."""

    def __init__(
            self,
            model_id: str = DEFAULT_MODEL_ID,
            device: str | None = None,
            dtype: torch.dtype | None = None,
            classes: list[str] | None = None,
    ) -> None:
        self.classes = list(classes) if classes else list(PET_CLASSES)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa"
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_frame(self, frame: np.ndarray, prompt: str) -> torch.Tensor:
        """Вектор признаков кадра: скрытые состояния последнего слоя.

        Оставлен для совместимости интерфейса (используется при обучении
        головы или других головок поверх SmolVLM2).
        """
        image = _prepare_image(frame)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        inputs = self.processor(text=text, images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[-1]
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return embedding[0]

    @torch.no_grad()
    def _generate_answer(self, frame: np.ndarray, prompt: str) -> str:
        """Генерирует ответ модели на кадр (greedy, коротко).

        Промпт из файла передаётся как есть: список классов и формат
        ответа уже заданы в выбранном prompt-файле.
        """
        image = _prepare_image(frame)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        inputs = self.processor(text=text, images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        generated = self.model.generate(
            **inputs,
            max_new_tokens=12,
            do_sample=False,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        # Отрезаем промпт, оставляем только сгенерированные токены.
        new_tokens = generated[0, inputs["input_ids"].shape[1]:]
        answer = self.processor.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        )
        return answer.strip()

    def classify_frame(self, frame: np.ndarray, prompt: str) -> str:
        """Кадр + промпт -> текстовый ответ модели."""
        return self._generate_answer(frame, prompt)

    def classify_embedding(
            self, embedding: torch.Tensor, prompt: str
    ) -> dict[str, float]:
        """Совместимость интерфейса: вектор признаков -> класс:вероятность.

        В zero-shot-версии классификация идёт по тексту, а не по вектору,
        поэтому метод отдаёт равномерное распределение.
        """
        uniform = 1.0 / len(self.classes)
        return {class_name: uniform for class_name in self.classes}

    @torch.no_grad()
    def classify_video(
            self,
            video_path: str | Path,
            prompt_path: str | Path,
            sample_fps: float = DEFAULT_SAMPLE_FPS,
            progress: bool = True,
    ) -> dict[str, float]:
        video_path = Path(video_path)
        if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video extension: {video_path}")

        prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError("Prompt file is empty.")
        if not math.isfinite(sample_fps) or sample_fps <= 0:
            raise ValueError("FPS must be a positive number.")

        # Оценка числа выбранных кадров для прогресс-бара.
        source_fps = 0.0
        probe = cv2.VideoCapture(str(video_path))
        if probe.isOpened():
            fps_value = probe.get(cv2.CAP_PROP_FPS)
            source_fps = fps_value if math.isfinite(fps_value) and fps_value > 0 else 0.0
        probe.release()
        if source_fps > 0:
            interval = source_fps / min(sample_fps, source_fps)
            total_selected = max(1, math.ceil(capture_prop_frames(video_path) / interval))
        else:
            total_selected = None

        iterator = _iter_frames(video_path, sample_fps)
        if progress:
            # position=1 — бар кадра рисуется под баром видео (position=0),
            iterator = tqdm(iterator, total=total_selected, desc="  Кадры", unit="кадр", position=1)

        answer_scores = {class_name: 0.0 for class_name in self.classes}
        frames_processed = 0
        for frame in iterator:
            answer = self.classify_frame(frame, prompt)
            matched = match_class(answer, self.classes)
            if matched is not None:
                answer_scores[matched] += 1.0
            else:
                uniform_score = 1.0 / len(self.classes)
                for class_name in self.classes:
                    answer_scores[class_name] += uniform_score
            frames_processed += 1

        if frames_processed == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")

        probabilities = {
            class_name: answer_scores[class_name] / frames_processed
            for class_name in self.classes
        }

        return dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))

    def close(self) -> None:
        del self.model, self.processor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def __enter__(self) -> "SmolVLMVideoClassifier":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
