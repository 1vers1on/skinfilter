#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import io
import sys
from pathlib import Path

import cv2
import numpy as np

try:
	import mediapipe as mp
except Exception:  # pragma: no cover - optional dependency
	mp = None

try:
	from PIL import Image, ImageOps
except Exception:  # pragma: no cover - optional dependency
	Image = None
	ImageOps = None


def _to_unit_strength(value: float) -> float:
	return float(np.clip(value / 100.0, 0.0, 1.0))


def _resize_if_needed(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
	if max_side <= 0:
		return image, 1.0

	h, w = image.shape[:2]
	current_max = max(h, w)
	if current_max <= max_side:
		return image, 1.0

	scale = max_side / float(current_max)
	resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
	return resized, scale


def _normalize_map(values: np.ndarray, eps: float = 1e-6) -> np.ndarray:
	min_v = float(values.min())
	max_v = float(values.max())
	return (values - min_v) / (max_v - min_v + eps)


def _build_person_mask(image_bgr: np.ndarray) -> np.ndarray:
	h, w = image_bgr.shape[:2]

	if mp is None:
		return np.ones((h, w), dtype=np.float32)

	rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
	model_order = (1, 0) if max(h, w) >= 960 else (0, 1)
	masks: list[np.ndarray] = []

	for model_selection in model_order:
		try:
			with mp.solutions.selfie_segmentation.SelfieSegmentation(
				model_selection=model_selection
			) as segmenter:
				result = segmenter.process(rgb)
		except Exception:
			continue

		if result.segmentation_mask is None:
			continue

		masks.append(result.segmentation_mask.astype(np.float32))

	if not masks:
		return np.ones((h, w), dtype=np.float32)

	raw_mask = np.maximum.reduce(masks)
	confidence = np.clip((raw_mask - 0.12) / 0.80, 0.0, 1.0)

	hard = (confidence > 0.34).astype(np.uint8)
	k_small = max(3, int(min(h, w) * 0.006))
	if k_small % 2 == 0:
		k_small += 1
	k_large = max(5, int(min(h, w) * 0.014))
	if k_large % 2 == 0:
		k_large += 1

	kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
	kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_large, k_large))
	hard = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, kernel_large, iterations=1)
	hard = cv2.morphologyEx(hard, cv2.MORPH_OPEN, kernel_small, iterations=1)

	count, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
	if count > 1:
		largest_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
		min_area = max(int(h * w * 0.0012), int(largest_area * 0.02))
		cleaned = np.zeros_like(hard)
		for idx in range(1, count):
			area = stats[idx, cv2.CC_STAT_AREA]
			if area >= min_area:
				cleaned[labels == idx] = 1
		hard = cleaned

	sigma = max(1.8, min(h, w) * 0.010)
	soft = cv2.GaussianBlur(hard.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
	mask = np.maximum(soft, confidence * 0.60)
	return np.clip(mask, 0.0, 1.0)


def _build_skin_mask(image_bgr: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
	work = cv2.GaussianBlur(image_bgr, (5, 5), 0)
	b, g, r = cv2.split(work)
	h_img, w_img = image_bgr.shape[:2]

	max_c = np.maximum(np.maximum(r, g), b)
	min_c = np.minimum(np.minimum(r, g), b)

	rgb_rule_primary = (
		(r > 35)
		& (g > 20)
		& (b > 10)
		& ((max_c - min_c) > 12)
		& (np.abs(r - g) > 8)
		& (r > g)
		& (r > b)
	)
	rgb_rule_secondary = (
		(r > 220) & (g > 210) & (b > 170) & (np.abs(r - g) <= 20) & (r > b) & (g > b)
	)

	ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
	y, cr, cb = cv2.split(ycrcb)
	ycrcb_rule = (cr >= 128) & (cr <= 185) & (cb >= 75) & (cb <= 145) & (y >= 20)

	hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
	h_h, s, v = cv2.split(hsv)
	hsv_rule = ((h_h <= 25) | (h_h >= 160)) & (s >= 18) & (s <= 220) & (v >= 25)

	lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
	l_channel, a_channel, b_channel = cv2.split(lab)
	lab_rule = (
		(a_channel >= 120)
		& (a_channel <= 173)
		& (b_channel >= 120)
		& (b_channel <= 180)
		& (l_channel >= 20)
	)

	rgb_rule = rgb_rule_primary | rgb_rule_secondary
	votes = (
		rgb_rule.astype(np.uint8)
		+ ycrcb_rule.astype(np.uint8)
		+ hsv_rule.astype(np.uint8)
		+ lab_rule.astype(np.uint8)
	)

	skin = (votes >= 2) | (ycrcb_rule & lab_rule) | (rgb_rule_primary & hsv_rule)
	skin &= ~((s < 24) & (v > 200))
	skin &= person_mask > 0.16

	skin_u8 = skin.astype(np.uint8)
	k_small = max(3, int(min(h_img, w_img) * 0.004))
	if k_small % 2 == 0:
		k_small += 1
	k_large = max(5, int(min(h_img, w_img) * 0.010))
	if k_large % 2 == 0:
		k_large += 1
	kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
	kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_large, k_large))
	skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_OPEN, kernel_small, iterations=1)
	skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_CLOSE, kernel_large, iterations=1)

	count, labels, stats, _ = cv2.connectedComponentsWithStats(skin_u8, connectivity=8)
	min_area = max(64, int(image_bgr.shape[0] * image_bgr.shape[1] * 0.00005))
	cleaned = np.zeros_like(skin_u8)
	for idx in range(1, count):
		area = stats[idx, cv2.CC_STAT_AREA]
		if area < min_area:
			continue
		cleaned[labels == idx] = 1

	cleaned = cv2.erode(cleaned, kernel_small, iterations=1)
	sigma = max(1.2, min(h_img, w_img) * 0.004)
	skin_soft = cv2.GaussianBlur(cleaned.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
	skin_soft = np.where(skin_soft > 0.08, skin_soft, 0.0)
	skin_soft *= np.clip(person_mask * 1.15, 0.0, 1.0)
	return np.clip(skin_soft, 0.0, 1.0)


def _build_detail_allowance_mask(image_bgr: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
	if np.count_nonzero(skin_mask > 0.05) == 0:
		return np.ones(image_bgr.shape[:2], dtype=np.float32)

	gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
	base = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.8, sigmaY=1.8)
	high_freq = np.abs(gray - base)

	grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
	grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
	grad_mag = cv2.magnitude(grad_x, grad_y)

	texture = high_freq * 0.6 + grad_mag * 0.4
	texture_on_skin = texture[skin_mask > 0.05]
	if texture_on_skin.size == 0:
		return np.ones(image_bgr.shape[:2], dtype=np.float32)

	low = float(np.percentile(texture_on_skin, 50.0))
	high = float(np.percentile(texture_on_skin, 88.0))
	if high <= low + 1e-3:
		return np.ones(image_bgr.shape[:2], dtype=np.float32)

	detail_score = np.clip((texture - low) / (high - low), 0.0, 1.0)
	detail_score = cv2.GaussianBlur(detail_score, (0, 0), sigmaX=1.2, sigmaY=1.2)

	allowance = 1.0 - detail_score * 0.9
	return np.clip(allowance.astype(np.float32), 0.08, 1.0)


def _build_feature_protection_mask(image_bgr: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
	if np.count_nonzero(skin_mask > 0.05) == 0:
		return np.zeros(image_bgr.shape[:2], dtype=np.float32)

	gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
	grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
	grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
	grad_mag = cv2.magnitude(grad_x, grad_y)
	lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

	hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
	_, s, _ = cv2.split(hsv)
	b, g, r = cv2.split(image_bgr)

	texture = _normalize_map(grad_mag * 0.65 + lap * 0.35)
	saturation = np.clip((s.astype(np.float32) - 30.0) / 170.0, 0.0, 1.0)
	redness = np.clip((r.astype(np.float32) - g.astype(np.float32) - 8.0) / 90.0, 0.0, 1.0)

	protect = texture * 0.62 + saturation * 0.24 + redness * 0.14
	protect *= skin_mask
	protect = cv2.GaussianBlur(protect, (0, 0), sigmaX=1.4, sigmaY=1.4)
	return np.clip(protect.astype(np.float32), 0.0, 1.0)


def _apply_foundation(
	image_bgr: np.ndarray,
	skin_mask: np.ndarray,
	detail_allowance: np.ndarray,
	foundation: float,
) -> np.ndarray:
	if foundation <= 0.0:
		return image_bgr.copy()

	sigma_color = 18.0 + foundation * 38.0
	sigma_space = 4.0 + foundation * 12.0

	bilateral = cv2.bilateralFilter(
		image_bgr, d=0, sigmaColor=sigma_color, sigmaSpace=sigma_space
	)
	edge_preserved = cv2.edgePreservingFilter(
		bilateral,
		flags=1,
		sigma_s=int(20 + foundation * 55),
		sigma_r=float(0.14 + foundation * 0.20),
	)
	smooth = cv2.addWeighted(bilateral, 0.45, edge_preserved, 0.55, 0.0)

	smooth_lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
	l, a, b = cv2.split(smooth_lab)
	mean_a = cv2.GaussianBlur(a, (0, 0), sigmaX=12.0, sigmaY=12.0)
	mean_b = cv2.GaussianBlur(b, (0, 0), sigmaX=12.0, sigmaY=12.0)
	a = a + (mean_a - a) * (0.12 + foundation * 0.20)
	b = b + (mean_b - b) * (0.12 + foundation * 0.20)
	l = np.clip(l * (1.0 + foundation * 0.04), 0.0, 255.0)

	smooth_toned = cv2.cvtColor(
		cv2.merge([l, np.clip(a, 0.0, 255.0), np.clip(b, 0.0, 255.0)]).astype(np.uint8),
		cv2.COLOR_LAB2BGR,
	)

	alpha = skin_mask[..., None] * detail_allowance[..., None] * (0.14 + foundation * 0.54)
	out = image_bgr.astype(np.float32) * (1.0 - alpha) + smooth_toned.astype(np.float32) * alpha
	return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_concealer(
	image_bgr: np.ndarray,
	skin_mask: np.ndarray,
	detail_allowance: np.ndarray,
	concealer: float,
) -> np.ndarray:
	if concealer <= 0.0:
		return image_bgr.copy()

	denoise_h = float(4.0 + concealer * 12.0)
	denoised = cv2.fastNlMeansDenoisingColored(
		image_bgr,
		None,
		h=denoise_h,
		hColor=denoise_h,
		templateWindowSize=7,
		searchWindowSize=21,
	)

	lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
	l = lab[:, :, 0].astype(np.float32)
	base_l = cv2.GaussianBlur(l, (0, 0), sigmaX=2.0 + concealer * 3.0, sigmaY=2.0 + concealer * 3.0)
	detail = np.abs(l - base_l)

	detail_on_skin = detail[skin_mask > 0.05]
	if detail_on_skin.size == 0:
		return image_bgr.copy()

	percentile = 72.0 - concealer * 30.0
	threshold = float(np.percentile(detail_on_skin, percentile))

	blemish_mask = (detail >= threshold).astype(np.float32)
	blemish_mask *= skin_mask * detail_allowance
	blemish_mask = cv2.GaussianBlur(blemish_mask, (0, 0), sigmaX=1.4, sigmaY=1.4)
	blemish_mask = np.clip(blemish_mask, 0.0, 1.0)

	alpha = blemish_mask[..., None] * (0.24 + concealer * 0.56)
	out = image_bgr.astype(np.float32) * (1.0 - alpha) + denoised.astype(np.float32) * alpha

	out_lab = cv2.cvtColor(np.clip(out, 0.0, 255.0).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
	out_a = out_lab[:, :, 1]
	out_b = out_lab[:, :, 2]
	blur_a = cv2.GaussianBlur(out_a, (0, 0), sigmaX=6.0, sigmaY=6.0)
	blur_b = cv2.GaussianBlur(out_b, (0, 0), sigmaX=6.0, sigmaY=6.0)
	chroma_alpha = skin_mask * detail_allowance * (0.03 + concealer * 0.12)
	out_lab[:, :, 1] = out_a * (1.0 - chroma_alpha) + blur_a * chroma_alpha
	out_lab[:, :, 2] = out_b * (1.0 - chroma_alpha) + blur_b * chroma_alpha

	return cv2.cvtColor(np.clip(out_lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
	if not image_bytes:
		raise ValueError("Uploaded image is empty")

	arr = np.frombuffer(image_bytes, dtype=np.uint8)
	decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
	if decoded is not None:
		return decoded

	if Image is None or ImageOps is None:
		raise ValueError(
			"Could not decode uploaded image. Install pillow for broader image support."
		)

	try:
		with Image.open(io.BytesIO(image_bytes)) as pil_img:
			pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
			rgb = np.array(pil_img)
			return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
	except Exception as exc:
		raise ValueError("Could not decode uploaded image") from exc


def process_frame(
	image_bgr: np.ndarray,
	foundation_slider: float,
	concealer_slider: float,
	max_side: int,
) -> np.ndarray:
	work_image, scale = _resize_if_needed(image_bgr, max_side=max_side)

	person_mask = _build_person_mask(work_image)
	skin_mask = _build_skin_mask(work_image, person_mask=person_mask)
	detail_allowance = _build_detail_allowance_mask(work_image, skin_mask=skin_mask)
	feature_protection = _build_feature_protection_mask(work_image, skin_mask=skin_mask)
	detail_allowance = np.clip(detail_allowance * (1.0 - feature_protection * 0.82), 0.06, 1.0)

	foundation = _to_unit_strength(foundation_slider)
	concealer = _to_unit_strength(concealer_slider)

	filtered = _apply_foundation(
		work_image,
		skin_mask=skin_mask,
		detail_allowance=detail_allowance,
		foundation=foundation,
	)
	filtered = _apply_concealer(
		filtered,
		skin_mask=skin_mask,
		detail_allowance=detail_allowance,
		concealer=concealer,
	)

	if scale != 1.0:
		filtered = cv2.resize(
			filtered,
			(image_bgr.shape[1], image_bgr.shape[0]),
			interpolation=cv2.INTER_CUBIC,
		)

	return filtered


def process_image(
	input_path: Path,
	output_path: Path,
	foundation_slider: float,
	concealer_slider: float,
	max_side: int,
) -> None:
	image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
	if image is None:
		raise ValueError(f"Could not read image: {input_path}")

	filtered = process_frame(
		image_bgr=image,
		foundation_slider=foundation_slider,
		concealer_slider=concealer_slider,
		max_side=max_side,
	)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	ok = cv2.imwrite(str(output_path), filtered)
	if not ok:
		raise ValueError(f"Could not write image: {output_path}")


def _parse_float_clamped(raw_value: str | None, default: float, min_value: float, max_value: float) -> float:
	try:
		value = default if raw_value is None else float(raw_value)
	except ValueError:
		value = default
	return float(np.clip(value, min_value, max_value))


def _parse_int_clamped(raw_value: str | None, default: int, min_value: int, max_value: int) -> int:
	try:
		value = default if raw_value is None else int(raw_value)
	except ValueError:
		value = default
	return int(np.clip(value, min_value, max_value))


def _build_web_app(default_max_side: int):
	try:
		flask_module = importlib.import_module("flask")
	except Exception as exc:
		raise RuntimeError("Web mode requires Flask. Install with: pip install flask") from exc

	flask_cls = getattr(flask_module, "Flask")
	response_cls = getattr(flask_module, "Response")
	request_obj = getattr(flask_module, "request")
	send_file_fn = getattr(flask_module, "send_file")

	app = flask_cls(__name__)
	app.config["DEFAULT_MAX_SIDE"] = int(default_max_side)

	@app.get("/")
	def index():
		html = """<!doctype html>
<html lang="en">
<head>
	<meta charset="utf-8">
	<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
	<title>Beauty Filter Studio</title>
	<style>
		:root {
			--bg0: #fff6ee;
			--bg1: #f3fbf7;
			--bg2: #fff2dc;
			--panel: #ffffffcc;
			--ink: #1b1d24;
			--muted: #5c6172;
			--accent: #ff6f4d;
			--accent-2: #00a896;
			--line: #e6d8c8;
			--shadow: 0 14px 45px rgba(31, 28, 23, 0.14);
			--radius-xl: 22px;
			--radius-md: 14px;
			--radius-sm: 10px;
		}

		* { box-sizing: border-box; }

		body {
			margin: 0;
			min-height: 100dvh;
			font-family: "Avenir Next", "Gill Sans", "Trebuchet MS", sans-serif;
			color: var(--ink);
			background:
				radial-gradient(circle at 15% -10%, #ffdcbf 0%, transparent 35%),
				radial-gradient(circle at 93% 0%, #b8f5ea 0%, transparent 32%),
				linear-gradient(130deg, var(--bg0), var(--bg1) 48%, var(--bg2));
			overflow-x: hidden;
		}

		.glow {
			position: fixed;
			z-index: -1;
			filter: blur(10px);
			opacity: 0.6;
			pointer-events: none;
			animation: float 9s ease-in-out infinite;
		}

		.glow.one {
			width: 220px;
			height: 220px;
			background: #ffd2a0;
			border-radius: 42% 58% 67% 33% / 38% 32% 68% 62%;
			left: -50px;
			top: 22vh;
		}

		.glow.two {
			width: 260px;
			height: 260px;
			background: #98ebdd;
			border-radius: 63% 37% 45% 55% / 55% 62% 38% 45%;
			right: -70px;
			top: 45vh;
			animation-delay: -2.2s;
		}

		@keyframes float {
			0%, 100% { transform: translateY(0px) rotate(0deg); }
			50% { transform: translateY(-18px) rotate(4deg); }
		}

		.wrap {
			width: min(1160px, 100% - 1.5rem);
			margin: clamp(14px, 2.8vw, 30px) auto;
			display: grid;
			gap: 14px;
			opacity: 0;
			transform: translateY(14px);
			animation: reveal 0.55s ease forwards;
		}

		@keyframes reveal {
			to {
				opacity: 1;
				transform: translateY(0);
			}
		}

		.hero {
			border: 1px solid var(--line);
			border-radius: var(--radius-xl);
			background: linear-gradient(150deg, #fff 0%, #fffbf5 44%, #ecfff9 100%);
			box-shadow: var(--shadow);
			padding: clamp(16px, 2.6vw, 30px);
			display: grid;
			gap: 8px;
		}

		.title {
			margin: 0;
			line-height: 0.95;
			letter-spacing: 0.02em;
			font-size: clamp(1.8rem, 5.8vw, 3.3rem);
			font-weight: 800;
			text-transform: uppercase;
		}

		.title .accent { color: var(--accent); }

		.subtitle {
			margin: 0;
			color: var(--muted);
			font-size: clamp(0.92rem, 2.4vw, 1.05rem);
			max-width: 70ch;
		}

		.layout {
			display: grid;
			gap: 14px;
			grid-template-columns: 360px minmax(0, 1fr);
		}

		.panel {
			border: 1px solid var(--line);
			border-radius: var(--radius-xl);
			background: var(--panel);
			backdrop-filter: blur(6px);
			box-shadow: var(--shadow);
		}

		.controls {
			padding: 16px;
			display: grid;
			gap: 14px;
			align-content: start;
		}

		.section-title {
			margin: 0;
			font-size: 0.9rem;
			color: var(--muted);
			text-transform: uppercase;
			letter-spacing: 0.12em;
			font-weight: 700;
		}

		.chip-row {
			display: grid;
			grid-template-columns: repeat(2, minmax(0, 1fr));
			gap: 10px;
		}

		.chip-btn {
			display: inline-flex;
			justify-content: center;
			align-items: center;
			text-align: center;
			border: 1px solid var(--line);
			border-radius: 999px;
			padding: 12px;
			background: white;
			font-weight: 700;
			font-size: 0.9rem;
			cursor: pointer;
			transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
		}

		.chip-btn:hover {
			transform: translateY(-1px);
			border-color: #d8c2a5;
			box-shadow: 0 5px 16px rgba(22, 18, 12, 0.08);
		}

		.chip-btn input {
			display: none;
		}

		.stack {
			display: grid;
			gap: 8px;
		}

		.label-row {
			display: flex;
			align-items: baseline;
			justify-content: space-between;
			gap: 10px;
			font-size: 0.95rem;
		}

		.value {
			color: #3f4655;
			font-weight: 700;
			min-width: 36px;
			text-align: right;
		}

		input[type="range"] {
			width: 100%;
			accent-color: var(--accent-2);
		}

		.select {
			width: 100%;
			border: 1px solid var(--line);
			border-radius: 10px;
			padding: 10px;
			background: #fff;
			color: #29303f;
			font: inherit;
		}

		.actions {
			display: flex;
			gap: 10px;
			flex-wrap: wrap;
		}

		.btn {
			appearance: none;
			border: none;
			border-radius: 12px;
			padding: 12px 16px;
			cursor: pointer;
			font-weight: 800;
			font-size: 0.95rem;
			letter-spacing: 0.02em;
			transition: transform 0.14s ease, filter 0.14s ease;
		}

		.btn:disabled {
			opacity: 0.6;
			cursor: wait;
		}

		.btn.primary {
			background: linear-gradient(140deg, var(--accent), #ff935a);
			color: white;
		}

		.btn.secondary {
			background: #e5fff8;
			color: #0d7668;
		}

		.btn:hover:not(:disabled) {
			transform: translateY(-1px);
			filter: saturate(1.08);
		}

		.status {
			min-height: 1.4em;
			margin: 0;
			color: #364056;
			font-size: 0.9rem;
		}

		.gallery {
			padding: 14px;
			display: grid;
			grid-template-columns: repeat(2, minmax(0, 1fr));
			gap: 12px;
		}

		.card {
			border: 1px solid var(--line);
			border-radius: var(--radius-md);
			background: #fff;
			overflow: hidden;
			min-height: 280px;
			display: grid;
			grid-template-rows: auto minmax(0, 1fr);
		}

		.card h3 {
			margin: 0;
			padding: 10px 12px;
			font-size: 0.88rem;
			text-transform: uppercase;
			letter-spacing: 0.08em;
			color: #4f586c;
			border-bottom: 1px solid #f0e8dd;
		}

		.canvas {
			padding: 10px;
			display: grid;
			place-items: center;
			background: repeating-linear-gradient(
				-45deg,
				#fff,
				#fff 10px,
				#fdf9f2 10px,
				#fdf9f2 20px
			);
		}

		.canvas img {
			width: 100%;
			max-height: 64dvh;
			object-fit: contain;
			border-radius: var(--radius-sm);
			border: 1px solid #f1e5d5;
			opacity: 0;
			transform: scale(0.99);
			transition: opacity 0.2s ease, transform 0.2s ease;
		}

		.canvas img.ready {
			opacity: 1;
			transform: scale(1);
		}

		.hint {
			color: #5c6270;
			font-size: 0.86rem;
			line-height: 1.38;
			margin: 0;
		}

		@media (max-width: 980px) {
			.layout {
				grid-template-columns: 1fr;
			}

			.gallery {
				grid-template-columns: 1fr;
			}

			.card {
				min-height: 240px;
			}
		}
	</style>
</head>
<body>
	<div class="glow one"></div>
	<div class="glow two"></div>
	<main class="wrap">
		<section class="hero">
			<h1 class="title">Beauty <span class="accent">Filter</span> Studio</h1>
			<p class="subtitle">Works on desktop and mobile. On iPhone/iPad, tap the camera button to take a live photo in Safari and process it instantly.</p>
		</section>

		<section class="layout">
			<form id="beautyForm" class="panel controls" autocomplete="off">
				<p class="section-title">Photo Input</p>
				<div class="chip-row">
					<label class="chip-btn" for="pickPhoto">
						Choose Photo
						<input id="pickPhoto" name="photo" type="file" accept="image/*">
					</label>
					<label class="chip-btn" for="capturePhoto">
						Use Camera
						<input id="capturePhoto" name="photo_camera" type="file" accept="image/*" capture="environment">
					</label>
				</div>

				<div class="stack">
					<div class="label-row">
						<label for="foundation">Foundation</label>
						<span class="value" id="foundationValue">55</span>
					</div>
					<input id="foundation" name="foundation" type="range" min="0" max="100" step="1" value="55">
				</div>

				<div class="stack">
					<div class="label-row">
						<label for="concealer">Concealer</label>
						<span class="value" id="concealerValue">50</span>
					</div>
					<input id="concealer" name="concealer" type="range" min="0" max="100" step="1" value="50">
				</div>

				<div class="stack">
					<label for="maxSide">Processing Size</label>
					<select id="maxSide" name="max_side" class="select">
						<option value="0">Original (slowest, highest detail)</option>
						<option value="1024">1024 (fast)</option>
						<option value="1280">1280</option>
						<option value="1600" selected>1600 (default)</option>
						<option value="2048">2048 (slower)</option>
					</select>
				</div>

				<div class="actions">
					<button id="processBtn" class="btn primary" type="submit">Apply Filter</button>
					<a id="downloadBtn" class="btn secondary" href="#" download="filtered.jpg" style="display:none;text-decoration:none;">Download</a>
				</div>

				<p id="status" class="status">Pick a photo to begin.</p>
				<p class="hint">Tip: iOS camera capture works best when this page is opened directly in Safari over local network or localhost.</p>
			</form>

			<section class="panel gallery">
				<article class="card">
					<h3>Original</h3>
					<div class="canvas">
						<img id="beforeImage" alt="Original preview">
					</div>
				</article>
				<article class="card">
					<h3>Filtered</h3>
					<div class="canvas">
						<img id="afterImage" alt="Filtered preview">
					</div>
				</article>
			</section>
		</section>
	</main>

	<script>
		const form = document.getElementById("beautyForm");
		const pickPhoto = document.getElementById("pickPhoto");
		const capturePhoto = document.getElementById("capturePhoto");
		const processBtn = document.getElementById("processBtn");
		const downloadBtn = document.getElementById("downloadBtn");
		const statusEl = document.getElementById("status");
		const beforeImage = document.getElementById("beforeImage");
		const afterImage = document.getElementById("afterImage");
		const foundation = document.getElementById("foundation");
		const concealer = document.getElementById("concealer");
		const foundationValue = document.getElementById("foundationValue");
		const concealerValue = document.getElementById("concealerValue");
		const maxSide = document.getElementById("maxSide");
		const foundationStorageKey = "beautyFilter.foundation";
		const concealerStorageKey = "beautyFilter.concealer";

		let activeFile = null;
		let resultUrl = "";
		const defaultMaxSide = "__DEFAULT_MAX_SIDE__";
		const optionExists = Array.from(maxSide.options).some((o) => o.value === defaultMaxSide);
		if (optionExists) {
			maxSide.value = defaultMaxSide;
		}

		function updateSliderText() {
			foundationValue.textContent = foundation.value;
			concealerValue.textContent = concealer.value;
		}

		function readStoredSliderValue(key, fallbackValue) {
			try {
				const raw = localStorage.getItem(key);
				if (raw === null) {
					return fallbackValue;
				}
				const parsed = Number.parseInt(raw, 10);
				if (!Number.isFinite(parsed)) {
					return fallbackValue;
				}
				return String(Math.max(0, Math.min(100, parsed)));
			} catch (_err) {
				return fallbackValue;
			}
		}

		function storeSliderValue(key, value) {
			try {
				localStorage.setItem(key, String(value));
			} catch (_err) {
				// Ignore storage failures (for example, restricted browser modes).
			}
		}

		function restoreStoredSliderValues() {
			foundation.value = readStoredSliderValue(foundationStorageKey, foundation.value);
			concealer.value = readStoredSliderValue(concealerStorageKey, concealer.value);
		}

		function showBefore(file) {
			activeFile = file;
			const localUrl = URL.createObjectURL(file);
			beforeImage.src = localUrl;
			beforeImage.classList.add("ready");
			statusEl.textContent = "Photo selected. Adjust sliders and tap Apply Filter.";
		}

		function bindPicker(input) {
			input.addEventListener("change", () => {
				if (!input.files || !input.files[0]) {
					return;
				}
				showBefore(input.files[0]);
			});
		}

		restoreStoredSliderValues();

		foundation.addEventListener("input", () => {
			updateSliderText();
			storeSliderValue(foundationStorageKey, foundation.value);
		});
		concealer.addEventListener("input", () => {
			updateSliderText();
			storeSliderValue(concealerStorageKey, concealer.value);
		});
		updateSliderText();

		bindPicker(pickPhoto);
		bindPicker(capturePhoto);

		form.addEventListener("submit", async (event) => {
			event.preventDefault();
			if (!activeFile) {
				statusEl.textContent = "Please choose a photo first.";
				return;
			}

			processBtn.disabled = true;
			statusEl.textContent = "Processing image...";
			if (resultUrl) {
				URL.revokeObjectURL(resultUrl);
				resultUrl = "";
			}

			const data = new FormData();
			data.append("photo", activeFile);
			data.append("foundation", foundation.value);
			data.append("concealer", concealer.value);
			data.append("max_side", maxSide.value);

			try {
				const response = await fetch("/api/process", {
					method: "POST",
					body: data,
				});

				if (!response.ok) {
					const msg = await response.text();
					throw new Error(msg || "Filter request failed.");
				}

				const blob = await response.blob();
				resultUrl = URL.createObjectURL(blob);
				afterImage.src = resultUrl;
				afterImage.classList.add("ready");
				downloadBtn.href = resultUrl;
				downloadBtn.style.display = "inline-flex";
				statusEl.textContent = "Done. Download your filtered image, or long-press the filtered preview to save.";
			} catch (err) {
				statusEl.textContent = "Error: " + (err && err.message ? err.message : "Could not process image.");
			} finally {
				processBtn.disabled = false;
			}
		});
	</script>
</body>
</html>
"""
		html = html.replace("__DEFAULT_MAX_SIDE__", str(app.config["DEFAULT_MAX_SIDE"]))
		return response_cls(html, mimetype="text/html")

	@app.post("/api/process")
	def api_process():
		upload = request_obj.files.get("photo")
		if upload is None:
			return response_cls("No photo uploaded", status=400, mimetype="text/plain")

		image_bytes = upload.read()
		if not image_bytes:
			return response_cls("Uploaded photo is empty", status=400, mimetype="text/plain")

		foundation = _parse_float_clamped(request_obj.form.get("foundation"), 55.0, 0.0, 100.0)
		concealer = _parse_float_clamped(request_obj.form.get("concealer"), 50.0, 0.0, 100.0)
		max_side = _parse_int_clamped(
			request_obj.form.get("max_side"), int(app.config["DEFAULT_MAX_SIDE"]), 0, 5000
		)

		try:
			image_bgr = _decode_image_bytes(image_bytes)
			filtered = process_frame(
				image_bgr=image_bgr,
				foundation_slider=foundation,
				concealer_slider=concealer,
				max_side=max_side,
			)
		except Exception as exc:
			return response_cls(str(exc), status=400, mimetype="text/plain")

		ok, encoded = cv2.imencode(
			".jpg", filtered, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
		)
		if not ok:
			return response_cls("Could not encode output image", status=500, mimetype="text/plain")

		return send_file_fn(
			io.BytesIO(encoded.tobytes()),
			mimetype="image/jpeg",
			as_attachment=False,
			download_name="filtered.jpg",
		)

	return app


def run_web_mode(host: str, port: int, max_side: int) -> int:
	app = _build_web_app(default_max_side=max_side)
	app.run(host=host, port=port, debug=False)
	return 0


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description=(
			"Apply a beauty filter in no-UI CLI mode, or launch a responsive web UI "
			"that supports mobile/desktop including iOS camera capture."
		)
	)
	parser.add_argument("input", type=Path, nargs="?", help="Input image path (no-UI mode)")
	parser.add_argument("output", type=Path, nargs="?", help="Output image path (no-UI mode)")
	parser.add_argument(
		"--foundation",
		type=float,
		default=55.0,
		help="Foundation strength slider in range 0-100 (default: 55)",
	)
	parser.add_argument(
		"--concealer",
		type=float,
		default=50.0,
		help="Concealer strength slider in range 0-100 (default: 50)",
	)
	parser.add_argument(
		"--max-side",
		type=int,
		default=1600,
		help=(
			"Resize the longest image side to this value for processing speed. "
			"Use 0 to keep original size (default: 1600)."
		),
	)
	parser.add_argument(
		"--web",
		action="store_true",
		help="Launch responsive web UI mode for mobile/desktop (includes iOS camera capture)",
	)
	parser.add_argument(
		"--host",
		type=str,
		default="127.0.0.1",
		help="Web mode host bind address (default: 127.0.0.1)",
	)
	parser.add_argument(
		"--port",
		type=int,
		default=8000,
		help="Web mode port (default: 8000)",
	)
	return parser


def main(argv: list[str] | None = None) -> int:
	parser = _build_parser()
	args = parser.parse_args(argv)

	if args.web:
		try:
			return run_web_mode(host=args.host, port=int(args.port), max_side=int(args.max_side))
		except Exception as exc:  # pragma: no cover
			print(f"Error: {exc}", file=sys.stderr)
			try:
				importlib.import_module("flask")
			except Exception:
				print("Hint: install web mode dependency with: pip install flask", file=sys.stderr)
			if Image is None:
				print(
					"Hint: install optional image compatibility support with: pip install pillow",
					file=sys.stderr,
				)
			return 1

	foundation = float(np.clip(args.foundation, 0.0, 100.0))
	concealer = float(np.clip(args.concealer, 0.0, 100.0))
	max_side = max(0, int(args.max_side))

	if args.input is None or args.output is None:
		parser.error("No-UI mode requires input and output paths, or use --web")

	if not args.input.exists():
		parser.error(f"Input file does not exist: {args.input}")

	try:
		process_image(
			input_path=args.input,
			output_path=args.output,
			foundation_slider=foundation,
			concealer_slider=concealer,
			max_side=max_side,
		)
	except Exception as exc:  # pragma: no cover
		print(f"Error: {exc}", file=sys.stderr)
		if mp is None:
			print(
				"Hint: install optional body segmentation support with: pip install mediapipe",
				file=sys.stderr,
			)
		return 1

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
