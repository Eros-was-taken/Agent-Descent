"""Masked inpainting with DnCNN and bounded Qwen3-VL corrections via Ollama."""

import argparse
import base64
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WEIGHTS = Path(__file__).parent / "dncnn_sigma2_lipschitz_color.pth"
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3-vl:8b"
NUM_CTX = 8192
TIMEOUT = 600
OLLAMA_RETRIES = 3
RETRY_DELAY_SECONDS = 1
FIDELITY_TOL = 1e-4
CORRECTION_TOL = 1 / 255
IMAGE_TOL = 1 / 255
PATIENCE = 2
TEMPERATURE_RANGE = (0.9, 0.2)
DEFAULT_MAX_DELTA = 2 / 255
DEFAULT_INPAINT_MAX_DELTA = 1.0


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_unknown_mask(path, image_shape):
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if mask.shape != image_shape[:2]:
        raise ValueError("Mask dimensions must match the observation.")
    return mask >= 128


def masked_fidelity(image, observation, known_mask):
    residual = (image - observation) * known_mask[..., None]
    return float(0.5 * np.square(residual.astype(np.float64)).sum())


def psnr(image, reference, region=None):
    difference = image.astype(np.float64) - reference.astype(np.float64)
    if region is not None:
        difference = difference[region]
    if difference.size == 0:
        return None
    mse = float(np.mean(np.square(difference)))
    return float("inf") if mse == 0 else -10 * np.log10(mse)


def image_quality_metrics(image, reference, region=None):
    difference = image.astype(np.float64) - reference.astype(np.float64)
    if region is not None:
        difference = difference[region]
    if difference.size == 0:
        return {"psnr_db": None, "mae": None, "rmse": None}
    absolute = np.abs(difference)
    mse = float(np.mean(np.square(difference)))
    return {
        "psnr_db": float("inf") if mse == 0 else -10 * np.log10(mse),
        "mae": float(np.mean(absolute)),
        "rmse": math.sqrt(mse),
    }


def metric_improvement(after, before):
    if after == before:
        return 0.0
    return after - before


def _checked_image(image, expected_shape, label):
    image = np.asarray(image, dtype=np.float32)
    if image.shape != expected_shape or not np.isfinite(image).all():
        raise ValueError(f"{label} must be a finite RGB image with shape {expected_shape}.")
    return np.clip(image, 0, 1)


def validate_temperature_range(temperature_range):
    try:
        high, low = temperature_range
    except (TypeError, ValueError) as error:
        raise ValueError("Temperature range must contain exactly two values: high and low.") from error
    values = (high, low)
    if (any(isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            for value in values)
            or not all(math.isfinite(float(value)) and 0 <= value <= 1 for value in values)
            or high < low):
        raise ValueError("Temperature range must satisfy 0 <= low <= high <= 1.")
    return float(high), float(low)


def validate_num_ctx(num_ctx):
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, (int, np.integer)) or num_ctx < 1:
        raise ValueError("Ollama context size must be a positive integer.")
    return int(num_ctx)


def iteration_temperature(iteration, iterations, dynamic_temperature, temperature_range,
                          static_temperature=None):
    high, low = validate_temperature_range(temperature_range)
    if not isinstance(dynamic_temperature, bool):
        raise ValueError("dynamic_temperature must be a boolean.")
    if static_temperature is not None and (
            isinstance(static_temperature, bool)
            or not isinstance(static_temperature, (int, float, np.integer, np.floating))
            or not math.isfinite(float(static_temperature))
            or not 0 <= static_temperature <= 1):
        raise ValueError("Static temperature must be a finite number in [0, 1].")
    if dynamic_temperature and static_temperature is not None:
        raise ValueError("Dynamic and static temperatures are mutually exclusive.")
    if static_temperature is not None:
        return float(static_temperature)
    if not dynamic_temperature:
        return None
    if (isinstance(iteration, bool) or not isinstance(iteration, int)
            or isinstance(iterations, bool) or not isinstance(iterations, int)
            or iterations < 1 or not 1 <= iteration <= iterations):
        raise ValueError("Iteration must be between 1 and the positive iteration count.")

    warmup_iterations = max(1, math.ceil(iterations * 0.2))
    if iteration <= warmup_iterations:
        return high
    progress = (iteration - warmup_iterations) / (iterations - warmup_iterations)
    return high + (low - high) * progress


def bounded_edit(reply, image_shape, unknown_mask, max_delta):
    if (isinstance(max_delta, bool)
            or not isinstance(max_delta, (int, float, np.integer, np.floating))
            or not math.isfinite(float(max_delta)) or max_delta <= 0):
        raise ValueError("max_delta must be a finite positive number.")
    if not isinstance(reply, dict) or not isinstance(reply.get("edits"), list):
        raise ValueError("Qwen response must contain an edits list.")
    height, width, channels = image_shape
    if channels != 3:
        raise ValueError("Images must have three RGB channels.")
    delta = np.zeros(image_shape, dtype=np.float32)
    for edit in reply["edits"]:
        try:
            left, top, right, bottom = (float(value) for value in edit["bbox_2d"])
            rgb = np.asarray(edit["delta"], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid Qwen edit: {edit}") from error
        values = np.array([left, top, right, bottom, *rgb.reshape(-1)], dtype=np.float64)
        if rgb.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid Qwen edit: {edit}")
        x1, x2 = sorted((left, right))
        y1, y2 = sorted((top, bottom))
        column1, column2 = (int(np.clip(round(value / 1000 * width), 0, width - 1)) for value in (x1, x2))
        row1, row2 = (int(np.clip(round(value / 1000 * height), 0, height - 1)) for value in (y1, y2))
        delta[row1:row2 + 1, column1:column2 + 1] += rgb / 255.0

    delta *= unknown_mask[..., None]
    peak = float(np.abs(delta).max())
    if peak > max_delta:
        delta *= max_delta / peak
    return delta, peak


def ollama_json_chat(prompt, image_paths, step_dir, *, model=MODEL, num_ctx=NUM_CTX,
                     timeout=TIMEOUT, retries=OLLAMA_RETRIES, temperature=None,
                     require_edits=False):
    if timeout <= 0 or retries < 1:
        raise ValueError("Ollama timeout and retry count must be positive.")
    num_ctx = validate_num_ctx(num_ctx)
    if temperature is not None and (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float, np.integer, np.floating))
            or not math.isfinite(float(temperature))
            or not 0 <= temperature <= 1):
        raise ValueError("Temperature must be a finite number in [0, 1].")
    if temperature is not None:
        temperature = float(temperature)
    encoded = [base64.b64encode(path.read_bytes()).decode("ascii") for path in image_paths]
    options = {"num_ctx": num_ctx}
    if temperature is not None:
        options["temperature"] = temperature
    body = json.dumps({
        "model": model,
        "stream": False,
        "format": "json",
        "options": options,
        "messages": [{"role": "user", "content": prompt, "images": encoded}],
    }).encode("utf-8")
    request = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    errors = []
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read())
            answer = payload["message"]["content"]
            reply = json.loads(answer)
            if not isinstance(reply, dict) or not isinstance(reply.get("edits"), list):
                raise ValueError("Qwen response must contain an edits list.")
            if require_edits and not reply["edits"]:
                raise ValueError("Qwen returned no inpainting edits.")
            (step_dir / "qwen.txt").write_text(answer, encoding="utf-8")
            (step_dir / "qwen_retry.log").write_text(
                "\n".join(errors + [f"Succeeded on attempt {attempt}/{retries}."]), encoding="utf-8"
            )
            return reply
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError,
                KeyError, TypeError, ValueError) as error:
            last_error = error
            errors.append(f"Attempt {attempt}/{retries}: {type(error).__name__}: {error}")
            (step_dir / "qwen_retry.log").write_text("\n".join(errors), encoding="utf-8")
            if attempt < retries:
                time.sleep(RETRY_DELAY_SECONDS * attempt)
    raise RuntimeError(f"Qwen correction failed after {retries} attempts. See qwen_retry.log.") from last_error


def save_deblurring_comparison(run_dir, observation, iterations):
    panels = [("Blurred input", run_dir / "observation.png")]
    panels.extend((f"Iteration {number}", run_dir / f"iteration_{number:04d}" / "result.png")
                  for number in range(1, iterations + 1))
    width, height = observation.shape[1], observation.shape[0]
    label_height = 28
    rows = (len(panels) + 1) // 2
    comparison = Image.new("RGB", (2 * width, rows * (height + label_height)), "white")
    draw = ImageDraw.Draw(comparison)
    for index, (label, path) in enumerate(panels):
        column, row = index % 2, index // 2
        left, top = column * width, row * (height + label_height)
        draw.text((left + 8, top + 6), label, fill="black")
        with Image.open(path) as image:
            comparison.paste(image.convert("RGB"), (left, top + label_height))
    comparison.save(run_dir / "comparison.png")


def convergence_metrics(fidelity, previous_fidelity, applied_delta, image, previous_image,
                        unknown_mask, fidelity_tol, correction_tol, image_tol):
    correction_linf = float(np.abs(applied_delta).max())
    if previous_fidelity is None or previous_image is None:
        fidelity_change = None
        image_change = None
    else:
        fidelity_change = abs(fidelity - previous_fidelity) / max(abs(previous_fidelity), 1e-12)
        image_difference = (image - previous_image)[unknown_mask]
        image_change = float(np.sqrt(np.mean(np.square(image_difference.astype(np.float64)))))
    fidelity_ok = fidelity_change is not None and fidelity_change <= fidelity_tol
    correction_ok = correction_linf <= correction_tol
    image_ok = image_change is not None and image_change <= image_tol
    return {
        "relative_fidelity_change": fidelity_change,
        "applied_correction_linf": correction_linf,
        "unknown_image_change_rms": image_change,
        "fidelity_converged": fidelity_ok,
        "correction_near_zero": correction_ok,
        "image_stable": image_ok,
        "all_converged": fidelity_ok and correction_ok and image_ok,
    }


def ollama_corrector(observation, current, unknown_mask, step_dir, history,
                     model=MODEL, num_ctx=NUM_CTX, max_delta=DEFAULT_INPAINT_MAX_DELTA,
                     timeout=TIMEOUT, retries=OLLAMA_RETRIES, temperature=None):
    height, width, _ = current.shape
    current_path = step_dir / "current.png"
    mask_path = step_dir / "unknown_mask.png"
    Image.fromarray(np.rint(current * 255).astype(np.uint8)).save(current_path)
    Image.fromarray((unknown_mask.astype(np.uint8) * 255)).save(mask_path)
    levels = max(1, round(max_delta * 255))
    prompt = f"""You are the correction step of an iterative image-inpainting problem.
Image 1 is the RGB observation. Image 2 is the CURRENT draft after a masked data-fidelity
step and the configured denoising step (if enabled). Image 3 is the edit mask: WHITE pixels
are editable in every iteration; BLACK pixels are observed and must remain unchanged.
All images are {width}x{height}
pixels. The white area is an editable canvas, not a list of pixels that may only be changed
while blank. You may adjust any white pixel, including pixels already colored or filled by
earlier iterations. Treat Image 2 as a draft to improve, not a finished result.
Use borders and the rest of the image to refine shapes, edges, colors, gradients, texture,
repeated patterns, lighting, and composition within the white region. Preserve plausible
content from earlier iterations while correcting inconsistencies and adding coherent detail.
Use the recent history to make a complementary refinement rather than blindly repeating a
previous edit. Return one or more localized rectangular edits that make a visible, meaningful
improvement somewhere in the white region on this iteration. Use varied edits where needed
for texture and detail; do not flatten the region unless context clearly calls for it. Every
edit must overlap white mask pixels. For each edit return:
- "bbox_2d": [x1, y1, x2, y2] in relative coordinates 0-1000
- "delta": [R, G, B] signed increments in 8-bit levels, each between -{levels} and {levels}
Do not edit black/observed pixels. An empty edits list is invalid: make your best contextual
refinement inside the white mask; do not stop refining just because pixels are no longer blank.
Recent iteration history, oldest first: {json.dumps(history)}
Answer only as JSON with keys "edits" and "explanation".
"""
    (step_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    observation_path = step_dir.parent / "observation.png"
    images = [observation_path, current_path, mask_path]
    reply = ollama_json_chat(
        prompt, images, step_dir, model=model, num_ctx=num_ctx, timeout=timeout,
        retries=retries, temperature=temperature, require_edits=True,
    )
    delta, _ = bounded_edit(reply, current.shape, unknown_mask, max_delta)
    corrected = np.clip(current + delta, 0, 1)
    if not np.any(corrected[unknown_mask] != current[unknown_mask]):
        raise ValueError("Qwen inpainting edits do not change any masked pixels.")
    return reply


def ollama_deblur_corrector(observation, current, step_dir, history,
                            model=MODEL, num_ctx=NUM_CTX, max_delta=DEFAULT_MAX_DELTA,
                            timeout=TIMEOUT, retries=OLLAMA_RETRIES, temperature=None):
    height, width, _ = current.shape
    current_path = step_dir / "current.png"
    Image.fromarray(np.rint(current * 255).astype(np.uint8)).save(current_path)
    levels = max(1, round(max_delta * 255))
    prompt = f"""You are the visual correction step of an image-deblurring problem.
Image 1 is the blurred observation. Image 2 is the CURRENT iterate after a
known-blur data-fidelity gradient step and DnCNN denoising. Both are
{width}x{height} RGB pixels. Suggest only a few localized rectangular edits
where the current image visibly needs correction. For each edit return:
- "bbox_2d": [x1, y1, x2, y2] in relative coordinates 0-1000
- "delta": [R, G, B] signed increments in 8-bit levels, each between
  -{levels} and {levels}
The host applies the edits and enforces the total per-channel bound of
{max_delta}. Do not invent image details or use external tools. If no edit is
justified, return an empty edits list. Recent iteration history, oldest first:
{json.dumps(history)}
Answer only as JSON with keys "edits" and "explanation".
"""
    (step_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    observation_path = step_dir.parent / "observation.png"
    return ollama_json_chat(prompt, (observation_path, current_path), step_dir,
                            model=model, num_ctx=num_ctx, timeout=timeout, retries=retries,
                            temperature=temperature)


def run_deblurring(observation, output, objective, denoiser, corrector, *,
                   iterations=5, alpha=1.0, max_delta=DEFAULT_MAX_DELTA, ground_truth=None,
                   weights_path=None, corrector_name=MODEL, problem=None, run_name=None,
                   dynamic_temperature=False, temperature_range=TEMPERATURE_RANGE,
                   static_temperature=None, num_ctx=NUM_CTX):
    num_ctx = validate_num_ctx(num_ctx)
    observation = np.asarray(observation, dtype=np.float32)
    if observation.ndim != 3 or observation.shape[2] != 3 or not np.isfinite(observation).all():
        raise ValueError("Observation must be a finite RGB image.")
    if np.any((observation < 0) | (observation > 1)):
        raise ValueError("Observation must be normalized to [0, 1].")
    if iterations < 1 or alpha <= 0 or not 0 < max_delta <= 1:
        raise ValueError("Iterations and alpha must be positive; max_delta must be in (0, 1].")
    temperature_range = validate_temperature_range(temperature_range)
    if not isinstance(dynamic_temperature, bool):
        raise ValueError("dynamic_temperature must be a boolean.")
    iteration_temperature(1, max(iterations, 1), dynamic_temperature, temperature_range, static_temperature)
    if ground_truth is not None:
        ground_truth = _checked_image(ground_truth, observation.shape, "Ground truth")

    output_dir = Path(output).resolve()
    if run_name:
        output_dir /= run_name
    run_dir = output_dir / datetime.now().strftime("run_%Y_%m_%d_%H_%M_%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run_dir}", flush=True)
    Image.fromarray(np.rint(observation * 255).astype(np.uint8)).save(run_dir / "observation.png")
    np.save(run_dir / "observation.npy", observation, allow_pickle=False)
    weights_path = Path(weights_path) if weights_path is not None else None
    run_problem = {
        "task": "known-kernel image deblurring",
        "fidelity": "0.5 * ||A(x) - observation||_2^2",
        "corrector": corrector_name,
        "num_ctx": num_ctx,
        "dynamic_temperature": dynamic_temperature,
        "static_temperature": static_temperature,
        "temperature_range": list(temperature_range),
        "weights_file": weights_path.name if weights_path else None,
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest() if weights_path else None,
    }
    if problem:
        run_problem.update(problem)
    (run_dir / "problem.json").write_text(json.dumps(run_problem, indent=2), encoding="utf-8")

    current = observation.copy()
    history = []
    result = current
    for iteration in range(1, iterations + 1):
        step_dir = run_dir / f"iteration_{iteration:04d}"
        step_dir.mkdir()
        loss_before, gradient = objective(current.copy(), observation.copy())
        gradient_image = _checked_image(current - alpha * gradient, observation.shape, "Gradient step")
        candidate = _checked_image(denoiser(gradient_image), observation.shape, "Denoiser output")
        loss_candidate, _ = objective(candidate.copy(), observation.copy())
        temperature = iteration_temperature(
            iteration, iterations, dynamic_temperature, temperature_range, static_temperature
        )
        corrector_kwargs = {
            "observation": observation, "current": candidate,
            "step_dir": step_dir, "history": history,
        }
        if temperature is not None:
            corrector_kwargs["temperature"] = temperature
        reply = corrector(**corrector_kwargs)
        if not isinstance(reply, dict) or not isinstance(reply.get("edits"), list):
            raise ValueError("Qwen response must contain an edits list.")
        delta, proposed_peak = bounded_edit(
            reply, observation.shape, np.ones(observation.shape[:2], dtype=bool), max_delta
        )
        result = np.clip(candidate + delta, 0, 1).astype(np.float32)
        loss_result, _ = objective(result.copy(), observation.copy())
        for name, value in {
            "gradient": gradient_image, "current": candidate,
            "bounded_delta": delta, "applied_delta": result - candidate, "result": result,
        }.items():
            np.save(step_dir / f"{name}.npy", value, allow_pickle=False)
            preview = value if name in ("gradient", "current", "result") else 0.5 + 0.5 * value / max_delta
            Image.fromarray(np.rint(np.clip(preview, 0, 1) * 255).astype(np.uint8)).save(step_dir / f"{name}.png")
        record = {
            "iteration": iteration,
            "temperature": temperature,
            "loss_before_gradient": float(loss_before),
            "loss_after_denoiser": float(loss_candidate),
            "loss_after_qwen": float(loss_result),
            "proposed_delta_linf": proposed_peak,
            "applied_delta_linf": float(np.abs(result - candidate).max()),
            "edits": reply["edits"],
            "reason": reply.get("explanation", ""),
            "current": f"{step_dir.name}/current.npy",
            "result": f"{step_dir.name}/result.npy",
        }
        if ground_truth is not None:
            record["psnr_current"] = psnr(candidate, ground_truth)
            record["psnr_after_qwen"] = psnr(result, ground_truth)
        (step_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        history = (history + [record])[-10:]
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Iteration {iteration}/{iterations}: f={loss_result:.6g}", flush=True)
        current = result

    np.save(run_dir / "result.npy", result, allow_pickle=False)
    Image.fromarray(np.rint(result * 255).astype(np.uint8)).save(run_dir / "result.png")
    save_deblurring_comparison(run_dir, observation, iterations)
    return result, run_dir


def run_inpainting(observation, unknown_mask, output, denoiser, corrector, *,
                   iterations=5, alpha=1.0, max_delta=DEFAULT_INPAINT_MAX_DELTA,
                   fidelity_tol=FIDELITY_TOL, correction_tol=CORRECTION_TOL,
                   image_tol=IMAGE_TOL, patience=PATIENCE, early_stop=False, ground_truth=None,
                   weights_path=None, corrector_name=MODEL, run_name=None,
                   dynamic_temperature=False, temperature_range=TEMPERATURE_RANGE,
                   static_temperature=None, denoiser_name="custom", num_ctx=NUM_CTX):
    num_ctx = validate_num_ctx(num_ctx)
    observation = np.asarray(observation, dtype=np.float32)
    if observation.ndim != 3 or observation.shape[2] != 3 or not np.isfinite(observation).all():
        raise ValueError("Observation must be a finite RGB image.")
    observation = np.clip(observation, 0, 1)
    unknown_mask = np.asarray(unknown_mask, dtype=bool)
    if unknown_mask.shape != observation.shape[:2] or not unknown_mask.any():
        raise ValueError("Unknown mask must match the image and contain at least one unknown pixel.")
    if (iterations < 1 or patience < 1 or alpha < 0
            or not np.isfinite([alpha, max_delta]).all() or max_delta <= 0):
        raise ValueError("Iterations, patience, and max_delta must be positive; alpha cannot be negative.")
    if min(fidelity_tol, correction_tol, image_tol) < 0:
        raise ValueError("Convergence tolerances cannot be negative.")
    if not isinstance(early_stop, bool):
        raise ValueError("early_stop must be a boolean.")
    temperature_range = validate_temperature_range(temperature_range)
    if not isinstance(dynamic_temperature, bool):
        raise ValueError("dynamic_temperature must be a boolean.")
    iteration_temperature(1, max(iterations, 1), dynamic_temperature, temperature_range, static_temperature)
    if not isinstance(denoiser_name, str) or not denoiser_name:
        raise ValueError("denoiser_name must be a non-empty string.")
    if ground_truth is not None:
        ground_truth = _checked_image(ground_truth, observation.shape, "Ground truth")

    known_mask = ~unknown_mask
    output_dir = Path(output).resolve()
    if run_name:
        output_dir /= run_name
    run_dir = output_dir / datetime.now().strftime("run_%Y_%m_%d_%H_%M_%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run_dir}", flush=True)
    Image.fromarray(np.rint(observation * 255).astype(np.uint8)).save(run_dir / "observation.png")
    Image.fromarray(unknown_mask.astype(np.uint8) * 255).save(run_dir / "unknown_mask.png")
    np.save(run_dir / "observation.npy", observation, allow_pickle=False)
    if weights_path is not None:
        weights_path = Path(weights_path)
        weights_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        weights_name = weights_path.name
    else:
        weights_hash = None
        weights_name = None
    problem = {
        "task": "masked inpainting",
        "iterations_requested": iterations,
        "alpha": alpha,
        "max_delta": max_delta,
        "mask": "white/1 = unknown; black/0 = observed; grayscale threshold = 128",
        "fidelity": "0.5 * sum((known_mask * (x - observation))**2)",
        "fidelity_for_stopping": "denoiser candidate before exact known-pixel projection",
        "corrector": corrector_name,
        "num_ctx": num_ctx,
        "denoiser": denoiser_name,
        "dynamic_temperature": dynamic_temperature,
        "static_temperature": static_temperature,
        "temperature_mode": (
            "dynamic" if dynamic_temperature else
            "static" if static_temperature is not None else "model_default"
        ),
        "temperature_range": list(temperature_range),
        "weights_file": weights_name,
        "weights_sha256": weights_hash,
        "stop": {
            "fidelity_relative_tolerance": fidelity_tol,
            "applied_correction_tolerance": correction_tol,
            "unknown_image_rms_tolerance": image_tol,
            "patience": patience,
            "early_stopping_enabled": early_stop,
        },
    }
    (run_dir / "problem.json").write_text(json.dumps(problem, indent=2), encoding="utf-8")

    current = observation.copy()
    history = []
    previous_fidelity = None
    previous_result = None
    consecutive = 0
    result = current
    stop_reason = "maximum iterations reached"
    records = []
    run_started = time.perf_counter()

    for iteration in range(1, iterations + 1):
        iteration_started = time.perf_counter()
        step_dir = run_dir / f"iteration_{iteration:04d}"
        step_dir.mkdir()
        gradient = current - alpha * ((current - observation) * known_mask[..., None])
        candidate = _checked_image(denoiser(gradient), observation.shape, "Denoiser output")
        candidate_fidelity = masked_fidelity(candidate, observation, known_mask)
        denoised = np.where(known_mask[..., None], observation, candidate)
        temperature = iteration_temperature(
            iteration, iterations, dynamic_temperature, temperature_range, static_temperature
        )
        corrector_kwargs = {
            "observation": observation, "current": denoised,
            "unknown_mask": unknown_mask, "step_dir": step_dir, "history": history,
        }
        if temperature is not None:
            corrector_kwargs["temperature"] = temperature
        corrector_started = time.perf_counter()
        reply = corrector(**corrector_kwargs)
        corrector_seconds = time.perf_counter() - corrector_started
        delta, proposed_peak = bounded_edit(reply, observation.shape, unknown_mask, max_delta)
        result = np.clip(denoised + delta, 0, 1)
        result = np.where(known_mask[..., None], observation, result).astype(np.float32)
        applied = result - denoised
        result_fidelity = masked_fidelity(result, observation, known_mask)
        metrics = convergence_metrics(
            candidate_fidelity, previous_fidelity, applied, result, previous_result,
            unknown_mask, fidelity_tol, correction_tol, image_tol,
        )
        consecutive = consecutive + 1 if metrics["all_converged"] else 0
        should_stop = early_stop and consecutive >= patience
        if should_stop:
            stop_reason = f"all convergence criteria met for {patience} consecutive iterations"

        for name, value in {
            "gradient": gradient,
            "denoiser_candidate": candidate,
            "current": denoised,
            "bounded_delta": delta,
            "applied_delta": applied,
            "result": result,
        }.items():
            np.save(step_dir / f"{name}.npy", value, allow_pickle=False)
            preview = value if name in ("current", "denoiser_candidate", "result", "gradient") else 0.5 + 0.5 * value / max_delta
            Image.fromarray(np.rint(np.clip(preview, 0, 1) * 255).astype(np.uint8)).save(step_dir / f"{name}.png")

        record = {
            "iteration": iteration,
            "temperature": temperature,
            "fidelity_before_projection": candidate_fidelity,
            "fidelity_after_projection": result_fidelity,
            "edits": reply["edits"],
            "reason": reply.get("explanation", ""),
            "proposed_delta_linf": proposed_peak,
            "applied_delta_linf": metrics["applied_correction_linf"],
            **metrics,
            "consecutive_converged_iterations": consecutive,
            "stop": should_stop,
            "corrector_seconds": corrector_seconds,
            "iteration_seconds": time.perf_counter() - iteration_started,
            "edit_count": len(reply["edits"]),
            "changed_unknown_pixel_fraction": float(
                np.any(applied[unknown_mask] != 0, axis=-1).mean()
            ),
        }
        (step_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        if ground_truth is not None:
            full_quality = image_quality_metrics(result, ground_truth)
            unknown_quality = image_quality_metrics(result, ground_truth, unknown_mask)
            record.update({
                "psnr_full": full_quality["psnr_db"],
                "psnr_unknown": unknown_quality["psnr_db"],
                "mae_full": full_quality["mae"],
                "mae_unknown": unknown_quality["mae"],
                "rmse_full": full_quality["rmse"],
                "rmse_unknown": unknown_quality["rmse"],
            })
            (step_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        model_record = {
            key: value for key, value in record.items()
            if not key.startswith(("psnr_", "mae_", "rmse_"))
        }
        history = (history + [model_record])[-10:]
        (run_dir / "history.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        fidelity_text = "n/a" if metrics["relative_fidelity_change"] is None else f"{metrics['relative_fidelity_change']:.3g}"
        image_text = "n/a" if metrics["unknown_image_change_rms"] is None else f"{metrics['unknown_image_change_rms']:.3g}"
        print(f"Iteration {iteration}/{iterations}: f={candidate_fidelity:.6g}, "
              f"relative_df={fidelity_text}, correction={metrics['applied_correction_linf']:.3g}, "
              f"image_rms={image_text}, stable_count={consecutive}", flush=True)

        current = result
        previous_fidelity = candidate_fidelity
        previous_result = result.copy()
        if should_stop:
            break

    np.save(run_dir / "result.npy", result, allow_pickle=False)
    Image.fromarray(np.rint(result * 255).astype(np.uint8)).save(run_dir / "result.png")
    (run_dir / "stop.json").write_text(json.dumps({
        "iterations_completed": len(records), "reason": stop_reason,
        "converged": stop_reason != "maximum iterations reached",
    }, indent=2), encoding="utf-8")
    final_metrics = {
        "iterations_completed": len(records),
        "runtime_seconds": time.perf_counter() - run_started,
        "corrector_runtime_seconds": float(sum(record["corrector_seconds"] for record in records)),
        "edit_count": int(sum(record["edit_count"] for record in records)),
        "unknown_pixel_count": int(unknown_mask.sum()),
        "unknown_pixel_fraction": float(unknown_mask.mean()),
        "known_region_max_abs_error": (
            float(np.abs(result[known_mask] - observation[known_mask]).max())
            if known_mask.any() else 0.0
        ),
        "changed_unknown_pixel_fraction": float(
            np.any((result - observation)[unknown_mask] != 0, axis=-1).mean()
        ),
        "ground_truth_used_for_evaluation_only": ground_truth is not None,
        "stop_reason": stop_reason,
    }
    if ground_truth is not None:
        baseline_full = image_quality_metrics(observation, ground_truth)
        baseline_unknown = image_quality_metrics(observation, ground_truth, unknown_mask)
        result_full = image_quality_metrics(result, ground_truth)
        result_unknown = image_quality_metrics(result, ground_truth, unknown_mask)
        final_metrics.update({
            "baseline_observation": {
                "full": baseline_full,
                "unknown": baseline_unknown,
            },
            "final_result": {
                "full": result_full,
                "unknown": result_unknown,
            },
            "improvement": {
                "psnr_full_db": metric_improvement(result_full["psnr_db"], baseline_full["psnr_db"]),
                "psnr_unknown_db": metric_improvement(
                    result_unknown["psnr_db"], baseline_unknown["psnr_db"]
                ),
                "mae_full": baseline_full["mae"] - result_full["mae"],
                "mae_unknown": baseline_unknown["mae"] - result_unknown["mae"],
                "rmse_full": baseline_full["rmse"] - result_full["rmse"],
                "rmse_unknown": baseline_unknown["rmse"] - result_unknown["rmse"],
            },
        })
    (run_dir / "metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    return result, run_dir


def build_denoiser(weights_path, device):
    import deepinv as dinv
    import torch

    network = dinv.models.DnCNN(in_channels=3, out_channels=3, pretrained=None)
    network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    network = network.to(device).eval()

    def denoise(image):
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            output = network(tensor).clamp(0, 1)
        return output[0].permute(1, 2, 0).cpu().numpy()

    return denoise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen-assisted deblurring or masked inpainting via Ollama.")
    parser.add_argument("image", help="RGB observation image")
    parser.add_argument("--task", choices=("inpainting", "deblurring"), default="inpainting")
    parser.add_argument("--mask", help="grayscale inpainting mask: white=unknown, black=observed")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--gt", type=Path, help="optional evaluation-only ground truth")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="Seconds allowed per Ollama correction attempt.")
    parser.add_argument("--retries", type=int, default=OLLAMA_RETRIES, help="Attempts per Qwen correction before stopping.")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--max-delta", type=float,
        help="Maximum per-channel correction (default: 2/255 for deblurring, 1.0 for inpainting).",
    )
    parser.add_argument("--fidelity-tol", type=float, default=FIDELITY_TOL)
    parser.add_argument("--correction-tol", type=float, default=CORRECTION_TOL)
    parser.add_argument("--image-tol", type=float, default=IMAGE_TOL)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--early-stop", action="store_true",
                        help="Stop inpainting early after convergence (default: run all --iterations).")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--num-ctx", type=int, default=NUM_CTX,
                        help=f"Ollama context window size in tokens (default: {NUM_CTX}).")
    temperature_group = parser.add_mutually_exclusive_group()
    temperature_group.add_argument("--dynamic-temperature", action="store_true",
                                   help="Use a high-to-low temperature schedule for Qwen corrections.")
    temperature_group.add_argument("--temperature", type=float,
                                   help="Fixed Qwen temperature in [0, 1] for every iteration.")
    parser.add_argument("--temperature-range", type=float, nargs=2, metavar=("HIGH", "LOW"),
                        default=TEMPERATURE_RANGE,
                        help="Dynamic temperature high and low values in [0, 1] (default: 0.9 0.2).")
    parser.add_argument("--no-denoiser", action="store_true",
                        help="Disable DnCNN for inpainting; deblurring always uses its configured denoiser.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--kernel", type=Path, help="known 2D blur PSF in .npy format for deblurring")
    parser.add_argument("--kernel-size", type=int, default=17)
    parser.add_argument("--blur-sigma", type=float, default=2.5)
    parser.add_argument("--padding", choices=("circular", "reflect", "replicate"), default="circular")
    args = parser.parse_args(argv)
    try:
        args.num_ctx = validate_num_ctx(args.num_ctx)
        args.temperature_range = validate_temperature_range(args.temperature_range)
        iteration_temperature(
            1, max(args.iterations, 1), args.dynamic_temperature,
            args.temperature_range, args.temperature,
        )
    except ValueError as error:
        parser.error(str(error))

    if args.device is not None:
        device = args.device
    elif args.no_denoiser and args.task == "inpainting":
        device = "cpu"
    else:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    observation = load_rgb(args.image)
    ground_truth = load_rgb(args.gt) if args.gt else None
    if ground_truth is not None and ground_truth.shape != observation.shape:
        parser.error("Ground truth dimensions must match the observation.")
    if args.task == "deblurring":
        if args.no_denoiser:
            parser.error("--no-denoiser is supported only with --task inpainting.")
        max_delta = DEFAULT_MAX_DELTA if args.max_delta is None else args.max_delta
        from pgd_codex import deblurring_operators

        kernel = np.load(args.kernel, allow_pickle=False) if args.kernel else None
        objective, denoiser, problem = deblurring_operators(
            kernel=kernel, kernel_size=args.kernel_size, blur_sigma=args.blur_sigma,
            padding=args.padding, weights=args.weights, device=device,
        )
        corrector = lambda **kwargs: ollama_deblur_corrector(
            **kwargs, model=args.model, num_ctx=args.num_ctx, max_delta=max_delta,
            timeout=args.timeout, retries=args.retries,
        )
        _, run_dir = run_deblurring(
            observation, args.output, objective, denoiser, corrector,
            iterations=args.iterations, alpha=args.alpha, max_delta=max_delta,
            ground_truth=ground_truth, weights_path=args.weights, corrector_name=args.model,
            problem=problem, run_name=f"{Path(args.image).stem}_deblurring",
            dynamic_temperature=args.dynamic_temperature,
            temperature_range=args.temperature_range,
            static_temperature=args.temperature, num_ctx=args.num_ctx,
        )
    else:
        max_delta = DEFAULT_INPAINT_MAX_DELTA if args.max_delta is None else args.max_delta
        if not args.mask:
            parser.error("--mask is required for inpainting.")
        unknown_mask = load_unknown_mask(args.mask, observation.shape)
        if args.no_denoiser:
            denoiser = lambda image: image
            weights_path = None
            denoiser_name = "none"
        else:
            denoiser = build_denoiser(args.weights, device)
            weights_path = args.weights
            denoiser_name = "DnCNN"
        corrector = lambda **kwargs: ollama_corrector(
            **kwargs, model=args.model, num_ctx=args.num_ctx, max_delta=max_delta,
            timeout=args.timeout, retries=args.retries,
        )
        _, run_dir = run_inpainting(
            observation, unknown_mask, args.output, denoiser, corrector,
            iterations=args.iterations, alpha=args.alpha, max_delta=max_delta,
            fidelity_tol=args.fidelity_tol, correction_tol=args.correction_tol,
            image_tol=args.image_tol, patience=args.patience, early_stop=args.early_stop,
            ground_truth=ground_truth, weights_path=weights_path, corrector_name=args.model,
            run_name=f"{Path(args.image).stem}_inpainting",
            dynamic_temperature=args.dynamic_temperature,
            temperature_range=args.temperature_range,
            static_temperature=args.temperature, denoiser_name=denoiser_name,
            num_ctx=args.num_ctx,
        )
    print(f"Run directory: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
