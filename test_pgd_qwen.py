"""Offline tests for mask-aware Qwen inpainting and convergence stopping."""

import json
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pgd_qwen import (bounded_edit, convergence_metrics, load_unknown_mask,
                      image_quality_metrics, iteration_temperature, ollama_corrector,
                      ollama_json_chat, main, run_deblurring, run_inpainting,
                      save_deblurring_comparison, validate_num_ctx,
                      validate_temperature_range)


def test_mask_loading_and_bounded_edits():
    with tempfile.TemporaryDirectory() as directory:
        mask_path = Path(directory) / "mask.png"
        from PIL import Image

        Image.fromarray(np.array([[0, 127, 128, 255]], dtype=np.uint8)).save(mask_path)
        unknown = load_unknown_mask(mask_path, (1, 4, 3))
    np.testing.assert_array_equal(unknown, [[False, False, True, True]])

    unknown = np.array([[False, True], [False, False]])
    reply = {"edits": [{"bbox_2d": [0, 0, 1000, 1000], "delta": [8, -8, 4]}]}
    delta, peak = bounded_edit(reply, (2, 2, 3), unknown, 2 / 255)
    np.testing.assert_array_equal(delta[~unknown], 0)
    assert np.max(np.abs(delta)) <= 2 / 255
    assert peak > 2 / 255


def test_bounded_edit_rejects_nonfinite_or_nonpositive_limits():
    reply = {"edits": []}
    unknown = np.ones((1, 1), dtype=bool)
    for max_delta in (float("nan"), float("inf"), 0, -1):
        try:
            bounded_edit(reply, (1, 1, 3), unknown, max_delta)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid correction limit was accepted: {max_delta}")


def test_context_size_requires_positive_integer():
    assert validate_num_ctx(4096) == 4096
    for num_ctx in (0, -1, 1.5, True):
        try:
            validate_num_ctx(num_ctx)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid context size was accepted: {num_ctx}")


def test_convergence_signals_are_conjunctive():
    mask = np.array([[True]])
    image = np.zeros((1, 1, 3), dtype=np.float32)
    zero = np.zeros_like(image)
    passing = convergence_metrics(1.0, 1.0, zero, image, image, mask, 1e-4, 1 / 255, 1 / 255)
    assert passing["all_converged"]
    assert passing["fidelity_converged"] and passing["correction_near_zero"] and passing["image_stable"]

    fidelity_fails = convergence_metrics(1.1, 1.0, zero, image, image, mask, 1e-4, 1 / 255, 1 / 255)
    correction_fails = convergence_metrics(1.0, 1.0, np.full_like(image, 0.02), image, image,
                                           mask, 1e-4, 1 / 255, 1 / 255)
    image_fails = convergence_metrics(1.0, 1.0, zero, image, image + 0.02, mask,
                                      1e-4, 1 / 255, 1 / 255)
    assert not fidelity_fails["all_converged"] and not fidelity_fails["fidelity_converged"]
    assert not correction_fails["all_converged"] and not correction_fails["correction_near_zero"]
    assert not image_fails["all_converged"] and not image_fails["image_stable"]


def test_dynamic_temperature_schedule_and_validation():
    temperatures = [
        iteration_temperature(iteration, 5, True, (0.9, 0.2))
        for iteration in range(1, 6)
    ]
    np.testing.assert_allclose(temperatures, [0.9, 0.725, 0.55, 0.375, 0.2])
    assert iteration_temperature(1, 5, False, (0.9, 0.2)) is None
    assert iteration_temperature(3, 5, False, (0.9, 0.2), 0.65) == 0.65
    assert iteration_temperature(1, 1, True, (1, 0)) == 1
    try:
        iteration_temperature(1, 5, True, (0.9, 0.2), 0.65)
    except ValueError:
        pass
    else:
        raise AssertionError("Static and dynamic temperature were both accepted.")
    for invalid in ((-0.1, 0.1), (0.8, 1.1), (0.2, 0.8), (float("nan"), 0.1)):
        try:
            validate_temperature_range(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid temperature range was accepted: {invalid}")


def test_run_preserves_known_pixels_and_waits_for_patience():
    observation = np.full((2, 2, 3), 0.5, dtype=np.float32)
    unknown = np.array([[True, False], [False, False]])
    calls = []

    def denoiser(image):
        return np.full_like(image, 0.6)

    def corrector(**kwargs):
        calls.append(kwargs.get("temperature"))
        return {"edits": [], "explanation": "No change needed."}

    with tempfile.TemporaryDirectory() as directory:
        result, run_dir = run_inpainting(
            observation, unknown, directory, denoiser, corrector,
            iterations=6, patience=2, dynamic_temperature=True,
            temperature_range=(0.9, 0.2), early_stop=True,
        )
        np.testing.assert_array_equal(result[~unknown], observation[~unknown])
        assert len(calls) == 3
        np.testing.assert_allclose(calls, [0.9, 0.9, 0.725])
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        assert [record["iteration"] for record in history] == [1, 2, 3]
        assert history[-1]["consecutive_converged_iterations"] == 2
        stop = json.loads((run_dir / "stop.json").read_text(encoding="utf-8"))
        assert stop["converged"]
        for iteration in range(1, 4):
            step = run_dir / f"iteration_{iteration:04d}"
            current = np.load(step / "current.npy", allow_pickle=False)
            saved_result = np.load(step / "result.npy", allow_pickle=False)
            np.testing.assert_array_equal(current[~unknown], observation[~unknown])
            np.testing.assert_array_equal(saved_result[~unknown], observation[~unknown])


def test_malformed_edit_is_rejected():
    try:
        bounded_edit({"edits": [{"bbox_2d": [0, 0], "delta": [1, 2, 3]}]},
                     (2, 2, 3), np.ones((2, 2), dtype=bool), 2 / 255)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed Qwen edit was accepted.")


def test_deblurring_loop_applies_bounded_qwen_edits():
    observation = np.full((2, 2, 3), 0.5, dtype=np.float32)
    calls = []

    def objective(image, observed):
        return float(np.square(image - observed).sum()), image - observed

    def corrector(**kwargs):
        calls.append(kwargs["current"].copy())
        return {
            "edits": [{"bbox_2d": [0, 0, 1000, 1000], "delta": [8, -8, 4]}],
            "explanation": "Offline test correction.",
        }

    with tempfile.TemporaryDirectory() as directory, \
            patch("pgd_qwen.save_deblurring_comparison",
                  wraps=save_deblurring_comparison) as comparison:
        result, run_dir = run_deblurring(
            observation, directory, objective, lambda image: image, corrector,
            iterations=2, alpha=0.5, max_delta=2 / 255, num_ctx=4096,
        )
        assert len(calls) == 2
        comparison.assert_called_once()
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        problem = json.loads((run_dir / "problem.json").read_text(encoding="utf-8"))
        assert [record["iteration"] for record in history] == [1, 2]
        assert all(record["applied_delta_linf"] <= 2 / 255 + 1e-6 for record in history)
        assert all(record["loss_after_qwen"] >= 0 for record in history)
        assert problem["num_ctx"] == 4096
        from PIL import Image

        with Image.open(run_dir / "comparison.png") as comparison:
            assert comparison.size == (4, 60)


def test_ollama_retries_then_returns_valid_correction():
    with tempfile.TemporaryDirectory() as directory:
        step_dir = Path(directory)
        image_path = step_dir / "input.png"
        from PIL import Image

        Image.new("RGB", (1, 1)).save(image_path)
        answer = json.dumps({"edits": [], "explanation": "No edit needed."})
        response = io.BytesIO(json.dumps({"message": {"content": answer}}).encode("utf-8"))
        with patch("pgd_qwen.urllib.request.urlopen", side_effect=[TimeoutError("busy"), response]) as urlopen, \
                patch("pgd_qwen.time.sleep") as sleep:
            reply = ollama_json_chat("prompt", [image_path], step_dir, retries=2, num_ctx=4096)
        assert reply["edits"] == []
        options = json.loads(urlopen.call_args.args[0].data)["options"]
        assert options["num_ctx"] == 4096
        assert "temperature" not in options
        sleep.assert_called_once()
        assert "Succeeded on attempt 2/2" in (step_dir / "qwen_retry.log").read_text(encoding="utf-8")


def test_inpainting_requires_a_nonempty_effective_correction():
    with tempfile.TemporaryDirectory() as directory:
        run_dir = Path(directory)
        step_dir = run_dir / "iteration_0001"
        step_dir.mkdir()
        from PIL import Image

        Image.new("RGB", (2, 2), color=(128, 128, 128)).save(run_dir / "observation.png")
        responses = []
        for edits in (
            [],
            [{"bbox_2d": [0, 0, 1000, 1000], "delta": [40, -20, 10]}],
        ):
            content = json.dumps({"edits": edits, "explanation": "Contextual fill."})
            responses.append(io.BytesIO(json.dumps({
                "message": {"content": content}
            }).encode("utf-8")))
        current = np.full((2, 2, 3), 0.5, dtype=np.float32)
        unknown = np.array([[True, False], [False, False]])
        with patch("pgd_qwen.urllib.request.urlopen", side_effect=responses) as urlopen:
            reply = ollama_corrector(
                np.full_like(current, 0.5), current, unknown, step_dir, [],
                timeout=1, retries=2,
            )
        assert len(urlopen.call_args_list) == 2
        assert reply["edits"]
        request = json.loads(urlopen.call_args.args[0].data)
        prompt = request["messages"][0]["content"].lower()
        assert "editable in every" in prompt
        assert "including pixels already colored or filled" in prompt
        assert "make a visible, meaningful" in prompt
        assert "empty edits list is invalid" in prompt
        np.testing.assert_array_equal(
            np.asarray(Image.open(step_dir / "unknown_mask.png").convert("L")) >= 128,
            unknown,
        )

        no_op_dir = run_dir / "iteration_0002"
        no_op_dir.mkdir()
        content = json.dumps({
            "edits": [{"bbox_2d": [500, 500, 1000, 1000], "delta": [40, -20, 10]}],
            "explanation": "Edit misses the masked pixel.",
        })
        response = io.BytesIO(json.dumps({
            "message": {"content": content}
        }).encode("utf-8"))
        with patch("pgd_qwen.urllib.request.urlopen", return_value=response):
            try:
                ollama_corrector(
                    np.full_like(current, 0.5), current, unknown, no_op_dir, [],
                    timeout=1, retries=1,
                )
            except ValueError as error:
                assert "do not change any masked pixels" in str(error)
            else:
                raise AssertionError("An edit that misses the mask was accepted.")


def test_ollama_receives_temperature_and_deblurring_schedule():
    observation = np.full((1, 1, 3), 0.5, dtype=np.float32)
    temperatures = []

    def corrector(**kwargs):
        temperatures.append(kwargs["temperature"])
        return {"edits": []}

    with tempfile.TemporaryDirectory() as directory:
        run_deblurring(
            observation, directory,
            lambda image, observed: (0.0, np.zeros_like(image)),
            lambda image: image, corrector, iterations=5,
            dynamic_temperature=True, temperature_range=(0.9, 0.2),
        )
    np.testing.assert_allclose(temperatures, [0.9, 0.725, 0.55, 0.375, 0.2])

    with tempfile.TemporaryDirectory() as directory:
        step_dir = Path(directory)
        image_path = step_dir / "input.png"
        from PIL import Image

        Image.new("RGB", (1, 1)).save(image_path)
        response = io.BytesIO(json.dumps({
            "message": {"content": json.dumps({"edits": []})}
        }).encode("utf-8"))
        with patch("pgd_qwen.urllib.request.urlopen", return_value=response) as urlopen:
            ollama_json_chat("prompt", [image_path], step_dir, temperature=0.65)
        request_body = json.loads(urlopen.call_args.args[0].data)
        assert request_body["options"]["temperature"] == 0.65


def test_ollama_reports_exhausted_retries():
    with tempfile.TemporaryDirectory() as directory:
        step_dir = Path(directory)
        image_path = step_dir / "input.png"
        from PIL import Image

        Image.new("RGB", (1, 1)).save(image_path)
        with patch("pgd_qwen.urllib.request.urlopen", side_effect=TimeoutError("Ollama busy")), \
                patch("pgd_qwen.time.sleep"):
            try:
                ollama_json_chat("prompt", [image_path], step_dir, retries=2)
            except RuntimeError as error:
                assert "failed after 2 attempts" in str(error)
            else:
                raise AssertionError("Exhausted retries did not fail.")
        log = (step_dir / "qwen_retry.log").read_text(encoding="utf-8")
        assert "Ollama busy" in log
        assert log.count("Attempt") == 2


def test_deblurring_does_not_claim_success_after_correction_failure():
    observation = np.full((2, 2, 3), 0.5, dtype=np.float32)
    calls = []

    def corrector(**kwargs):
        calls.append(kwargs["step_dir"])
        raise TimeoutError("Ollama timed out")

    with tempfile.TemporaryDirectory() as directory:
        try:
            run_deblurring(
                observation, directory, lambda image, observed: (0.0, np.zeros_like(image)),
                lambda image: image, corrector, iterations=3, run_name="sample_deblurring",
            )
        except TimeoutError:
            pass
        else:
            raise AssertionError("A failed correction was silently accepted.")
        assert len(calls) == 1


def test_patience_resets_and_iteration_cap_wins():
    observation = np.full((1, 1, 3), 0.5, dtype=np.float32)
    unknown = np.ones((1, 1), dtype=bool)
    call_count = 0

    def corrector(**kwargs):
        nonlocal call_count
        call_count += 1
        edits = [{"bbox_2d": [0, 0, 1000, 1000], "delta": [2, 0, 0]}] if call_count == 3 else []
        return {"edits": edits}

    with tempfile.TemporaryDirectory() as directory:
        _, run_dir = run_inpainting(
            observation, unknown, directory, lambda image: image,
            corrector, iterations=3, patience=2, max_delta=2 / 255,
            correction_tol=0.001, image_tol=0.001,
        )
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        assert [record["consecutive_converged_iterations"] for record in history] == [0, 1, 0]
        stop = json.loads((run_dir / "stop.json").read_text(encoding="utf-8"))
        assert not stop["converged"]
        assert stop["iterations_completed"] == 3
        assert stop["reason"] == "maximum iterations reached"


def test_inpainting_runs_requested_iterations_by_default():
    observation = np.full((1, 1, 3), 0.5, dtype=np.float32)
    unknown = np.ones((1, 1), dtype=bool)
    calls = []

    def corrector(**kwargs):
        calls.append(kwargs["step_dir"])
        return {"edits": [], "explanation": "No edit needed."}

    with tempfile.TemporaryDirectory() as directory:
        _, run_dir = run_inpainting(
            observation, unknown, directory, lambda image: image, corrector,
            iterations=3,
        )
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        stop = json.loads((run_dir / "stop.json").read_text(encoding="utf-8"))
        problem = json.loads((run_dir / "problem.json").read_text(encoding="utf-8"))
        assert len(calls) == 3
        assert len(history) == 3
        assert stop["iterations_completed"] == 3
        assert stop["reason"] == "maximum iterations reached"
        assert not problem["stop"]["early_stopping_enabled"]


def test_inpainting_stores_evaluation_metrics_and_configuration():
    observation = np.full((2, 2, 3), 0.5, dtype=np.float32)
    ground_truth = observation.copy()
    ground_truth[0, 0] = 0.75
    unknown = np.array([[True, False], [False, False]])
    temperatures = []
    model_histories = []

    def corrector(**kwargs):
        temperatures.append(kwargs["temperature"])
        model_histories.append(kwargs["history"])
        return {
            "edits": [{"bbox_2d": [0, 0, 0, 0], "delta": [32, 32, 32]}],
            "explanation": "Fill masked pixel.",
        }

    with tempfile.TemporaryDirectory() as directory:
        result, run_dir = run_inpainting(
            observation, unknown, directory, lambda image: image, corrector,
            iterations=2, ground_truth=ground_truth, dynamic_temperature=False,
            static_temperature=0.65, denoiser_name="none",
        )
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        problem = json.loads((run_dir / "problem.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    np.testing.assert_allclose(temperatures, [0.65, 0.65])
    assert len(history) == 2
    assert "psnr_unknown" in history[-1]
    assert "mae_unknown" in history[-1]
    assert "rmse_unknown" in history[-1]
    assert problem["temperature_mode"] == "static"
    assert problem["static_temperature"] == 0.65
    assert problem["denoiser"] == "none"
    assert metrics["ground_truth_used_for_evaluation_only"]
    assert metrics["final_result"]["unknown"]["psnr_db"] > metrics["baseline_observation"]["unknown"]["psnr_db"]
    assert metrics["improvement"]["mae_unknown"] > 0
    assert metrics["known_region_max_abs_error"] == 0
    assert model_histories[1]
    assert not any(
        key.startswith(("psnr_", "mae_", "rmse_"))
        for key in model_histories[1][-1]
    )
    assert image_quality_metrics(ground_truth, ground_truth, unknown)["psnr_db"] == float("inf")
    assert np.any(result[unknown] != observation[unknown])


def test_no_denoiser_cli_skips_checkpoint_loading():
    from PIL import Image

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        observation_path = root / "observation.png"
        mask_path = root / "mask.png"
        Image.new("RGB", (2, 2), color=(128, 128, 128)).save(observation_path)
        Image.new("L", (2, 2), color=255).save(mask_path)
        reply = {
            "edits": [{"bbox_2d": [0, 0, 1000, 1000], "delta": [8, 8, 8]}],
            "explanation": "Test fill.",
        }
        import builtins

        original_import = builtins.__import__

        def reject_torch(name, *args, **kwargs):
            if name == "torch":
                raise AssertionError("PyTorch should not be imported without the denoiser.")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_torch), \
                patch("pgd_qwen.build_denoiser", side_effect=AssertionError("DnCNN should be disabled")) as build, \
                patch("pgd_qwen.ollama_corrector", return_value=reply):
            main([
                str(observation_path), "--mask", str(mask_path), "--no-denoiser",
                "--temperature", "0.55", "--iterations", "1", "--output", str(root / "output"),
            ])
        build.assert_not_called()
        run_dir = next((root / "output" / "observation_inpainting").iterdir())
        problem = json.loads((run_dir / "problem.json").read_text(encoding="utf-8"))
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        assert problem["denoiser"] == "none"
        assert problem["weights_file"] is None
        assert history[0]["temperature"] == 0.55


if __name__ == "__main__":
    test_mask_loading_and_bounded_edits()
    test_bounded_edit_rejects_nonfinite_or_nonpositive_limits()
    test_context_size_requires_positive_integer()
    test_convergence_signals_are_conjunctive()
    test_run_preserves_known_pixels_and_waits_for_patience()
    test_malformed_edit_is_rejected()
    test_deblurring_loop_applies_bounded_qwen_edits()
    test_ollama_retries_then_returns_valid_correction()
    test_inpainting_requires_a_nonempty_effective_correction()
    test_ollama_reports_exhausted_retries()
    test_deblurring_does_not_claim_success_after_correction_failure()
    test_patience_resets_and_iteration_cap_wins()
    test_inpainting_runs_requested_iterations_by_default()
    test_inpainting_stores_evaluation_metrics_and_configuration()
    test_no_denoiser_cli_skips_checkpoint_loading()
    print("Offline Qwen inpainting checks passed.")