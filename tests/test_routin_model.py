import base64
from pathlib import Path
from types import SimpleNamespace

from src.apps.comic_gen.assets import AssetGenerator
from src.apps.comic_gen.models import VideoTask
from src.apps.comic_gen.pipeline import ComicGenPipeline
from src.models.routin import (
    DEFAULT_ROUTIN_VIDEO_MODEL,
    RoutinImageModel,
    RoutinVideoModel,
    should_use_routin_image_backend,
    should_use_routin_video_backend,
)


PNG_1X1_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4//8/AwAI/AL+"
    "X2VINQAAAABJRU5ErkJggg=="
)


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload or {}
        self._content = content
        self.text = str(self._payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=65536):
        yield self._content


def _write_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(PNG_1X1_BASE64))
    return str(path)


def _build_pipeline(task: VideoTask, wanx_model) -> ComicGenPipeline:
    pipeline = ComicGenPipeline.__new__(ComicGenPipeline)
    script = SimpleNamespace(
        id=task.project_id,
        video_tasks=[task],
        characters=[],
        scenes=[],
        props=[],
        updated_at=0,
    )
    pipeline.scripts = {task.project_id: script}
    pipeline._save_data = lambda: None
    pipeline._download_temp_image = lambda _: "/tmp/downloaded-routin.png"
    pipeline._kling_model = None
    pipeline._vidu_model = None
    pipeline._mulerouter_video_model = None
    pipeline._routin_video_model = None
    pipeline.video_generator = SimpleNamespace(model=wanx_model)
    pipeline.get_script = lambda script_id: pipeline.scripts.get(script_id)
    return pipeline


class TestRoutinImageModel:
    """Covers the Routin image adapter without importing the OpenAI SDK."""

    def test_routin_image_backend_selection_and_config(self, monkeypatch):
        monkeypatch.setenv("GPT_IMAGE_PROVIDER_MODE", "routin")
        monkeypatch.setenv("ROUTIN_API_KEY", "ak-test")
        monkeypatch.delenv("MULEROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        assert should_use_routin_image_backend()
        assert isinstance(AssetGenerator({})._get_model_for("gpt-image-2"), RoutinImageModel)

        model = RoutinImageModel({})
        assert model.api_key == "ak-test"
        assert model.base_url == "https://api.routin.ai/v1"

    def test_image_provider_mode_takes_precedence_over_legacy_provider(self):
        env = {
            "GPT_IMAGE_PROVIDER_MODE": "mulerouter",
            "GPT_IMAGE_PROVIDER": "routin",
            "ROUTIN_API_KEY": "ak-test",
        }

        assert should_use_routin_image_backend(env) is False

    def test_legacy_gpt_image_provider_still_routes_to_routin(self):
        env = {
            "GPT_IMAGE_PROVIDER": "routin",
            "ROUTIN_API_KEY": "ak-test",
        }

        assert should_use_routin_image_backend(env) is True


class TestRoutinVideoModel:
    """Locks the Ark-compatible task payload used by Routin video generation."""

    def test_i2v_local_image_submits_first_frame_content(
        self,
        monkeypatch,
        tmp_path,
    ):
        captured = {}
        image_path = _write_png(tmp_path / "ref.png")

        def fake_request(method, url, **kwargs):
            if method == "POST":
                captured["post_url"] = url
                captured["headers"] = kwargs["headers"]
                captured["body"] = kwargs["json"]
                return _FakeResponse(payload={"id": "task-1"})
            if url.endswith("/task-1"):
                return _FakeResponse(
                    payload={
                        "status": "succeeded",
                        "content": {"video_url": "https://example.com/video.mp4"},
                    }
                )
            return _FakeResponse(content=b"video-bytes")

        monkeypatch.setattr("src.models.routin.requests.request", fake_request)
        monkeypatch.setattr("src.models.routin.time.sleep", lambda _: None)

        output_path = tmp_path / "out.mp4"
        model = RoutinVideoModel({"api_key": "ak-test"})
        result_path, duration = model.generate(
            prompt="demo",
            output_path=str(output_path),
            img_path=image_path,
            model="seedance-2.0-i2v",
            duration=5,
            resolution="480p",
            aspect_ratio="9:16",
            seed=123,
            watermark=False,
        )

        assert result_path == str(output_path)
        assert duration >= 0
        assert output_path.read_bytes() == b"video-bytes"
        assert captured["post_url"].endswith("/contents/generations/tasks")
        assert captured["headers"]["Authorization"] == "Bearer ak-test"

        body = captured["body"]
        assert body["model"] == DEFAULT_ROUTIN_VIDEO_MODEL
        assert body["duration"] == 5
        assert body["resolution"] == "480p"
        assert body["ratio"] == "9:16"
        assert body["seed"] == 123
        assert body["watermark"] is False
        assert body["content"][0] == {"type": "text", "text": "demo"}
        assert body["content"][1]["role"] == "first_frame"
        assert body["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    def test_backend_selection_prefers_routin_when_configured(self, monkeypatch):
        monkeypatch.setenv("SEEDANCE_PROVIDER_MODE", "routin")
        monkeypatch.setenv("ROUTIN_API_KEY", "ak-test")
        monkeypatch.setenv("MULEROUTER_API_KEY", "muk-test")

        assert should_use_routin_video_backend("seedance-2.0-i2v")

    def test_video_provider_mode_takes_precedence_over_legacy_provider(self):
        env = {
            "SEEDANCE_PROVIDER_MODE": "mulerouter",
            "SEEDANCE_PROVIDER": "routin",
            "ROUTIN_API_KEY": "ak-test",
        }

        assert should_use_routin_video_backend("seedance-2.0-i2v", env=env) is False

    def test_legacy_seedance_provider_still_routes_to_routin(self):
        env = {
            "SEEDANCE_PROVIDER": "routin",
            "ROUTIN_API_KEY": "ak-test",
        }

        assert should_use_routin_video_backend("seedance-2.0-i2v", env=env) is True


def test_pipeline_routes_seedance_to_routin_adapter(monkeypatch):
    monkeypatch.setenv("SEEDANCE_PROVIDER_MODE", "routin")
    monkeypatch.setenv("ROUTIN_API_KEY", "ak-test")

    task = VideoTask(
        id="task-routin",
        project_id="script-1",
        image_url="https://example.com/ref.png",
        prompt="demo",
        model="seedance-2.0-i2v",
        duration=5,
        resolution="480p",
        ratio="9:16",
        seed=42,
    )
    calls = {}

    class FakeRoutinVideoModel:
        def __init__(self, config):
            calls["init_config"] = config

        def generate(self, **kwargs):
            calls["routin_kwargs"] = kwargs
            return kwargs["output_path"], 0.0

    class FakeWanxModel:
        def generate(self, **kwargs):
            calls["wanx_kwargs"] = kwargs
            raise AssertionError("Wanx path should not be used for Routin Seedance")

    monkeypatch.setattr("src.models.routin.RoutinVideoModel", FakeRoutinVideoModel)

    pipeline = _build_pipeline(task, FakeWanxModel())
    pipeline.process_video_task("script-1", "task-routin")

    assert "routin_kwargs" in calls
    assert "wanx_kwargs" not in calls
    assert calls["routin_kwargs"]["model"] == "seedance-2.0-i2v"
    assert calls["routin_kwargs"]["img_url"] == "https://example.com/ref.png"
    assert calls["routin_kwargs"]["img_path"] == "/tmp/downloaded-routin.png"
    assert calls["routin_kwargs"]["aspect_ratio"] == "9:16"
    assert task.status == "completed"
