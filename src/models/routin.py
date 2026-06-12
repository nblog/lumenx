"""Routin provider adapters for OpenAI-compatible images and Seedance video.

Routin exposes an OpenAI-compatible image endpoint and an Ark-compatible
content-generation task endpoint. The image adapter only overrides credentials
and base URL from ``OpenAIImageModel``. The video adapter mirrors the local
Routin reference CLI without requiring the Volcengine Ark SDK at runtime.
"""

import base64
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import requests

from .base import VideoGenModel
from .image import OpenAIImageModel
from ..utils.oss_utils import OSSImageUploader, is_object_key

logger = logging.getLogger(__name__)

DEFAULT_ROUTIN_OPENAI_BASE_URL = "https://api.routin.ai/v1"
DEFAULT_ROUTIN_VIDEO_BASE_URL = "https://api.routin.ai/api/v3"
DEFAULT_ROUTIN_VIDEO_MODEL = "doubao-seedance-2-0-fast-260128"
POLL_INTERVAL = 5
MAX_WAIT = 900
TERMINAL_STATUSES = {"succeeded", "failed", "canceled", "cancelled"}


def _env_mode(
    keys: Tuple[str, ...],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    env_map = env or os.environ
    for key in keys:
        value = (env_map.get(key) or "").strip().lower()
        if value:
            return value
    return "auto"


def should_use_routin_image_backend(env: Optional[Mapping[str, str]] = None) -> bool:
    """Resolve whether GPT Image requests should use Routin."""
    env_map = env or os.environ
    mode = _env_mode(
        (
            "GPT_IMAGE_PROVIDER_MODE",
            "ROUTIN_IMAGE_PROVIDER",
            "GPT_IMAGE_PROVIDER",
            "OPENAI_IMAGE_PROVIDER",
        ),
        env=env_map,
    )
    if mode in {"routin", "routinai"}:
        return True
    if mode in {"openai", "native", "mulerouter", "mulerun", "proxy"}:
        return False

    has_routin_key = bool(env_map.get("ROUTIN_API_KEY") or env_map.get("ARK_API_KEY"))
    has_other_key = bool(env_map.get("MULEROUTER_API_KEY") or env_map.get("OPENAI_API_KEY"))
    return has_routin_key and not has_other_key


def should_use_routin_video_backend(
    model_name: str = "",
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Resolve whether Seedance video requests should use Routin."""
    env_map = env or os.environ
    normalized_model = (model_name or "").strip().lower()
    if normalized_model.startswith(("doubao-seedance", "routin/seedance")):
        return True

    mode = _env_mode(
        ("SEEDANCE_PROVIDER_MODE", "ROUTIN_VIDEO_PROVIDER", "SEEDANCE_PROVIDER"),
        env=env_map,
    )
    if mode in {"routin", "routinai"}:
        return True
    if mode in {"mulerouter", "mulerun", "proxy", "dashscope"}:
        return False

    has_routin_key = bool(env_map.get("ROUTIN_API_KEY") or env_map.get("ARK_API_KEY"))
    has_mulerouter_key = bool(env_map.get("MULEROUTER_API_KEY"))
    return has_routin_key and not has_mulerouter_key


class RoutinImageModel(OpenAIImageModel):
    """OpenAI-compatible Routin image generation adapter."""

    def __init__(self, config: Dict[str, Any]):
        normalized_config = dict(config or {})
        params = dict(normalized_config.get("params") or {})
        params.setdefault("model_name", os.getenv("ROUTIN_IMAGE_MODEL", "gpt-image-2"))
        normalized_config["params"] = params
        super().__init__(normalized_config)

    @property
    def api_key(self) -> Optional[str]:
        api_key = (
            self.config.get("api_key")
            or self.params.get("api_key")
            or os.getenv("ROUTIN_API_KEY")
            or os.getenv("ARK_API_KEY")
        )
        if not api_key:
            logger.warning("ROUTIN_API_KEY not found in config or environment variables.")
        return api_key

    @property
    def base_url(self) -> str:
        return (
            self.config.get("base_url")
            or self.params.get("base_url")
            or os.getenv("ROUTIN_OPENAI_BASE_URL")
            or os.getenv("ROUTIN_IMAGE_BASE_URL")
            or os.getenv("ROUTIN_BASE_URL")
            or DEFAULT_ROUTIN_OPENAI_BASE_URL
        ).rstrip("/")

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "openai package not installed. Run: pip install openai>=2.0.0"
                ) from exc

            if not self.api_key:
                raise RuntimeError("ROUTIN_API_KEY not set in environment")

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client


class RoutinVideoModel(VideoGenModel):
    """Seedance 2.0 video generation through Routin's Ark-compatible API."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config or {})
        params = self.config.get("params", {})
        self.api_key = (
            self.config.get("api_key")
            or params.get("api_key")
            or os.getenv("ROUTIN_API_KEY")
            or os.getenv("ARK_API_KEY")
            or ""
        )
        self.base_url = (
            self.config.get("base_url")
            or params.get("base_url")
            or os.getenv("ROUTIN_VIDEO_BASE_URL")
            or os.getenv("ROUTIN_ARK_BASE_URL")
            or DEFAULT_ROUTIN_VIDEO_BASE_URL
        ).rstrip("/")
        self.model_name = (
            params.get("model_name")
            or os.getenv("ROUTIN_VIDEO_MODEL")
            or DEFAULT_ROUTIN_VIDEO_MODEL
        )

    def generate(
        self,
        prompt: str,
        output_path: str,
        img_url: Optional[str] = None,
        img_path: Optional[str] = None,
        **kwargs,
    ) -> Tuple[str, float]:
        if not self.api_key:
            raise RuntimeError("ROUTIN_API_KEY not set in environment")

        start_time = time.time()
        model = self._resolve_model(kwargs.get("model") or kwargs.get("model_name"))
        content = self._build_content(
            prompt=prompt,
            img_url=img_url,
            img_path=img_path,
            ref_image_urls=kwargs.get("ref_image_urls") or [],
            generation_mode=kwargs.get("generation_mode") or "",
            first_frame=kwargs.get("first_frame") or kwargs.get("first_frame_url"),
            last_frame=kwargs.get("last_frame") or kwargs.get("last_frame_url"),
        )
        body = self._build_task_body(model=model, content=content, kwargs=kwargs)

        task_id = self._submit_task(body)
        logger.info("[Routin] Task submitted: %s (model=%s)", task_id, model)
        result = self._poll_task(task_id)
        video_url = self._extract_video_url(result)
        self._download_file(video_url, output_path)

        generation_time = time.time() - start_time
        logger.info("[Routin] Done in %.1fs -> %s", generation_time, output_path)
        return output_path, generation_time

    def _resolve_model(self, requested_model: Optional[str]) -> str:
        model = (requested_model or "").strip()
        if not model:
            return self.model_name
        normalized = model.lower()
        if normalized.startswith(("seedance", "routin/seedance")):
            return self.model_name
        return model

    def _build_content(
        self,
        *,
        prompt: str,
        img_url: Optional[str],
        img_path: Optional[str],
        ref_image_urls: List[str],
        generation_mode: str,
        first_frame: Optional[str],
        last_frame: Optional[str],
    ) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]

        primary_image = img_path or img_url
        is_reference_mode = generation_mode == "r2v" or bool(ref_image_urls)
        reference_images: List[str] = []

        if is_reference_mode:
            if primary_image:
                reference_images.append(primary_image)
            reference_images.extend(ref_image_urls)
        elif primary_image and not first_frame:
            first_frame = primary_image

        if last_frame and reference_images:
            raise ValueError("Routin last_frame cannot be combined with reference images.")

        for ref in self._dedupe(reference_images)[:9]:
            content.append(self._image_content(ref, role="reference_image"))
        if first_frame:
            content.append(self._image_content(first_frame, role="first_frame"))
        if last_frame:
            content.append(self._image_content(last_frame, role="last_frame"))

        return content

    def _build_task_body(
        self,
        *,
        model: str,
        content: List[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        ratio = kwargs.get("ratio") or kwargs.get("aspect_ratio")
        generate_audio = kwargs.get("generate_audio")
        if generate_audio is None:
            generate_audio = kwargs.get("audio")

        body: Dict[str, Any] = {
            "model": model,
            "content": content,
        }
        for key, value in (
            ("resolution", kwargs.get("resolution")),
            ("ratio", ratio),
            ("duration", kwargs.get("duration")),
            ("frames", kwargs.get("frames")),
            ("seed", kwargs.get("seed")),
            ("camera_fixed", kwargs.get("camera_fixed")),
            ("watermark", kwargs.get("watermark")),
            ("generate_audio", generate_audio),
            ("return_last_frame", kwargs.get("return_last_frame")),
            ("service_tier", kwargs.get("service_tier")),
            ("execution_expires_after", kwargs.get("execution_expires_after")),
            ("callback_url", kwargs.get("callback_url")),
        ):
            if value is not None:
                body[key] = value
        return body

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _tasks_url(self) -> str:
        return f"{self.base_url}/contents/generations/tasks"

    def _submit_task(self, body: Dict[str, Any]) -> str:
        response = self._request_with_retry(
            "POST",
            self._tasks_url(),
            headers=self._headers(),
            json=body,
            timeout=120,
        )
        data = response.json()
        task_id = (
            data.get("id")
            or data.get("task_id")
            or data.get("task", {}).get("id")
            or data.get("data", {}).get("id")
            or data.get("data", {}).get("task_id")
        )
        if not task_id:
            raise RuntimeError(f"Routin: no task id in response: {data}")
        return str(task_id)

    def _poll_task(self, task_id: str) -> Dict[str, Any]:
        poll_url = f"{self._tasks_url()}/{task_id}"
        elapsed = 0
        last_status = ""

        while elapsed <= MAX_WAIT:
            response = self._request_with_retry(
                "GET",
                poll_url,
                headers=self._headers(),
                timeout=60,
            )
            data = response.json()
            status = self._extract_status(data)
            if status != last_status:
                logger.info("[Routin] Poll status: %s (%ss)", status, elapsed)
                last_status = status

            if status in TERMINAL_STATUSES:
                if status == "succeeded":
                    return data
                error = data.get("error") or data.get("data", {}).get("error") or {}
                raise RuntimeError(f"Routin task {status}: {error or data}")

            time.sleep(POLL_INTERVAL)
            elapsed += POLL_INTERVAL

        raise RuntimeError(f"Routin task timed out after {MAX_WAIT}s")

    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = 3,
        **kwargs,
    ) -> requests.Response:
        for attempt in range(max_retries):
            response = requests.request(method, url, **kwargs)
            if response.status_code in (429, 502, 503, 504) and attempt < max_retries - 1:
                wait = min(2**attempt * 5, 60)
                logger.warning(
                    "[Routin] HTTP %s, retry in %ss (attempt %s)",
                    response.status_code,
                    wait,
                    attempt + 1,
                )
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("Routin: max retries exceeded")

    def _image_content(self, ref: str, *, role: str) -> Dict[str, Any]:
        return {
            "type": "image_url",
            "role": role,
            "image_url": {"url": self._image_ref_to_url(ref)},
        }

    def _image_ref_to_url(self, ref: str) -> str:
        if ref.startswith(("http://", "https://", "data:")):
            return ref

        if is_object_key(ref):
            uploader = OSSImageUploader()
            if uploader.is_configured:
                signed_url = uploader.sign_url_for_api(ref)
                if signed_url:
                    return signed_url
            raise ValueError(
                "Routin image input received an OSS object key but OSS is not configured."
            )

        path = Path(ref)
        if not path.is_file() and not path.is_absolute():
            output_path = Path("output") / ref
            if output_path.is_file():
                path = output_path

        if not path.is_file():
            raise ValueError(f"Routin reference image not found: {ref}")

        mime_type, _ = mimetypes.guess_type(path.name)
        if not mime_type:
            mime_type = "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    @staticmethod
    def _dedupe(values: List[str]) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for value in values:
            if not value or value in seen:
                continue
            deduped.append(value)
            seen.add(value)
        return deduped

    @staticmethod
    def _extract_status(data: Dict[str, Any]) -> str:
        task = data.get("task") if isinstance(data.get("task"), dict) else {}
        inner = data.get("data") if isinstance(data.get("data"), dict) else {}
        status = data.get("status") or task.get("status") or inner.get("status")
        return str(status or "unknown").strip().lower()

    @staticmethod
    def _extract_video_url(data: Dict[str, Any]) -> str:
        candidates = [
            data.get("content"),
            data.get("output"),
            data.get("data"),
            data.get("task"),
        ]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            video_url = candidate.get("video_url") or candidate.get("url")
            if video_url:
                return str(video_url)

        videos = data.get("videos") or data.get("creations")
        if isinstance(videos, list) and videos:
            first = videos[0]
            if isinstance(first, str):
                return first
            if isinstance(first, dict):
                video_url = first.get("video_url") or first.get("url")
                if video_url:
                    return str(video_url)

        raise RuntimeError(f"Routin task succeeded but no video URL was returned: {data}")

    def _download_file(self, url: str, output_path: str) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        response = self._request_with_retry("GET", url, timeout=120, stream=True)
        temp_path = output_path + ".tmp"
        try:
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            os.replace(temp_path, output_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
        return output_path
