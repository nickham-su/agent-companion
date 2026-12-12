"""百炼 System One 分类适配器，不含通话策略。"""

from collections.abc import Mapping
import json
import math

import httpx

from ..config import bailian_llm_base_url
from .decision import DecisionResult

_QUESTION = "classification"
_MAX_RESPONSE_BYTES = 32 * 1024


class BailianDecisionError(Exception):
    """仅包含安全诊断，不附带服务端响应或请求正文。"""


def _valid_probability(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


class BailianDecisionModel:
    def __init__(self, client: httpx.AsyncClient, *, model: str, workspace_id: str, region: str) -> None:
        self._client = client
        self._url = f"{bailian_llm_base_url(region, workspace_id)}/systemone"
        self._model = model

    async def classify(self, *, state: Mapping[str, str], instructions: str,
                       criteria: Mapping[str, str]) -> DecisionResult:
        try:
            async with self._client.stream(
                "POST", self._url, follow_redirects=False,
                json={"model": self._model, "state": dict(state), "questions": {
                    _QUESTION: {"type": "choice", "instructions": instructions, "criteria": dict(criteria)},
                }},
            ) as response:
                if not response.is_success:
                    raise BailianDecisionError("decision_http_status")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise BailianDecisionError("decision_response_limit")
                    body.extend(chunk)
        except httpx.HTTPError:
            raise BailianDecisionError("decision_transport_failed") from None
        try:
            payload = json.loads(body, object_pairs_hook=_unique_object)
            answer = payload["answers"][_QUESTION]
            choice, probabilities, confidence = answer["choice"], answer["probabilities"], answer["confidence"]
            if (answer["type"] != "choice" or not isinstance(choice, str) or choice not in criteria
                    or not isinstance(probabilities, dict) or probabilities.keys() != criteria.keys()
                    or not all(_valid_probability(value) for value in probabilities.values())
                    or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6)
                    or not _valid_probability(confidence)):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            raise BailianDecisionError("decision_invalid_response") from None
        # 诊断字段异常不影响合法的分类结果，也不透传任意服务端内容。
        latency = payload.get("latency_ms")
        if type(latency) not in (int, float) or not 0 <= latency < math.inf:
            latency = None
        return DecisionResult(choice, probabilities, confidence, server_ms=latency)
