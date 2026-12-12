import asyncio
import json
import unittest

import httpx

from agent_companion.models.bailian_decision import BailianDecisionError, BailianDecisionModel


_STATE = {"assistant": "合成上下文", "user": "合成输入"}
_CRITERIA = {"a": "类别 A", "b": "类别 B"}
_INSTRUCTIONS = "合成分类标准"
_ANSWER = {"type": "choice", "choice": "a", "probabilities": {"a": 0.95, "b": 0.05}, "confidence": 0.6}


class BailianDecisionTests(unittest.IsolatedAsyncioTestCase):
    async def _classify(self, handler):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
            model = BailianDecisionModel(client, model="fixture-model", workspace_id="fixture-workspace",
                                         region="ap-southeast-1")
            return await model.classify(state=_STATE, instructions=_INSTRUCTIONS, criteria=_CRITERIA)

    async def test_exact_system_one_choice_contract(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.host, "fixture-workspace.ap-southeast-1.maas.aliyuncs.com")
            self.assertEqual(request.url.path, "/compatible-mode/v1/systemone")
            self.assertEqual(json.loads(request.content), {"model": "fixture-model", "state": _STATE,
                "questions": {"classification": {"type": "choice", "instructions": _INSTRUCTIONS,
                                                  "criteria": _CRITERIA}}})
            return httpx.Response(200, json={"answers": {"classification": _ANSWER}})

        result = await self._classify(handler)
        self.assertEqual(result.choice, "a")
        self.assertEqual(result.probabilities["a"], 0.95)
        self.assertEqual(result.confidence, 0.6)
        self.assertIsNone(result.server_ms)

    async def test_optional_server_latency_is_diagnostic_only(self):
        for value, expected in ((52.9, 52.9), (0, 0), (-1, None), (True, None), ("invalid", None), (None, None)):
            with self.subTest(value=value):
                response = {"answers": {"classification": _ANSWER}, "latency_ms": value}
                result = await self._classify(lambda _: httpx.Response(200, json=response))
                self.assertEqual(result.choice, "a")
                self.assertEqual(result.server_ms, expected)

    async def test_malformed_answer_never_leaks_payload(self):
        for answer in (None, {}, _ANSWER | {"choice": "private fixture"}, _ANSWER | {"type": "noul"},
                       _ANSWER | {"choice": ["a"]}, _ANSWER | {"confidence": True},
                       _ANSWER | {"probabilities": {"a": 1}}, _ANSWER | {"probabilities": {"a": True, "b": 0}},
                       _ANSWER | {"probabilities": {"a": 1.1, "b": -0.1}},
                       _ANSWER | {"probabilities": {"a": 0.95, "b": 0.15}},
                       _ANSWER | {"probabilities": {"a": 10**200, "b": 0}}):
            with self.subTest(fields=type(answer)):
                with self.assertRaisesRegex(BailianDecisionError, "^decision_invalid_response$"):
                    await self._classify(lambda _: httpx.Response(200, json={"answers": {"classification": answer}}))
        duplicate = json.dumps({"answers": {"classification": _ANSWER}}).replace('"a": 0.95', '"a": 0.05, "a": 0.95')
        for body in (b"not-json", b"{\"confidence\":NaN}", duplicate.encode(), b"x" * 33_000):
            with self.assertRaisesRegex(BailianDecisionError, "^decision_(invalid_response|response_limit)$"):
                await self._classify(lambda _: httpx.Response(200, content=body))

    async def test_redirect_and_transport_failure_are_not_retried(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(307, headers={"Location": "https://fixture.invalid/other"})

        with self.assertRaisesRegex(BailianDecisionError, "^decision_http_status$"):
            await self._classify(handler)
        self.assertEqual(len(requests), 1)

        def fail(request):
            raise httpx.ReadError("private fixture", request=request)

        with self.assertRaisesRegex(BailianDecisionError, "^decision_transport_failed$"):
            await self._classify(fail)

    async def test_task_cancellation_reaches_transport(self):
        entered, cleaned = asyncio.Event(), asyncio.Event()

        async def handler(_):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cleaned.set()

        task = asyncio.create_task(self._classify(handler))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(cleaned.is_set())
