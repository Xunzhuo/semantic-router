"""The remote System One APIs speak vllm-sr/5.0, the same behind a gateway
header, and the strict systemone/0.2 standard."""

import os
import unittest
from unittest import mock

import httpx
from provider_mocker import systemone_remote
from provider_mocker.app import app

KEY = "sk-remote-test"
STATE = "The checkout service returns HTTP 500 since this morning's deploy. Find the cause and fix it."
QUESTIONS = {
    "task": {
        "type": "choice",
        "instructions": "What kind of work does this request ask for?",
        "criteria": {
            "debug": "Find and fix a bug",
            "build": "Build something new",
            "explain": "Explain or answer a question",
        },
    },
    "needs_tools": {
        "type": "noul",
        "instructions": "Does answering it need to run code or read files?",
    },
}


class RemoteSystemOneTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        patcher = mock.patch.dict(os.environ, {systemone_remote.KEY_ENV: KEY})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fixture"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def call(self, method, path, body=None, headers=None):
        headers = {"Authorization": f"Bearer {KEY}"} if headers is None else headers
        return await self.client.request(method, path, json=body, headers=headers)

    async def test_native_lists_models_with_their_cards(self):
        listing = (await self.call("GET", "/native/v1/models")).json()
        names = [model["name"] for model in listing["models"]]
        self.assertEqual(names, ["vllm-sr/vela3-mini", "vllm-sr/d3-flash"])
        self.assertIn("span", listing["models"][0]["card"]["question_types"])

    async def test_standard_lists_models_without_cards(self):
        listing = (await self.call("GET", "/standard/v1/models")).json()
        self.assertEqual(listing["models"][0]["name"], "acme/decider-1")
        self.assertNotIn("card", listing["models"][0])

    async def test_each_api_answers_the_choice_and_the_noul(self):
        for prefix, model, headers in (
            ("/native", "vllm-sr/vela3-mini", None),
            ("/standard", "acme/decider-1", None),
            ("/gateway", "vllm-sr/d3-flash", {"X-Gateway-Key": KEY}),
        ):
            response = await self.call(
                "POST",
                f"{prefix}/v1/systemone",
                {"model": model, "state": STATE, "questions": QUESTIONS},
                headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
            answers = response.json()["answers"]
            self.assertEqual(answers["task"]["choice"], "debug")
            self.assertAlmostEqual(sum(answers["task"]["probabilities"].values()), 1.0)
            self.assertGreater(answers["needs_tools"]["noul"], 0.5)

    async def test_native_answers_a_batch_by_name(self):
        response = await self.call(
            "POST",
            "/native/v1/systemone/batch",
            {
                "model": "vllm-sr/vela3-mini",
                "requests": {
                    "first": {"state": STATE, "questions": QUESTIONS},
                    "second": {
                        "state": "Explain what a monad is.",
                        "questions": QUESTIONS,
                    },
                },
                "options": {"deadline_ms": 2000},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        responses = response.json()["responses"]
        self.assertEqual(responses["second"]["answers"]["task"]["choice"], "explain")
        self.assertLess(responses["second"]["answers"]["needs_tools"]["noul"], 0.5)

    async def test_standard_refuses_what_the_standard_does_not_define(self):
        for body in (
            {
                "model": "acme/decider-1",
                "state": STATE,
                "questions": QUESTIONS,
                "options": {},
            },
            {
                "model": "acme/decider-1",
                "state": STATE,
                "questions": {"labels": {"type": "set", "criteria": {"a": "b"}}},
            },
        ):
            response = await self.call("POST", "/standard/v1/systemone", body)
            self.assertEqual(response.status_code, 422, response.text)
        batch = await self.call("POST", "/standard/v1/systemone/batch", {})
        self.assertEqual(batch.status_code, 404)

    async def test_a_wrong_or_misplaced_key_is_refused(self):
        wrong = await self.call(
            "GET", "/native/v1/models", headers={"Authorization": "Bearer nope"}
        )
        self.assertEqual(wrong.status_code, 401)
        bearer_at_gateway = await self.call("GET", "/gateway/v1/models")
        self.assertEqual(bearer_at_gateway.status_code, 401)
        unknown_model = await self.call(
            "POST",
            "/native/v1/systemone",
            {"model": "acme/decider-1", "state": STATE, "questions": QUESTIONS},
        )
        self.assertEqual(unknown_model.status_code, 404)


if __name__ == "__main__":
    unittest.main()
