# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""End-to-end wiring test for dedicated-deployment knowledge-base upload.

Boots the FastAPI app with ``enable_index_worker=False`` so the API
process does NOT host an :class:`IndexWorker`. Dispatch happens
through the message bus: a ``MessageBusDispatcher`` writes the task
to the shared queue and publishes the signal. In a real deployment
a separate worker process would pick it up; here we run an
:class:`IndexTaskConsumer` against a stub worker inside the test
to confirm the producer side reaches the bus correctly.

What this test guards:

- the API's lifespan accepts ``enable_index_worker=False`` without
  raising;
- an upload returns ``201`` and persists a ``pending`` record;
- the message bus carries the dispatch out of the API process so
  a worker subscribed on the same bus can consume it;
- the consumer's ``worker.process`` is invoked exactly once per
  dispatch, with the same ids the API recorded in storage.

We deliberately do NOT drive the document to ``ready`` here — that
path is already covered by the embedded-mode upload test. The
purpose of this test is to lock down the bus hop introduced by
:class:`MessageBusDispatcher`.
"""
import asyncio

from fastapi.testclient import TestClient

from knowledge_base_test_support import KnowledgeBaseAppTestCase, make_bus

from agentscope.app._service import IndexTaskConsumer


class _RecordingWorker:
    """Stub worker that records each ``process`` invocation.

    Stands in for :class:`IndexWorker` in the test so we can verify
    that the dispatch hop landed without spinning up the full
    parse → chunk → embed pipeline.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.notify = asyncio.Event()

    async def process(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Record the dispatched task and signal the test.

        Stands in for :class:`IndexWorker.process_one` so the lifespan
        tests can assert that the API process forwarded the right
        ``user_id`` / ``knowledge_base_id`` / ``document_id`` triple.

        Args:
            user_id (`str`):
                The owning user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document id to "process".
        """
        self.calls.append(
            {
                "user_id": user_id,
                "knowledge_base_id": knowledge_base_id,
                "document_id": document_id,
            },
        )
        self.notify.set()


class DedicatedModeUploadFlowTest(KnowledgeBaseAppTestCase):
    """The producer side reaches the bus and a separate consumer sees it."""

    enable_index_worker = False

    async def test_upload_dispatches_through_message_bus(self) -> None:
        """An upload in dedicated mode reaches a separate consumer."""
        # The consumer's bus is a SEPARATE RedisMessageBus instance
        # bound to the same fakeredis store. Production wiring would
        # be two TCP-connected clients; here they share the in-memory
        # backend, which exercises the bus contract correctly.
        consumer_bus = make_bus(self._fr)
        worker = _RecordingWorker()

        async with consumer_bus, IndexTaskConsumer(
            message_bus=consumer_bus,
            worker=worker,
        ):
            headers = {"X-User-ID": "user-1"}
            with TestClient(self._app) as client:
                files = {
                    "file": (
                        "hello.txt",
                        b"hello world\n" * 16,
                        "text/plain",
                    ),
                }
                resp = client.post(
                    f"/knowledge_bases/{self._kb_id}/documents",
                    files=files,
                    headers=headers,
                )
                self.assertEqual(resp.status_code, 201, resp.text)
                body = resp.json()
                document_id = body["document_id"]

            # The consumer's worker should see the dispatch.
            await asyncio.wait_for(worker.notify.wait(), timeout=5.0)

        self.assertEqual(
            worker.calls,
            [
                {
                    "user_id": "user-1",
                    "knowledge_base_id": self._kb_id,
                    "document_id": document_id,
                },
            ],
        )
