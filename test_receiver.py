import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

from localsend_receiver import API, Discovery, GROUP, receiver


class ReceiverTests(AioHTTPTestCase):
    async def get_application(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.inbox = Path(temp.name)
        return receiver(self.inbox, {"alias": "frame"})

    async def test_transfer(self):
        data = io.BytesIO()
        Image.new("RGB", (8, 8)).save(data, "PNG")
        raw = data.getvalue()
        for _ in range(2):
            result = await self.client.post(API + "prepare-upload", json={"files": {
                "a": {"fileName": "../photo.png", "size": len(raw)},
                "b": {"fileName": "file.txt", "size": 1}}})
            body = await result.json()
            self.assertEqual(list(body["files"]), ["a"])
            query = dict(fileId="a", sessionId=body["sessionId"], token=body["files"]["a"])
            for expected in (200, 403):
                response = await self.client.post(API + "upload", params=query, data=raw)
                self.assertEqual(response.status, expected)
        self.assertEqual([p.read_bytes() for p in self.inbox.iterdir()], [raw, raw])

    async def test_invalid_image(self):
        result = await self.client.post(API + "prepare-upload", json={"files": {
            "a": {"fileName": "photo.jpg", "size": 3}}})
        body = await result.json()
        query = dict(fileId="a", sessionId=body["sessionId"], token=body["files"]["a"])
        response = await self.client.post(API + "upload", params=query, data=b"bad")
        self.assertEqual(response.status, 415)
        self.assertFalse(list(self.inbox.iterdir()))

    async def test_discovery(self):
        d = Discovery({"fingerprint": "frame"})
        transport = Mock()
        d.connection_made(transport)
        d.datagram_received(b'{"announce":true,"fingerprint":"phone"}', ("192.168.1.5", 53317))
        data, group = transport.sendto.call_args.args
        self.assertEqual(group, GROUP)
        self.assertFalse(json.loads(data)["announce"])
