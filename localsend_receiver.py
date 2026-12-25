"""Receive LocalSend v2 photos on a trusted home LAN without desktop login."""
import asyncio
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import tempfile
import time

from aiohttp import web
from PIL import Image

PORT = 53317
GROUP = ("224.0.0.167", PORT)
API = "/api/localsend/v2/"
LIMIT = 32 * 1024**2
NETWORKS = tuple(map(ipaddress.ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
)))


def local(ip):
    return any(ipaddress.ip_address(ip) in network for network in NETWORKS)


class Discovery(asyncio.DatagramProtocol):
    def __init__(self, info):
        self.info = info

    def connection_made(self, transport):
        self.transport = transport
        self.broadcast(True)

    def broadcast(self, announce):
        self.transport.sendto(json.dumps(dict(self.info, announce=announce)).encode(), GROUP)

    def datagram_received(self, data, addr):
        if not local(addr[0]) or len(data) > 8192:
            return
        try:
            msg = json.loads(data)
        except (ValueError, RecursionError):
            return
        if (isinstance(msg, dict) and msg.get("announce") is True
                and msg.get("fingerprint") != self.info["fingerprint"]):
            self.broadcast(False)


async def discover(info):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", PORT))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                        socket.inet_aton(GROUP[0]) + socket.inet_aton("0.0.0.0"))
        transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: Discovery(info), sock=sock)
        try:
            yield
        finally:
            transport.close()


@web.middleware
async def lan_only(request, handler):
    if not local(request.remote) or request.headers.get("Origin"):
        raise web.HTTPForbidden()
    return await handler(request)


def receiver(inbox, info):
    app = web.Application(middlewares=[lan_only], client_max_size=256 * 1024)
    sessions = {}
    slots = asyncio.Semaphore(2)
    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".gif": "GIF",
               ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        pass
    else:
        register_heif_opener()
        formats.update({".heic": "HEIF", ".heif": "HEIF"})

    async def identify(request):
        return web.json_response(info)

    async def prepare(request):
        try:
            files = (await request.json())["files"]
        except (ValueError, KeyError, TypeError, RecursionError):
            raise web.HTTPBadRequest()
        if not isinstance(files, dict) or len(files) > 100:
            raise web.HTTPBadRequest()
        now = time.monotonic()
        for key, (expiry, _) in list(sessions.items()):
            if expiry <= now:
                del sessions[key]
        if len(sessions) >= 16:
            raise web.HTTPTooManyRequests()
        allowed = {}
        for fid, item in files.items():
            if not isinstance(item, dict) or not isinstance(item.get("fileName"), str):
                continue
            ext = Path(item["fileName"]).suffix.lower()
            size = item.get("size")
            if ext in formats and type(size) is int and 0 < size <= LIMIT:
                allowed[fid] = (secrets.token_hex(16), ext, size, item.get("sha256"))
        if not allowed:
            raise web.HTTPForbidden()
        sid = secrets.token_hex(16)
        sessions[request.remote, sid] = (now + 1800, allowed)
        return web.json_response({"sessionId": sid, "files": {k: v[0] for k, v in allowed.items()}})

    async def cancel(request):
        sessions.pop((request.remote, request.query.get("sessionId")), None)
        return web.Response()

    async def upload(request):
        q = request.query
        key = (request.remote, q.get("sessionId"))
        expiry, pending = sessions.get(key, (0, {}))
        fid = q.get("fileId")
        if expiry <= time.monotonic() or fid not in pending or pending[fid][0] != q.get("token"):
            raise web.HTTPForbidden()
        _, ext, size, checksum = pending.pop(fid)
        if not pending:
            del sessions[key]
        async with slots:
            if shutil.disk_usage(inbox).free < 256 * 1024**2 + 2 * LIMIT:
                raise web.HTTPServiceUnavailable()
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=inbox, prefix=".incoming-", delete=False) as out:
                path = Path(out.name)
                try:
                    async for chunk in request.content.iter_chunked(65536):
                        size -= len(chunk)
                        if size < 0:
                            raise web.HTTPBadRequest()
                        digest.update(chunk)
                        out.write(chunk)
                    out.close()
                    if size or (checksum and checksum != digest.hexdigest()):
                        raise web.HTTPUnprocessableEntity()
                    try:
                        with Image.open(path, formats=[formats[ext]]) as photo:
                            if photo.width * photo.height > 50000000:
                                raise web.HTTPUnsupportedMediaType()
                            photo.verify()
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                        raise web.HTTPUnsupportedMediaType()
                    # Publish only complete files. Sender names never become local paths.
                    os.link(path, inbox / (secrets.token_hex(16) + ext))
                finally:
                    out.close()
                    path.unlink(missing_ok=True)
        return web.Response()

    app.router.add_get(API + "info", identify)
    for name, handler in (("register", identify), ("prepare-upload", prepare),
                          ("upload", upload), ("cancel", cancel)):
        app.router.add_post(API + name, handler)
    return app


if __name__ == "__main__":
    state = Path(os.environ["STATE_DIRECTORY"])
    cert = state / "cert.pem"
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, state / "key.pem")
    fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
    info = dict(alias=f"eInkFrame {socket.gethostname()} {fingerprint[:4]}", version="2.0",
                deviceType="headless", fingerprint=fingerprint, port=PORT, protocol="https",
                download=False)
    inbox = Path.home() / "Pictures" / "eInkFrame"
    inbox.mkdir(parents=True, exist_ok=True)
    app = receiver(inbox, info)
    app.cleanup_ctx.append(lambda app: discover(info))
    web.run_app(app, host="0.0.0.0", port=PORT, ssl_context=tls, access_log=None)
