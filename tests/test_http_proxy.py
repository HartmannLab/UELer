"""Remote reads go through the proxy named in the environment.

On a host that reaches the internet only through a proxy (``HTTPS_PROXY`` /
``HTTP_PROXY``), fsspec's HTTP filesystem connected directly unless told to
trust the environment, so every image read of a BioImage Archive study failed
while the ``requests`` calls, which use the proxy by default, succeeded. Both
fsspec entry points, the archive loader's byte-range opener and the Parquet
cell-table source, are checked here against a local forwarding proxy.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import tests.bootstrap  # noqa: F401  # Ensure shared test bootstrap runs

import numpy as np
import pandas as pd

from tests.test_issue141_cell_table_parquet import _RangeServer
from ueler.bia_loader import _open_remote
from ueler.cell_table_source import open_parquet_source

_RELAYED = ("content-type", "content-length", "content-range", "accept-ranges")


class _ProxyHandler(BaseHTTPRequestHandler):
    """A forwarding HTTP proxy: the request line carries the absolute URL."""

    seen: list
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def do_GET(self):
        self._relay("GET")

    def do_HEAD(self):
        self._relay("HEAD")

    def _relay(self, method):
        self.seen.append(self.path)
        headers = {k: v for k, v in self.headers.items() if k.lower() == "range"}
        request = urllib.request.Request(self.path, method=method, headers=headers)
        try:
            response = self.direct.open(request, timeout=10)
            status, reply_headers = response.status, response.headers
            body = response.read() if method == "GET" else b""
        except urllib.error.HTTPError as err:
            status, reply_headers, body = err.code, err.headers, err.read()
        self.send_response(status)
        for key, value in reply_headers.items():
            if key.lower() in _RELAYED:
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class _Proxy:
    def __enter__(self):
        self.seen = []
        handler = type("_BoundProxy", (_ProxyHandler,), {"seen": self.seen})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()


def _proxy_env(url):
    """The environment of a proxied host: every request to go through *url*."""
    names = ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")
    env = {name: url for name in names}
    env.update({"NO_PROXY": "", "no_proxy": ""})
    return mock.patch.dict(os.environ, env)


class RemoteReadsUseTheEnvironmentProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.frame = pd.DataFrame({"label": np.arange(1, 201), "M01": np.linspace(0.0, 1.0, 200)})
        cls.frame.to_parquet(os.path.join(cls.tmp, "cells.parquet"), index=False)
        with open(os.path.join(cls.tmp, "cells.parquet"), "rb") as fh:
            cls.head = fh.read(4)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_archive_reads_go_through_the_proxy(self):
        with _RangeServer(self.tmp) as server, _Proxy() as proxy, _proxy_env(proxy.url):
            url = f"{server.url}/cells.parquet"
            with _open_remote(url) as handle:
                self.assertEqual(handle.read(4), self.head)
        self.assertTrue(proxy.seen, "the byte-range opener connected directly, not through HTTP_PROXY")
        self.assertTrue(all(path == url for path in proxy.seen))

    def test_parquet_cell_table_goes_through_the_proxy(self):
        with _RangeServer(self.tmp) as server, _Proxy() as proxy, _proxy_env(proxy.url):
            source = open_parquet_source(f"{server.url}/cells.parquet")
            try:
                got = source.read_columns(["M01"])
            finally:
                source.close()
        np.testing.assert_allclose(got["M01"].to_numpy(), self.frame["M01"].to_numpy())
        self.assertTrue(proxy.seen, "the Parquet source connected directly, not through HTTP_PROXY")

    def test_a_caller_can_still_turn_the_environment_off(self):
        with _RangeServer(self.tmp) as server, _Proxy() as proxy, _proxy_env(proxy.url):
            source = open_parquet_source(f"{server.url}/cells.parquet", storage_options={"client_kwargs": {"trust_env": False}})
            try:
                self.assertEqual(source.n_rows, len(self.frame))
            finally:
                source.close()
        self.assertEqual(proxy.seen, [])


if __name__ == "__main__":
    unittest.main()
