"""The offline layer calculator needs an independent script hash and a local-only command."""

import base64
import hashlib
from html.parser import HTMLParser
import re
import unittest

from tools import device_site, offline


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.loads = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "src" in values:
            self.loads.append(values["src"])
        if tag == "link" and values.get("rel") != "canonical":
            self.loads.append(values["href"])


class OfflineExperts(unittest.TestCase):
    def test_self_contained_script_and_restricted_network(self):
        for kit in (False, True):
            page = offline.build("moe/layers/index.html", kit=kit)
            assets = Assets()
            assets.feed(page)
            self.assertTrue(assets.loads and all(url.startswith("data:") for url in assets.loads))
            script, = re.findall(r"<script>(.*?)</script>", page, re.S)
            digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
            self.assertIn(f"script-src 'sha256-{digest}'", page)
            self.assertIn("connect-src 'none'", page)
            self.assertIn("window.OFFLINE_EXPERTS=true", script)
            self.assertEqual("window.OFFLINE_KIT=true" in script, kit)
            self.assertIn("const ExpertData", script)
            self.assertIn("const DeviceReport", script)
            self.assertNotIn('href="../', page)
            self.assertIn("which-gguf-device.pyz", script)

    def test_viewer_accepts_the_same_example_and_standardized_layer_fields(self):
        script, page = device_site.render()
        self.assertIn('"metal":{"schema":"which-gguf-device/1"', script)
        self.assertEqual(script.count('"n_cpu_moe":'), 41)
        self.assertIn(script, page)
        self.assertIn("--n-cpu-moe", page)
        self.assertIn("chooseExperts", page)
        self.assertNotIn("/resolve/main/index.html?download=true", page)


if __name__ == "__main__":
    unittest.main()
