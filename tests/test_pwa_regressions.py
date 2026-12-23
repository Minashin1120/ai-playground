import json
import struct
from pathlib import Path
import unittest


APP_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = APP_ROOT / "static" / "manifest.webmanifest"
PWA_INSTALL_PATH = APP_ROOT / "static" / "js" / "pwa_install.js"
PWA_DIR = APP_ROOT / "static" / "pwa"
ANDROID_ICON_PATH = APP_ROOT / "android" / "app" / "src" / "main" / "res" / "drawable" / "ic_playground.xml"


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a valid PNG"
    return struct.unpack(">II", data[16:24])


class PwaRegressionTests(unittest.TestCase):
    def test_manifest_locks_pwa_to_portrait_orientation(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        self.assertEqual(manifest.get("display"), "standalone")
        self.assertEqual(manifest.get("orientation"), "portrait-primary")

    def test_installed_pwa_reapplies_runtime_orientation_lock(self):
        source = PWA_INSTALL_PATH.read_text(encoding="utf-8")

        self.assertIn("const lockPwaOrientation = async () =>", source)
        self.assertIn("if (!isStandalone()", source)
        self.assertIn("await orientation.lock('portrait-primary')", source)
        self.assertIn("document.addEventListener('visibilitychange'", source)
        self.assertIn("window.addEventListener('pageshow', lockPwaOrientation)", source)

    def test_web_logo_and_pwa_icons_match_android_app_icon(self):
        android_icon = ANDROID_ICON_PATH.read_text(encoding="utf-8")
        logo_svg = (PWA_DIR / "logo.svg").read_text(encoding="utf-8")

        for token in (
            "#5356D8",
            "M25,27h58v43h-34l-16,13v-13h-8z",
            "M54,32l4,12l12,4l-12,4l-4,12l-4,-12l-12,-4l12,-4z",
        ):
            self.assertIn(token, android_icon)
            self.assertIn(token, logo_svg)

        expected_pngs = {
            "favicon-32.png": (32, 32),
            "apple-touch-icon.png": (180, 180),
            "icon-192.png": (192, 192),
            "icon-512.png": (512, 512),
            "icon-512-maskable.png": (512, 512),
        }
        for filename, dims in expected_pngs.items():
            with self.subTest(filename=filename):
                self.assertEqual(_png_dimensions(PWA_DIR / filename), dims)

        ico_bytes = (PWA_DIR / "favicon.ico").read_bytes()
        reserved, ico_type, count = struct.unpack("<HHH", ico_bytes[:6])
        self.assertEqual((reserved, ico_type), (0, 1))
        self.assertGreaterEqual(count, 3)

    def test_favicon_and_logo_referenced_across_web_pages(self):
        pwa_meta = (APP_ROOT / "templates" / "pwa_meta.html").read_text(encoding="utf-8")
        self.assertIn("pwa/favicon.ico", pwa_meta)
        self.assertIn("pwa/logo.svg", pwa_meta)
        self.assertIn("pwa/favicon-32.png", pwa_meta)
        self.assertIn("pwa/icon-192.png", pwa_meta)
        self.assertIn("pwa/icon-512.png", pwa_meta)
        self.assertIn("pwa/apple-touch-icon.png", pwa_meta)

        routes_pages = (APP_ROOT / "server" / "routes_pages.py").read_text(encoding="utf-8")
        self.assertIn("'favicon.ico'", routes_pages)
        self.assertIn("mimetype='image/x-icon'", routes_pages)

        offline = (APP_ROOT / "static" / "offline.html").read_text(encoding="utf-8")
        self.assertIn("/static/pwa/logo.svg", offline)
        self.assertIn("#5356D8", offline)

        for name in (
            "landing.html",
            "help.html",
            "login.html",
            "signup.html",
            "verify_2fa.html",
            "setup.html",
            "android_connect.html",
        ):
            with self.subTest(template=name):
                content = (APP_ROOT / "templates" / name).read_text(encoding="utf-8")
                self.assertIn("pwa/logo.svg", content)

        android_connect = (APP_ROOT / "templates" / "android_connect.html").read_text(encoding="utf-8")
        self.assertNotIn(">✦<", android_connect)
        self.assertIn("pwa/favicon.ico", android_connect)

        landing_demo = (APP_ROOT / "static" / "js" / "landing_demo.js").read_text(encoding="utf-8")
        self.assertIn("M25,27h58v43h-34l-16,13v-13h-8z", landing_demo)
        self.assertIn("#5356D8", landing_demo)


if __name__ == "__main__":
    unittest.main()
