"""Uploaded files from the user's device must accept every file type the
create_file tool can produce (text / markdown / code / PDF / Word / Excel).

V4.8.885 added the File tool: the model can create .md / .csv / .json / .xlsx /
.py / .js / .html ... files on the server.  But the upload endpoints still
rejected every extension outside the old media allowlist, so a user who
downloaded such a file could not upload it again from their device.  These
tests guard the allowlist + text-detection changes that close that gap.
"""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("FLASK_SECRET_KEY", "upload-file-types-test-secret")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-chat-upload-file-types-tests.db")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("RUN_SCHEMA_MIGRATIONS", "0")
os.environ.setdefault("VERBOSE_DEBUG_LOGS", "0")

import app as target


def _build_minimal_pptx_bytes(slides):
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, paragraphs in enumerate(slides, start=1):
            p_xml = "".join(
                f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                for text in paragraphs
            )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody>{p_xml}</p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml.encode("utf-8"))
    return buf.getvalue()


class UploadFileTypesRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target.app.config.update(TESTING=True, MAINTENANCE_MODE=False, TRUSTED_HOSTS=["localhost"])

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        target.app.config["UPLOAD_FOLDER"] = self.temp_dir.name
        self.rate_limit_patcher = mock.patch.object(target, "rate_limit", return_value=True)
        self.rate_limit_patcher.start()
        self.addCleanup(self.rate_limit_patcher.stop)
        self.turnstile_patcher = mock.patch.object(target, "_bot_turnstile_active", return_value=False)
        self.turnstile_patcher.start()
        self.addCleanup(self.turnstile_patcher.stop)
        with target.app.app_context():
            target.db.session.remove()
            target.db.engine.dispose()
            target.db.drop_all()
            target.db.create_all()
            user = target.User(
                username="uploader",
                is_setup_completed=True,
                enable_e2ee=False,
            )
            user.set_password("test-password")
            target.db.session.add(user)
            target.db.session.flush()
            self.user_id = user.id
            target.db.session.commit()

    def tearDown(self):
        with target.app.app_context():
            target.db.session.remove()
            target.db.engine.dispose()
        self.temp_dir.cleanup()

    def client_for(self):
        client = target.app.test_client()
        with client.session_transaction() as session:
            session["_user_id"] = str(self.user_id)
            session["_fresh"] = True
            session["csrf_token"] = "csrf-test-token"
        return client

    def test_upload_allowlist_covers_every_create_file_extension(self):
        """Every extension the File tool can create must be uploadable."""
        createable = (
            set(target._CREATE_FILE_TEXT_EXTS)
            | set(target._CREATE_FILE_CODE_EXTS)
            | set(target._CREATE_FILE_DOC_EXTS)
        )
        for ext in sorted(createable):
            with self.subTest(ext=ext):
                self.assertIn(
                    ext,
                    target._UPLOAD_ALLOWED_EXTENSIONS,
                    f"create_file extension {ext} is not uploadable",
                )

    def test_upload_accepts_created_document_types(self):
        """A user can upload .md / .json / .csv / .xlsx / .py / .html files."""
        samples = {
            "memo.md": b"# Title\n\nBody\n",
            "data.json": b'{"a": 1}\n',
            "data.csv": b"name,value\napple,3\n",
            "sheet.xlsx": b"\x50\x4b\x03\x04",  # ZIP container prefix
            "script.py": b"def f():\n    return 1\n",
            "page.html": b"<html><body>hi</body></html>\n",
        }
        client = self.client_for()
        for fname, content in samples.items():
            with self.subTest(filename=fname):
                resp = client.post(
                    "/upload",
                    data={"file": (io.BytesIO(content), fname)},
                    content_type="multipart/form-data",
                    headers={"X-CSRF-Token": "csrf-test-token"},
                )
                self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
                payload = resp.get_json()
                self.assertTrue(payload.get("filename"))
                saved = os.path.join(self.temp_dir.name, payload["filename"])
                self.assertTrue(os.path.exists(saved))

    def test_upload_init_accepts_created_document_types(self):
        """The chunked-upload init route must accept the same extensions."""
        client = self.client_for()
        for fname in ("memo.md", "data.json", "sheet.xlsx", "script.py"):
            with self.subTest(filename=fname):
                resp = client.post(
                    "/upload/init",
                    json={"filename": fname, "size": 10},
                    headers={"X-CSRF-Token": "csrf-test-token"},
                )
                self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
                self.assertIn("upload_id", resp.get_json())

    def test_text_like_detection_includes_create_file_types(self):
        """Markdown / JSON / YAML / CSV / code uploads count as readable text."""
        for fname in ("memo.md", "data.json", "conf.yaml", "data.csv", "app.py", "page.html", "notes.txt"):
            with self.subTest(filename=fname):
                ext = os.path.splitext(fname)[1].lower()
                self.assertIn(ext, target._TEXT_LIKE_UPLOAD_EXTS)

    def test_upload_accepts_non_ascii_filenames(self):
        """secure_filename() strips non-ASCII (e.g. Japanese) name parts, which
        previously removed the leading dot and produced an empty extension.
        The extension must be read from the original filename."""
        samples = {
            "売上データ.xlsx": b"\x50\x4b\x03\x04",  # ZIP container prefix
            "レポート.md": "# レポート\n\n本文\n".encode("utf-8"),
            "報告書.pdf": b"%PDF-1.4",
            "明細.csv": b"a,b\n1,2\n",
            "コード.py": b"def f():\n    return 1\n",
        }
        client = self.client_for()
        for fname, content in samples.items():
            with self.subTest(filename=fname):
                resp = client.post(
                    "/upload",
                    data={"file": (io.BytesIO(content), fname)},
                    content_type="multipart/form-data",
                    headers={"X-CSRF-Token": "csrf-test-token"},
                )
                self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
                payload = resp.get_json()
                self.assertTrue(payload.get("filename"))
                stored = payload["filename"].split("/", 1)[1]
                saved = os.path.join(self.temp_dir.name, payload["filename"])
                self.assertTrue(os.path.exists(saved))
                # The stored file must keep the real extension from the name.
                self.assertTrue(
                    stored.endswith(os.path.splitext(fname)[1]),
                    f"stored {stored!r} lost extension of {fname!r}",
                )

    def test_chunked_upload_keeps_non_ascii_extension(self):
        """The chunked upload (init → chunk → complete) must keep the original
        extension even when secure_filename() strips the non-ASCII name."""
        client = self.client_for()
        headers = {"X-CSRF-Token": "csrf-test-token"}
        content = b"name\tvalue\napple\t3\n" * 200
        init = client.post(
            "/upload/init",
            json={"filename": "売上データ.xlsx", "size": len(content)},
            headers=headers,
        )
        self.assertEqual(init.status_code, 200, init.get_data(as_text=True))
        upload_id = init.get_json()["upload_id"]
        chunk = client.post(
            "/upload/chunk",
            data={"upload_id": upload_id, "index": 0, "total": 1, "chunk": (io.BytesIO(content), "blob")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(chunk.status_code, 200, chunk.get_data(as_text=True))
        done = client.post(
            "/upload/complete",
            json={"upload_id": upload_id},
            headers=headers,
        )
        self.assertEqual(done.status_code, 200, done.get_data(as_text=True))
        stored = done.get_json()["filename"].split("/", 1)[1]
        self.assertTrue(stored.endswith(".xlsx"), f"stored {stored!r} lost .xlsx extension")
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir.name, done.get_json()["filename"])))

    def test_estimate_tokens_marks_new_text_files_as_countable(self):
        rel_path = f"{self.user_id}/memo.md"
        ud = os.path.join(self.temp_dir.name, str(self.user_id))
        os.makedirs(ud, mode=0o700)
        with open(os.path.join(ud, "memo.md"), "wb") as handle:
            handle.write(b"# Title\n\nBody text\n")
        result = target._estimate_attachment_prompt_tokens(rel_path, "gpt-4o")
        self.assertTrue(result.get("countable"))

    def test_files_route_forces_download_for_html_svg(self):
        """Uploadable HTML/SVG files must not render inline when served."""
        ud = os.path.join(self.temp_dir.name, str(self.user_id))
        os.makedirs(ud, mode=0o700)
        rel = f"{self.user_id}/page.html"
        with open(os.path.join(ud, "page.html"), "wb") as handle:
            handle.write(b"<html><body>hi</body></html>\n")
        client = self.client_for()
        resp = client.get(f"/files/{rel}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.mimetype, "application/octet-stream")
        self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))

    def test_files_route_forces_download_for_xml(self):
        """XML can run XHTML-namespaced scripts, so it must not render inline."""
        ud = os.path.join(self.temp_dir.name, str(self.user_id))
        os.makedirs(ud, mode=0o700)
        rel = f"{self.user_id}/data.xml"
        with open(os.path.join(ud, "data.xml"), "wb") as handle:
            handle.write(b'<?xml version="1.0"?><root/>\n')
        client = self.client_for()
        resp = client.get(f"/files/{rel}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.mimetype, "application/octet-stream")
        self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))

    def test_encrypted_file_suffix_range_returns_last_bytes(self):
        ud = os.path.join(self.temp_dir.name, str(self.user_id))
        os.makedirs(ud, mode=0o700)
        payload = bytes(range(200))
        with open(os.path.join(ud, "clip.mp4.enc"), "wb") as handle:
            handle.write(target.encrypt_bytes(payload))
        client = self.client_for()
        resp = client.get(f"/files/{self.user_id}/clip.mp4", headers={"Range": "bytes=-50"})
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.headers.get("Content-Range"), "bytes 150-199/200")
        self.assertEqual(resp.get_data(), payload[150:])
        resp = client.get(f"/files/{self.user_id}/clip.mp4", headers={"Range": "bytes=10-19"})
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp.get_data(), payload[10:20])

    def test_pptx_upload_init_and_text_extraction(self):
        """PPTX must be uploadable at all times and readable by chat/token/project helpers."""
        pptx_bytes = _build_minimal_pptx_bytes([
            ["Title Slide", "Subtitle"],
            ["Second Slide", "Bullet A"],
        ])
        client = self.client_for()
        headers = {"X-CSRF-Token": "csrf-test-token"}

        resp = client.post(
            "/upload",
            data={"file": (io.BytesIO(pptx_bytes), "企画書.pptx")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        rel_path = resp.get_json()["filename"]
        self.assertTrue(rel_path.endswith(".pptx"), rel_path)

        init_resp = client.post(
            "/upload/init",
            json={"filename": "slides.pptx", "size": len(pptx_bytes)},
            headers=headers,
        )
        self.assertEqual(init_resp.status_code, 200, init_resp.get_data(as_text=True))
        self.assertIn("upload_id", init_resp.get_json())

        extracted = target._extract_text_from_pptx(pptx_bytes)
        self.assertEqual(
            extracted,
            "[Slide 1]\nTitle Slide\nSubtitle\n\n[Slide 2]\nSecond Slide\nBullet A",
        )

        loaded, errors = target.background_load_attachments(
            [rel_path], {}, self.user_id, is_llm_model=True, is_mistral_ocr=False
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0]["is_pptx"])
        self.assertIn("[Slide 1]", loaded[0]["text"])

        ocr_loaded, ocr_errors = target.background_load_attachments(
            [rel_path], {}, self.user_id, is_llm_model=True, is_mistral_ocr=True
        )
        self.assertEqual(ocr_errors, [])
        self.assertIsNone(ocr_loaded[0]["text"])

        tok = target._estimate_attachment_prompt_tokens(rel_path, "gpt-4o")
        self.assertTrue(tok.get("countable"))

        proj_text, proj_kind = target._extract_project_file_text(
            rel_path,
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            pptx_bytes,
        )
        self.assertEqual(proj_kind, "pptx")
        self.assertIn("Second Slide", proj_text)

    def test_mhtml_upload_init_and_text_extraction(self):
        """MHTML/MHT must be uploadable and extracted cleanly without raw binary/base64 payloads."""
        import base64
        import quopri

        html_body = (
            "<!doctype html><html><head><title>Sample Page</title>"
            "<style>.secret{color:red}</style>"
            "<script>console.log('should_be_stripped')</script></head>"
            "<body><h1>こんにちは世界</h1>"
            "<noscript>noscript_should_be_stripped</noscript>"
            "<p>Visible paragraph text.</p>"
            "<img src='cid:img1'></body></html>"
        )
        qp_html = quopri.encodestring(html_body.encode("utf-8")).decode("ascii")
        b64_img = base64.b64encode(b"FAKE_PNG_BINARY_MARKER_123456").decode("ascii")
        mhtml_bytes = (
            "From: <Saved by Blink>\r\n"
            "Snapshot-Content-Location: https://example.com/article\r\n"
            "Subject: =?utf-8?B?" + base64.b64encode("テスト記事".encode("utf-8")).decode("ascii") + "?=\r\n"
            "Date: Sun, 20 Dec 2026 01:00:00 +0900\r\n"
            "MIME-Version: 1.0\r\n"
            "Content-Type: multipart/related; boundary=\"----=_NextPart_Test\"\r\n"
            "\r\n"
            "------=_NextPart_Test\r\n"
            "Content-Type: text/html; charset=\"utf-8\"\r\n"
            "Content-Transfer-Encoding: quoted-printable\r\n"
            "\r\n"
            f"{qp_html}\r\n"
            "------=_NextPart_Test\r\n"
            "Content-Type: image/png\r\n"
            "Content-Transfer-Encoding: base64\r\n"
            "Content-ID: <img1>\r\n"
            "\r\n"
            f"{b64_img}\r\n"
            "------=_NextPart_Test--\r\n"
        ).encode("utf-8")

        self.assertNotIn(".mhtml", target._TEXT_LIKE_UPLOAD_EXTS)
        self.assertNotIn(".mht", target._TEXT_LIKE_UPLOAD_EXTS)

        client = self.client_for()
        headers = {"X-CSRF-Token": "csrf-test-token"}

        resp = client.post(
            "/upload",
            data={"file": (io.BytesIO(mhtml_bytes), "保存ページ.mhtml")},
            content_type="multipart/form-data",
            headers=headers,
        )
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        rel_path = resp.get_json()["filename"]
        self.assertTrue(rel_path.endswith(".mhtml"), rel_path)

        init_resp = client.post(
            "/upload/init",
            json={"filename": "saved.mht", "size": len(mhtml_bytes)},
            headers=headers,
        )
        self.assertEqual(init_resp.status_code, 200, init_resp.get_data(as_text=True))
        self.assertIn("upload_id", init_resp.get_json())

        extracted = target._extract_text_from_mhtml(mhtml_bytes)
        self.assertIn("Title: テスト記事", extracted)
        self.assertIn("URL: https://example.com/article", extracted)
        self.assertIn("こんにちは世界", extracted)
        self.assertIn("Visible paragraph text.", extracted)
        self.assertNotIn("should_be_stripped", extracted)
        self.assertNotIn("noscript_should_be_stripped", extracted)
        self.assertNotIn(".secret", extracted)
        self.assertNotIn(b64_img, extracted)

        # Base64 HTML part + fallback to text/plain + max_chars truncation
        b64_html = base64.b64encode("<html><head><title>B64 Title</title></head><body><p>Base64 Body</p></body></html>".encode("utf-8")).decode("ascii")
        b64_mhtml = (
            "Content-Type: multipart/related; boundary=\"b64bound\"\r\n\r\n"
            "--b64bound\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Content-Transfer-Encoding: base64\r\n\r\n"
            f"{b64_html}\r\n"
            "--b64bound--\r\n"
        ).encode("utf-8")
        b64_extracted = target._extract_text_from_mhtml(b64_mhtml)
        self.assertIn("Title: B64 Title", b64_extracted)
        self.assertIn("Base64 Body", b64_extracted)
        self.assertEqual(len(target._extract_text_from_mhtml(b64_mhtml, max_chars=12)), 12)

        plain_mhtml = (
            "Content-Type: multipart/related; boundary=\"pbound\"\r\n\r\n"
            "--pbound\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n\r\n"
            "Plain fallback text\r\n"
            "--pbound--\r\n"
        ).encode("utf-8")
        self.assertIn("Plain fallback text", target._extract_text_from_mhtml(plain_mhtml))

        loaded, errors = target.background_load_attachments(
            [rel_path], {}, self.user_id, is_llm_model=True, is_mistral_ocr=False
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0]["is_mhtml"])
        self.assertFalse(loaded[0]["is_text"])
        self.assertEqual(loaded[0]["mime"], "multipart/related")
        self.assertIn("こんにちは世界", loaded[0]["text"])

        ocr_loaded, ocr_errors = target.background_load_attachments(
            [rel_path], {}, self.user_id, is_llm_model=True, is_mistral_ocr=True
        )
        self.assertEqual(ocr_errors, [])
        self.assertIsNone(ocr_loaded[0]["text"])

        tok = target._estimate_attachment_prompt_tokens(rel_path, "gpt-4o")
        self.assertTrue(tok.get("countable"))

        proj_text, proj_kind = target._extract_project_file_text(
            rel_path,
            "multipart/related",
            mhtml_bytes,
        )
        self.assertEqual(proj_kind, "mhtml")
        self.assertIn("Visible paragraph text.", proj_text)


if __name__ == "__main__":
    unittest.main()
