import os
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("FLASK_SECRET_KEY", "thread-search-test-secret")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-chat-thread-search-tests.db")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("RUN_SCHEMA_MIGRATIONS", "0")
os.environ.setdefault("VERBOSE_DEBUG_LOGS", "0")

import app as target


class ThreadContentSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.orig_upload_folder = target.app.config.get("UPLOAD_FOLDER")
        target.app.config.update(
            TESTING=True,
            MAINTENANCE_MODE=False,
            TRUSTED_HOSTS=["localhost"],
            UPLOAD_FOLDER=self.tmpdir.name,
        )
        self.addCleanup(lambda: target.app.config.update(UPLOAD_FOLDER=self.orig_upload_folder))
        target._ensure_temp_chat_monitor_running = lambda: None
        patcher = mock.patch.object(target, "_bot_turnstile_active", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

        with target.app.app_context():
            target.db.session.remove()
            target.db.drop_all()
            target.db.create_all()
            target.ensure_project_schema()
            enc = target.User(username="search-e2ee", is_setup_completed=True, enable_e2ee=True)
            enc.set_password("pw-e2ee")
            plain = target.User(username="search-plain", is_setup_completed=True, enable_e2ee=False)
            plain.set_password("pw-plain")
            target.db.session.add_all([enc, plain])
            target.db.session.commit()
            self.enc_id = enc.id
            self.plain_id = plain.id

    def _client_for(self, user_id):
        client = target.app.test_client()
        with client.session_transaction() as sess:
            sess["_user_id"] = str(user_id)
            sess["_fresh"] = True
            sess["csrf_token"] = "test-csrf"
        return client

    def _headers(self):
        return {"X-CSRF-Token": "test-csrf"}

    def _add_thread(self, user_id, public_id, title, body, encrypted, project_id=None):
        with target.app.app_context():
            thread = target.Thread(
                user_id=user_id,
                public_id=public_id,
                title=title,
                project_id=project_id,
            )
            target.db.session.add(thread)
            target.db.session.flush()
            target.db.session.add(target.Message(
                thread_id=thread.id,
                role="user",
                content=target.encrypt_val(body) if encrypted else body,
                is_encrypted=encrypted,
            ))
            target.db.session.commit()
            return thread.public_id

    def test_e2ee_content_search_matches_encrypted_message(self):
        client = self._client_for(self.enc_id)
        tid = self._add_thread(
            self.enc_id, "t-search-e2ee", "無関係なタイトル",
            "本文だけにある秘密キーワード", encrypted=True,
        )

        found = client.get("/api/threads?q=秘密キーワード", base_url="https://localhost")
        self.assertEqual(found.status_code, 200)
        self.assertIn(tid, [item["id"] for item in found.get_json()["threads"]])

        by_title = client.get("/api/threads?q=無関係", base_url="https://localhost")
        self.assertIn(tid, [item["id"] for item in by_title.get_json()["threads"]])

        missing = client.get("/api/threads?q=存在しない検索語", base_url="https://localhost")
        self.assertNotIn(tid, [item["id"] for item in missing.get_json()["threads"]])

    def test_plaintext_content_search_still_works(self):
        client = self._client_for(self.plain_id)
        tid = self._add_thread(
            self.plain_id, "t-search-plain", "タイトルのみ",
            "平文の本文キーワード", encrypted=False,
        )
        found = client.get("/api/threads?q=平文の本文キーワード", base_url="https://localhost")
        self.assertEqual(found.status_code, 200)
        self.assertIn(tid, [item["id"] for item in found.get_json()["threads"]])

    def test_project_content_search_matches_encrypted_message(self):
        client = self._client_for(self.enc_id)
        created = client.post(
            "/api/projects",
            json={"name": "Search Project"},
            headers=self._headers(),
            base_url="https://localhost",
        )
        self.assertEqual(created.status_code, 201)
        project_uuid = created.get_json()["uuid"]
        with target.app.app_context():
            project = target.Project.query.filter_by(uuid=project_uuid).first()
            project_id = project.id
        tid = self._add_thread(
            self.enc_id, "t-search-project", "プロジェクトのタイトル",
            "プロジェクト本文のキーワード", encrypted=True, project_id=project_id,
        )
        found = client.get(
            f"/api/projects/{project_uuid}/threads?q=プロジェクト本文",
            base_url="https://localhost",
        )
        self.assertEqual(found.status_code, 200)
        self.assertIn(tid, [item["id"] for item in found.get_json()["threads"]])

    def test_library_threads_are_not_content_search_results(self):
        client = self._client_for(self.enc_id)
        tid = self._add_thread(
            self.enc_id, "t-search-library", "[LIBRARY] 保存済み",
            "ライブラリ本文のキーワード", encrypted=True,
        )
        found = client.get("/api/threads?q=ライブラリ本文", base_url="https://localhost")
        self.assertNotIn(tid, [item["id"] for item in found.get_json()["threads"]])

    def test_search_returns_429_when_slot_is_unavailable(self):
        client = self._client_for(self.enc_id)
        with mock.patch.object(target, "_acquire_thread_search_slot", return_value=None):
            response = client.get("/api/threads?q=anything", base_url="https://localhost")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers.get("Retry-After"), "2")

    def test_search_slot_serializes_and_waits(self):
        # Force the process-local fallback so the test never depends on a live Redis.
        with mock.patch.object(target.redis_conn, "set", side_effect=ConnectionError("no redis")):
            first = target._acquire_thread_search_slot(wait_seconds=0)
            self.assertIsNotNone(first)
            try:
                self.assertIsNone(target._acquire_thread_search_slot(wait_seconds=0))
                result = {}

                def waiter():
                    result["slot"] = target._acquire_thread_search_slot(wait_seconds=2)

                worker = threading.Thread(target=waiter)
                worker.start()
                time.sleep(0.15)
                target._release_thread_search_slot(first)
                worker.join(3)
                self.assertIsNotNone(result.get("slot"))
                target._release_thread_search_slot(result["slot"])
            finally:
                target._release_thread_search_slot(first)

    def test_search_term_is_not_written_to_logs(self):
        client = self._client_for(self.enc_id)
        self._add_thread(
            self.enc_id, "t-search-log", "タイトル",
            "ログに出してはいけない検索語", encrypted=True,
        )
        with mock.patch.object(target, "log_force") as log:
            response = client.get("/api/threads?q=ログに出してはいけない検索語", base_url="https://localhost")
        self.assertEqual(response.status_code, 200)
        logged = " ".join(str(call.args[0]) for call in log.call_args_list if call.args)
        self.assertNotIn("ログに出してはいけない検索語", logged)


if __name__ == "__main__":
    unittest.main()
