import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("FLASK_SECRET_KEY", "projects-ui-transfer-test-secret")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-chat-projects-ui-transfer-tests.db")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("RUN_SCHEMA_MIGRATIONS", "0")
os.environ.setdefault("VERBOSE_DEBUG_LOGS", "0")

import app as target


class ProjectsUiAndTransferRegressionTests(unittest.TestCase):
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
            u = target.User(username="transfer-proj-user", is_setup_completed=True)
            u.set_password("pw")
            target.db.session.add(u)
            target.db.session.commit()
            self.uid = u.id

    def test_web_templates_and_js_contracts(self):
        root = Path(target.app.root_path)
        sidebar = (root / "templates" / "chat" / "sidebar.html").read_text(encoding="utf-8")
        self.assertIn("project-list", sidebar)
        self.assertLess(sidebar.index("project-list"), sidebar.index("skill-list"))

        stage = (root / "templates" / "chat" / "main_stage.html").read_text(encoding="utf-8")
        self.assertNotIn('id="project-view"', stage)
        self.assertIn("project-chat-banner", stage)

        overlay = (root / "templates" / "chat" / "overlay_project.html").read_text(encoding="utf-8")
        self.assertIn('id="project-view"', overlay)
        self.assertIn("app-modal-overlay", overlay)
        self.assertIn("app-modal-panel--xl", overlay)
        self.assertIn("project-view-vision-toggle", overlay)
        self.assertIn("project-view-vision-model", overlay)
        self.assertIn("project-view-add-chat-btn", overlay)
        self.assertIn("project-modal", overlay)
        self.assertIn("project-use-vision-toggle", overlay)
        self.assertIn("project-vision-model-select", overlay)
        self.assertIn("move-thread-project-modal", overlay)
        self.assertIn("add-project-chat-modal", overlay)
        self.assertIn("add-project-chat-search", overlay)
        self.assertIn("add-project-chat-list", overlay)
        self.assertIn("clear-add-project-chat-selection-btn", overlay)
        self.assertIn("confirm-add-project-chat-btn", overlay)

        dialogs = (root / "templates" / "chat" / "overlay_dialogs.html").read_text(encoding="utf-8")
        self.assertIn('id="thread-rename-modal"', dialogs)
        self.assertIn('style="z-index:200;"', dialogs)

        settings_tpl = (root / "templates" / "chat" / "overlay_settings.html").read_text(encoding="utf-8")
        self.assertIn('id="set-branch-include-project"', settings_tpl)

        js_threads = (root / "static" / "js" / "chat_core_parts" / "chat_core.part27_updatethreadhighlighting.js").read_text(encoding="utf-8")
        self.assertNotIn("project_scope=unassigned", js_threads)
        # Silent reload (e.g. when generation finishes/stops) must not close an open project modal or clobber its URL/context.
        self.assertIn("if (!silent && typeof window.hideProjectViewForChat === 'function')", js_threads)
        self.assertIn("projectViewOpenDuringSilent", js_threads)
        self.assertIn("if (!silent && window.closeHistoryModal) window.closeHistoryModal();", js_threads)
        self.assertIn("const canUpdateHistory = !silent || location.pathname === '/' || location.pathname.startsWith('/c/');", js_threads)

        js_proceed = (root / "static" / "js" / "chat_core_parts" / "chat_core.part26_proceed.js").read_text(encoding="utf-8")
        self.assertIn("if ((location.pathname === '/' || location.pathname.startsWith('/c/')) && location.pathname !== targetChatPath)", js_proceed)

        thread_modal = (root / "templates" / "chat" / "overlay_thread.html").read_text(encoding="utf-8")
        self.assertIn("thread-include-project-instruction", thread_modal)
        self.assertIn("thread-project-select", thread_modal)

        js_projects = (root / "static" / "js" / "chat_core_parts" / "chat_core.part33_projects.js").read_text(encoding="utf-8")
        js_add_chat = (root / "static" / "js" / "chat_core_parts" / "chat_core.part34_projects_add_chat.js").read_text(encoding="utf-8")
        self.assertIn("loadProjects", js_projects)
        self.assertIn("openProjectView", js_projects)
        self.assertIn("window.isProjectViewOpen", js_projects)
        self.assertIn("use_vision_for_images", js_projects)
        self.assertIn("renderProjectThreadsSkeleton", js_projects)
        self.assertIn("showProjectViewAnimated", js_projects)
        self.assertIn("hideProjectViewAnimated", js_projects)
        self.assertIn("openAddProjectChatModal", js_add_chat)
        self.assertIn("formatAddChatDateGroup", js_add_chat)
        self.assertIn("exclude_project_id", js_add_chat)
        self.assertIn("updated_desc", js_add_chat)
        self.assertIn('type="checkbox"', js_add_chat)
        self.assertIn("addChatSelectedIds", js_add_chat)

    def test_account_export_dedupe_and_mobile_sync_include_projects(self):
        self.assertIn("projects", target.ACCOUNT_IMPORT_CATEGORIES)

        with target.app.app_context():
            user = target.db.session.get(target.User, self.uid)
            rel_path = f"{self.uid}/shared.txt"
            user_dir = Path(self.tmpdir.name) / str(self.uid)
            user_dir.mkdir(parents=True, exist_ok=True)
            (user_dir / "shared.txt").write_text("data", encoding="utf-8")

            p1 = target.Project(
                user_id=self.uid,
                name="Exported Proj",
                description="desc",
                instruction="inst",
                use_vision_for_images=True,
                vision_model="gemini-3.6-flash",
            )
            target.db.session.add(p1)
            target.db.session.flush()
            pf = target.ProjectFile(project_id=p1.id, user_id=self.uid, rel_path=rel_path, display_name="shared.txt", note="memo")
            target.db.session.add(pf)
            t = target.Thread(
                user_id=self.uid,
                title="Proj Thread",
                project_id=p1.id,
                include_project_instruction=False,
            )
            target.db.session.add(t)
            target.db.session.commit()

            exported = target._account_export_projects(self.uid)
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["name"], "Exported Proj")
            self.assertTrue(exported[0]["use_vision_for_images"])
            self.assertEqual(exported[0]["vision_model"], "gemini-3.6-flash")
            self.assertEqual(exported[0]["files"][0]["rel_path"], rel_path)

            # Dedupe file reference collector protects ProjectFile.rel_path.
            refs = target._collect_referenced_file_paths(self.uid)
            self.assertIn(rel_path, refs)

            # Mobile sync thread row exposes project fields.
            row = target._sync_thread_row(t, None, project_map={p1.id: p1})
            self.assertEqual(row["project_id"], p1.uuid)
            self.assertEqual(row["project_name"], "Exported Proj")
            self.assertFalse(row["include_project_instruction"])

            # Feedback chat copy row serialization for project.
            proj_fb_row = target._feedback_chat_row(p1, "project")
            self.assertEqual(proj_fb_row["kind"], "project")
            self.assertEqual(proj_fb_row["name"], "Exported Proj")
            self.assertTrue(proj_fb_row["use_vision_for_images"])

    def test_branch_thread_project_membership_respects_user_setting(self):
        from unittest import mock

        client = target.app.test_client()
        with client.session_transaction() as sess:
            sess["_user_id"] = str(self.uid)
            sess["_fresh"] = True
            sess["csrf_token"] = "test-csrf-token"
        headers = {"X-CSRF-Token": "test-csrf-token"}

        with target.app.app_context():
            proj = target.Project(user_id=self.uid, name="Branch Proj")
            target.db.session.add(proj)
            target.db.session.flush()
            src = target.Thread(user_id=self.uid, public_id=target.generate_thread_public_id(), title="Src", project_id=proj.id)
            target.db.session.add(src)
            target.db.session.flush()
            msg = target.Message(thread_id=src.id, role="user", content="hello")
            target.db.session.add(msg)
            target.db.session.commit()
            src_pub = src.public_id
            msg_id = msg.id
            proj_id = proj.id

        # Default: branch_include_project is False -> branched thread is NOT in the project.
        with mock.patch.object(target.redis_conn, "get", return_value=None):
            res_off = client.post(
                f"/api/threads/{src_pub}/branch",
                json={"message_id": msg_id, "request_id": "req_branch_proj_off_123456"},
                headers=headers,
                base_url="https://localhost",
            )
        self.assertEqual(res_off.status_code, 201, res_off.get_data(as_text=True))
        off_pub = res_off.get_json()["id"]
        with target.app.app_context():
            off_th = target.Thread.query.filter_by(public_id=off_pub).first()
            self.assertIsNotNone(off_th)
            self.assertIsNone(off_th.project_id)

        # Enable branch_include_project via /api/settings -> branched thread IS in the project.
        upd = client.post(
            "/api/settings",
            json={"branch_include_project": True},
            headers=headers,
            base_url="https://localhost",
        )
        self.assertEqual(upd.status_code, 200)
        got = client.get("/api/settings", base_url="https://localhost").get_json()
        self.assertTrue(got["branch_include_project"])

        with mock.patch.object(target.redis_conn, "get", return_value=None):
            res_on = client.post(
                f"/api/threads/{src_pub}/branch",
                json={"message_id": msg_id, "request_id": "req_branch_proj_on_1234567"},
                headers=headers,
                base_url="https://localhost",
            )
        self.assertEqual(res_on.status_code, 201, res_on.get_data(as_text=True))
        on_pub = res_on.get_json()["id"]
        with target.app.app_context():
            on_th = target.Thread.query.filter_by(public_id=on_pub).first()
            self.assertIsNotNone(on_th)
            self.assertEqual(on_th.project_id, proj_id)


if __name__ == "__main__":
    unittest.main()
