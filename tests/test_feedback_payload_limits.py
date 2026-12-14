"""Request size limits for feedback submission, replies, reply images, and device chat files."""
import io
import json
import tempfile
import unittest
from unittest import mock

PNG_HEAD = b'\x89PNG\r\n\x1a\n'


class FeedbackPayloadLimitTests(unittest.TestCase):
    def setUp(self):
        import app as target
        self.target = target
        target.app.config.update(TESTING=True, MAINTENANCE_MODE=False, TRUSTED_HOSTS=['localhost'])
        target._ensure_temp_chat_monitor_running = lambda: None
        directory = tempfile.TemporaryDirectory(prefix='feedback-limits-')
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        with target.app.app_context():
            target.db.session.remove()
            target.db.drop_all()
            target.db.create_all()
            user = target.User(username='feedback-limit-user', is_setup_completed=True)
            user.set_password('test-password')
            target.db.session.add(user)
            target.db.session.commit()
            self.user_id = user.id
            thread = target.Thread(user_id=user.id, title='test')
            target.db.session.add(thread)
            target.db.session.commit()
            self.thread_id = str(thread.id)
        for patcher in [
            mock.patch.object(target, '_bot_turnstile_active', return_value=False),
            mock.patch.object(target, 'rate_limit', return_value=True),
            mock.patch.object(target, '_FEEDBACK_CHAT_MIN_FREE_BYTES', 0),
            mock.patch.dict(target.app.config, FEEDBACK_DIR=self.root),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _client(self):
        client = self.target.app.test_client()
        with client.session_transaction() as session:
            session['_user_id'] = str(self.user_id)
            session['_fresh'] = True
            session['csrf_token'] = 'csrf-test-token'
        return client

    def _headers(self):
        return {'X-CSRF-Token': 'csrf-test-token'}

    def test_feedback_and_reply_accept_payloads_over_4mb(self):
        client = self._client()
        big_padding = 'x' * (5 * 1024 * 1024)
        payload = {
            'title': 'large payload',
            'message': 'feedback over 4mb',
            'chat_copy': {'client': 'android', 'thread_id': self.thread_id, 'thread': {'padding': big_padding}},
        }
        res = client.post(
            '/api/feedback',
            data=json.dumps(payload),
            content_type='application/json',
            headers=self._headers(),
            base_url='https://localhost',
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        public_id = body['public_id']
        self.assertTrue(body.get('chat_copy_saved'))

        reply_payload = {
            'message': 'reply over 4mb',
            'chat_copy': {'client': 'android', 'thread_id': self.thread_id, 'thread': {'padding': big_padding}},
        }
        reply_res = client.post(
            f'/api/feedback/{public_id}/replies',
            data=json.dumps(reply_payload),
            content_type='application/json',
            headers=self._headers(),
            base_url='https://localhost',
        )
        self.assertEqual(reply_res.status_code, 200)
        reply_body = reply_res.get_json()
        reply_id = reply_body['reply_id']

        img_bytes = PNG_HEAD + b'\x00' * (3 * 1024 * 1024)
        img_res = client.post(
            f'/api/feedback/{public_id}/replies/{reply_id}/images',
            data={'images': [(io.BytesIO(img_bytes), 'a.png'), (io.BytesIO(img_bytes), 'b.png')]},
            content_type='multipart/form-data',
            headers=self._headers(),
            base_url='https://localhost',
        )
        self.assertEqual(img_res.status_code, 200)

        chat_file_res = client.post(
            f'/api/feedback/{public_id}/chat_files',
            data={'ref': 'local:1', 'file': (io.BytesIO(b'\x00' * (5 * 1024 * 1024)), 'clip.bin')},
            content_type='multipart/form-data',
            headers=self._headers(),
            base_url='https://localhost',
        )
        self.assertEqual(chat_file_res.status_code, 200)
        self.assertTrue(chat_file_res.get_json().get('saved'))

    def test_unrelated_endpoint_keeps_4mb_default_limit(self):
        client = self._client()
        big_json = json.dumps({'padding': 'x' * (5 * 1024 * 1024)})
        res = client.post(
            '/api/settings',
            data=big_json,
            content_type='application/json',
            headers=self._headers(),
            base_url='https://localhost',
        )
        self.assertEqual(res.status_code, 413)
