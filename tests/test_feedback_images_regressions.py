"""Images attached to a feedback (server/feedback_images.py)."""
import io
import json
import os
import tempfile
import unittest
from unittest import mock

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
JPG = b'\xff\xd8\xff\xe0' + b'\x00' * 32
WEBP = b'RIFF\x00\x00\x00\x00WEBPVP8 ' + b'\x00' * 16
GIF = b'GIF89a' + b'\x00' * 16


class FeedbackImagesTests(unittest.TestCase):
    def setUp(self):
        import app as target
        self.target = target
        target.app.config.update(TESTING=True, MAINTENANCE_MODE=False, TRUSTED_HOSTS=['localhost'])
        target._ensure_temp_chat_monitor_running = lambda: None
        directory = tempfile.TemporaryDirectory(prefix='feedback-images-')
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        with target.app.app_context():
            target.db.session.remove()
            target.db.drop_all()
            target.db.create_all()
            for name in ('feedback-image-a', 'feedback-image-b'):
                user = target.User(username=name, is_setup_completed=True)
                user.set_password('test-password')
                target.db.session.add(user)
            target.db.session.commit()
            self.user_ids = [u.id for u in target.User.query.order_by(target.User.id).all()]
        for patcher in [
            mock.patch.object(target, '_bot_turnstile_active', return_value=False),
            mock.patch.object(target, 'rate_limit', return_value=True),
            mock.patch.dict(target.app.config, FEEDBACK_DIR=self.root),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def client(self, user_id):
        client = self.target.app.test_client()
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
            sess['csrf_token'] = 'csrf-test-token'
        return client

    def send(self, client):
        res = client.post('/api/feedback', json={'title': 't', 'message': 'm'},
                          headers={'X-CSRF-Token': 'csrf-test-token'}, base_url='https://localhost')
        self.assertEqual(res.status_code, 200)
        return res.get_json()['public_id']

    def upload(self, client, public_id, files):
        data = {'images': [(io.BytesIO(body), name) for name, body in files]}
        return client.post(f'/api/feedback/{public_id}/images', data=data, content_type='multipart/form-data',
                           headers={'X-CSRF-Token': 'csrf-test-token'}, base_url='https://localhost')

    def test_images_are_saved_next_to_the_feedback_and_listed(self):
        client = self.client(self.user_ids[0])
        public_id = self.send(client)
        res = self.upload(client, public_id, [('a.png', PNG), ('b.jpg', JPG)])
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {'saved': 2, 'images': 2})
        res = self.upload(client, public_id, [('c.webp', WEBP)])
        self.assertEqual(res.get_json(), {'saved': 1, 'images': 3})
        folder = os.path.join(self.root, public_id, 'images')
        self.assertEqual(sorted(os.listdir(folder)), ['01.png', '02.jpg', '03.webp'])
        with open(os.path.join(folder, '01.png'), 'rb') as handle:
            self.assertEqual(handle.read(), PNG)
        with open(os.path.join(self.root, public_id, 'feedback.json'), encoding='utf-8') as handle:
            info = json.load(handle)
        self.assertEqual([item['file'] for item in info['images']], ['01.png', '02.jpg', '03.webp'])
        listed = client.get('/api/feedback', base_url='https://localhost').get_json()['items'][0]
        self.assertEqual(listed['image_count'], 3)
        self.assertEqual(listed['images'], ['01.png', '02.jpg', '03.webp'])
        self.assertIsNone(listed['image_dir'])

    def test_download_feedback_and_reply_images_enforces_access(self):
        client = self.client(self.user_ids[0])
        other = self.client(self.user_ids[1])
        public_id = self.send(client)
        self.assertEqual(self.upload(client, public_id, [('a.png', PNG)]).status_code, 200)
        reply_res = client.post(
            f'/api/feedback/{public_id}/replies',
            json={'message': 'follow up'},
            headers={'X-CSRF-Token': 'csrf-test-token'},
            base_url='https://localhost',
        )
        self.assertEqual(reply_res.status_code, 200)
        reply_id = reply_res.get_json()['reply_id']
        reply_upload = client.post(
            f'/api/feedback/{public_id}/replies/{reply_id}/images',
            data={'images': [(io.BytesIO(JPG), 'r.jpg')]},
            content_type='multipart/form-data',
            headers={'X-CSRF-Token': 'csrf-test-token'},
            base_url='https://localhost',
        )
        self.assertEqual(reply_upload.status_code, 200)

        listed = client.get('/api/feedback', base_url='https://localhost').get_json()['items'][0]
        self.assertEqual(listed['images'], ['01.png'])
        self.assertEqual(listed['replies'][0]['images'], ['01.jpg'])

        # Sender can download both feedback and reply images.
        r1 = client.get(f'/api/feedback/{public_id}/images/01.png', base_url='https://localhost')
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.data, PNG)
        self.assertEqual(r1.mimetype, 'image/png')
        self.assertEqual(r1.headers.get('X-Content-Type-Options'), 'nosniff')

        r2 = client.get(f'/api/feedback/{public_id}/replies/{reply_id}/images/01.jpg', base_url='https://localhost')
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.data, JPG)
        self.assertEqual(r2.mimetype, 'image/jpeg')

        # Invalid filename is rejected.
        self.assertEqual(client.get(f'/api/feedback/{public_id}/images/feedback.json', base_url='https://localhost').status_code, 404)

        # Other non-admin user cannot download either image.
        self.assertEqual(other.get(f'/api/feedback/{public_id}/images/01.png', base_url='https://localhost').status_code, 404)
        self.assertEqual(other.get(f'/api/feedback/{public_id}/replies/{reply_id}/images/01.jpg', base_url='https://localhost').status_code, 404)

        # Administrator can download both images.
        with self.target.app.app_context():
            admin_user = self.target.db.session.get(self.target.User, self.user_ids[1])
            admin_user.is_admin = True
            self.target.db.session.commit()
        self.assertEqual(other.get(f'/api/feedback/{public_id}/images/01.png', base_url='https://localhost').status_code, 200)
        self.assertEqual(other.get(f'/api/feedback/{public_id}/replies/{reply_id}/images/01.jpg', base_url='https://localhost').status_code, 200)

    def test_rejects_other_types_large_files_too_many_and_other_users(self):
        client = self.client(self.user_ids[0])
        public_id = self.send(client)
        # The header decides: a name or declared type of an image does not make a text file one.
        self.assertEqual(self.upload(client, public_id, [('fake.png', b'<svg></svg>')]).status_code, 415)
        with mock.patch.object(self.target, '_FEEDBACK_IMAGE_MAX_BYTES', 64):
            self.assertEqual(self.upload(client, public_id, [('big.png', PNG + b'\x00' * 64)]).status_code, 413)
        self.assertEqual(self.upload(client, public_id, [('1.png', PNG), ('2.png', PNG), ('3.gif', GIF), ('4.png', PNG)]).status_code, 200)
        self.assertEqual(self.upload(client, public_id, [('5.png', PNG)]).status_code, 400)
        self.assertEqual(len(os.listdir(os.path.join(self.root, public_id, 'images'))), 4)
        other = self.client(self.user_ids[1])
        self.assertEqual(self.upload(other, public_id, [('x.png', PNG)]).status_code, 404)

    def test_admin_can_attach_any_file_and_non_image_downloads_as_attachment(self):
        with self.target.app.app_context():
            admin_user = self.target.db.session.get(self.target.User, self.user_ids[0])
            admin_user.is_admin = True
            self.target.db.session.commit()
        admin = self.client(self.user_ids[0])
        other = self.client(self.user_ids[1])
        public_id = self.send(admin)
        log_data = b'crash log line 1\ncrash log line 2\n'
        html_data = b'<script>alert(1)</script>'
        res = self.upload(admin, public_id, [('crash.log', log_data), ('fake.png', html_data), ('a.png', PNG)])
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {'saved': 3, 'images': 3})
        folder = os.path.join(self.root, public_id, 'images')
        self.assertEqual(sorted(os.listdir(folder)), ['01.log', '02.bin', '03.png'])

        r_log = admin.get(f'/api/feedback/{public_id}/images/01.log', base_url='https://localhost')
        self.assertEqual(r_log.status_code, 200)
        self.assertEqual(r_log.data, log_data)
        self.assertEqual(r_log.mimetype, 'application/octet-stream')
        self.assertIn('attachment', r_log.headers.get('Content-Disposition', ''))
        self.assertEqual(r_log.headers.get('X-Content-Type-Options'), 'nosniff')

        r_bin = admin.get(f'/api/feedback/{public_id}/images/02.bin', base_url='https://localhost')
        self.assertEqual(r_bin.status_code, 200)
        self.assertEqual(r_bin.mimetype, 'application/octet-stream')
        self.assertIn('attachment', r_bin.headers.get('Content-Disposition', ''))

        r_png = admin.get(f'/api/feedback/{public_id}/images/03.png', base_url='https://localhost')
        self.assertEqual(r_png.status_code, 200)
        self.assertEqual(r_png.mimetype, 'image/png')

        # Non-admin other user still cannot download admin's attachments.
        self.assertEqual(other.get(f'/api/feedback/{public_id}/images/01.log', base_url='https://localhost').status_code, 404)

    def test_admin_chunked_upload_and_non_admin_forbidden(self):
        with self.target.app.app_context():
            admin_user = self.target.db.session.get(self.target.User, self.user_ids[0])
            admin_user.is_admin = True
            self.target.db.session.commit()
        admin = self.client(self.user_ids[0])
        non_admin = self.client(self.user_ids[1])
        public_id = self.send(admin)
        non_admin_fb = self.send(non_admin)

        # Non-admin cannot use chunked upload even on their own feedback.
        self.assertEqual(
            non_admin.post(
                f'/api/feedback/{non_admin_fb}/images/chunk/init',
                json={'filename': 'a.log', 'size': 10},
                headers={'X-CSRF-Token': 'csrf-test-token'},
                base_url='https://localhost',
            ).status_code,
            403,
        )

        payload = b'0123456789ABCDEF' * 10
        with mock.patch.object(self.target, '_FEEDBACK_CHUNK_SIZE_BYTES', 64):
            init_res = admin.post(
                f'/api/feedback/{public_id}/images/chunk/init',
                json={'filename': 'report.log', 'size': len(payload)},
                headers={'X-CSRF-Token': 'csrf-test-token'},
                base_url='https://localhost',
            )
            self.assertEqual(init_res.status_code, 200)
            init_data = init_res.get_json()
            upload_id = init_data['upload_id']
            self.assertEqual(init_data['chunk_size'], 64)
            self.assertEqual(init_data['total_chunks'], 3)

            # Upload out of order and send one duplicate chunk.
            for idx in (2, 0, 0, 1):
                start = idx * 64
                chunk = payload[start:start + 64]
                chunk_res = admin.post(
                    f'/api/feedback/{public_id}/images/chunk',
                    data={'upload_id': upload_id, 'index': str(idx), 'chunk': (io.BytesIO(chunk), 'chunk')},
                    content_type='multipart/form-data',
                    headers={'X-CSRF-Token': 'csrf-test-token'},
                    base_url='https://localhost',
                )
                self.assertEqual(chunk_res.status_code, 200)

            done_res = admin.post(
                f'/api/feedback/{public_id}/images/chunk/complete',
                json={'upload_id': upload_id},
                headers={'X-CSRF-Token': 'csrf-test-token'},
                base_url='https://localhost',
            )
            self.assertEqual(done_res.status_code, 200)
            self.assertEqual(done_res.get_json()['file'], '01.log')

        folder = os.path.join(self.root, public_id, 'images')
        self.assertEqual(os.listdir(folder), ['01.log'])
        with open(os.path.join(folder, '01.log'), 'rb') as handle:
            self.assertEqual(handle.read(), payload)

        dl = admin.get(f'/api/feedback/{public_id}/images/01.log', base_url='https://localhost')
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.data, payload)
        self.assertEqual(dl.mimetype, 'application/octet-stream')
        self.assertIn('attachment', dl.headers.get('Content-Disposition', ''))

    def test_deleting_the_feedback_removes_the_images(self):
        client = self.client(self.user_ids[0])
        public_id = self.send(client)
        self.upload(client, public_id, [('a.png', PNG)])
        res = client.delete(f'/api/feedback/{public_id}', headers={'X-CSRF-Token': 'csrf-test-token'}, base_url='https://localhost')
        self.assertEqual(res.status_code, 200)
        self.assertFalse(os.path.exists(os.path.join(self.root, public_id)))


if __name__ == '__main__':
    unittest.main()
