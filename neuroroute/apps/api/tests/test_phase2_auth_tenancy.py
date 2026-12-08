"""Phase 2 Authentication, RBAC, API Keys, and Tenant Isolation tests."""
import sys
import unittest
from pathlib import Path

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app


class TestPhase2AuthAndTenancy(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(DATABASE_URL="sqlite:///:memory:", LOG_LEVEL="WARNING")
        self.app = create_app(settings)
        self.client = TestClient(self.app)

    def _register(self, email: str, name: str = "Test User", org: str = "Acme AI"):
        r = self.client.post(
            "/v1/auth/register",
            json={
                "email": email,
                "password": "StrongPassword123!",
                "full_name": name,
                "organization_name": org,
            },
        )
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()

    def test_register_login_refresh_rotation_and_logout(self) -> None:
        reg = self._register("alice@acme.ai", "Alice", "Acme")
        token = reg["access_token"]
        refresh1 = reg["refresh_token"]

        me = self.client.get("/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["user"]["email"], "alice@acme.ai")

        # Refresh rotates token and invalidates old refresh token
        ref = self.client.post("/v1/auth/refresh", json={"refresh_token": refresh1})
        self.assertEqual(ref.status_code, 200)
        refresh2 = ref.json()["refresh_token"]
        self.assertNotEqual(refresh1, refresh2)

        replay = self.client.post("/v1/auth/refresh", json={"refresh_token": refresh1})
        self.assertEqual(replay.status_code, 401)

        # Login works
        login = self.client.post(
            "/v1/auth/login",
            json={"email": "alice@acme.ai", "password": "StrongPassword123!"},
        )
        self.assertEqual(login.status_code, 200)

        # Logout succeeds
        out = self.client.post("/v1/auth/logout")
        self.assertEqual(out.status_code, 200)

    def test_rbac_and_cross_tenant_isolation(self) -> None:
        alice = self._register("alice@acme.ai", "Alice", "Acme")
        bob = self._register("bob@beta.ai", "Bob", "Beta")

        alice_headers = {"Authorization": f"Bearer {alice['access_token']}"}
        bob_headers = {"Authorization": f"Bearer {bob['access_token']}"}

        alice_org = alice["default_organization"]["id"]
        alice_proj = alice["default_project"]["id"]

        # Bob cannot view Alice's org or project
        self.assertEqual(
            self.client.get(f"/v1/organizations/{alice_org}", headers=bob_headers).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(f"/v1/projects/{alice_proj}", headers=bob_headers).status_code,
            403,
        )

        # Alice invites Bob as viewer
        inv = self.client.post(
            f"/v1/organizations/{alice_org}/members",
            headers=alice_headers,
            json={"email": "bob@beta.ai", "role": "viewer"},
        )
        self.assertEqual(inv.status_code, 201)

        # Viewer can read project, but cannot create project or API key
        self.assertEqual(
            self.client.get(f"/v1/projects/{alice_proj}", headers=bob_headers).status_code,
            200,
        )
        self.assertEqual(
            self.client.post(
                "/v1/projects",
                headers=bob_headers,
                json={"organization_id": alice_org, "name": "Blocked"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/v1/api-keys",
                headers=bob_headers,
                json={"organization_id": alice_org, "project_id": alice_proj, "name": "BlockedKey"},
            ).status_code,
            403,
        )

    def test_api_key_lifecycle_show_once_rotate_revoke(self) -> None:
        alice = self._register("alice@acme.ai", "Alice", "Acme")
        headers = {"Authorization": f"Bearer {alice['access_token']}"}
        org_id = alice["default_organization"]["id"]
        proj_id = alice["default_project"]["id"]

        created = self.client.post(
            "/v1/api-keys",
            headers=headers,
            json={"organization_id": org_id, "project_id": proj_id, "name": "Prod Key"},
        )
        self.assertEqual(created.status_code, 201)
        data = created.json()
        self.assertTrue(data["secret_key"].startswith("nr_live_"))
        key_id = data["id"]

        # Listing never exposes secret_key
        listed = self.client.get(
            f"/v1/api-keys?organization_id={org_id}&project_id={proj_id}",
            headers=headers,
        )
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["total"], 1)
        self.assertNotIn("secret_key", listed.json()["items"][0])

        # Rotate key
        rotated = self.client.post(f"/v1/api-keys/{key_id}/rotate", headers=headers)
        self.assertEqual(rotated.status_code, 200)
        new_id = rotated.json()["id"]
        self.assertNotEqual(key_id, new_id)
        self.assertTrue(rotated.json()["secret_key"].startswith("nr_live_"))

        # Revoke new key
        revoked = self.client.delete(f"/v1/api-keys/{new_id}", headers=headers)
        self.assertEqual(revoked.status_code, 200)
        self.assertEqual(revoked.json()["status"], "revoked")


if __name__ == "__main__":
    unittest.main()
