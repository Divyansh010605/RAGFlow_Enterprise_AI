from fastapi.testclient import TestClient
from app.grounding import verify_claims
from app.main import app


def test_claim_grounding_supported_vs_unsupported():
    evidence = [
        {"filename": "policy.md", "text": "Enterprise audit logs are retained for 365 days and encrypted at rest."}
    ]
    supported = verify_claims("Enterprise audit logs are retained for 365 days.", evidence, enabled=True)
    assert supported["claims"]
    assert supported["claims"][0]["supported"] is True
    assert supported["abstained"] is False

    unsupported = verify_claims("Quantum teleportation operates at 99 GHz in the cafeteria.", evidence, enabled=True)
    assert unsupported["claims"]
    assert unsupported["claims"][0]["supported"] is False
    assert unsupported["abstained"] is True


def test_chat_api_exposes_claims_and_abstained_backward_compatibly():
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"name": "GroundUser", "email": "ground@example.com", "password": "password123"},
        )
        tok = reg.json()["access_token"]
        r = client.post(
            "/api/chat",
            json={"query": "What is the highest sales revenue?"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert "citations" in data
        assert "confidence" in data
        assert "workflow" in data
        assert "claims" in data
        assert "abstained" in data
        assert data["abstained"] is False
