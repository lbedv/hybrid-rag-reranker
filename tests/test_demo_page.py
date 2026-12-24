from fastapi.testclient import TestClient

from app.main import app


def test_demo_page_is_served_and_renders_dynamic_values_as_text():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<textarea id="question"' in response.text
    assert 'fetch("/api/v1/rag/chat"' in response.text
    assert "answer.textContent = data.answer" in response.text
    assert "element.textContent = value" in response.text
    assert ".innerHTML" not in response.text
