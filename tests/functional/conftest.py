"""Fixtures shared by the functional tests."""
import pytest


@pytest.fixture(scope="module")
def service(pipeline_artifacts):
    """The real FastAPI app with the small trained models, one per module
    (the function-scoped api_client reloads the models for every test)."""
    from fastapi.testclient import TestClient
    import api.main as api
    mp = pytest.MonkeyPatch()
    mp.setattr(api, "PROC_DIR", pipeline_artifacts.proc_dir)
    mp.setattr(api, "MODEL_DIR", pipeline_artifacts.model_dir)
    with TestClient(api.app) as client:
        yield client
    mp.undo()
