"""API + recommender tests, against the toy bundle (tests/toy_bundle.py). No DVC or MLflow server needed."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.serving.app import app
from src.serving.bundle import write_local
from src.serving.recommender import Recommender, _growth
from tests.toy_bundle import make_toy_bundle

ACCOUNTANT = ["Accounting", "TALLY", "gst", "tds", "Excel"]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return make_toy_bundle(tmp_path_factory.mktemp("bundle"))


@pytest.fixture(scope="module")
def client(bundle):
    mp = pytest.MonkeyPatch()
    mp.setenv("BUNDLE_DIR", str(bundle))
    for name in ("UPLOAD", "PREDICT", "SEARCH"):  # this module makes many requests; limits are tested in test_limits
        mp.setenv(f"RATE_{name}_PER_MIN", "10000")
        mp.setenv(f"RATE_{name}_TOTAL_PER_MIN", "10000")
    with TestClient(app) as c:  # `with` runs the startup (lifespan) that loads the bundle
        yield c
    mp.undo()


# ── API ──────────────────────────────────────────────────────────────────────


def test_health_reports_the_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["version"] == "toy" and body["algorithm"] == "logreg"


def test_predict_recommends_the_obvious_role_with_gap_and_path(client):
    r = client.post("/predict", json={"skills": ACCOUNTANT, "experience_years": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["skills_used"] == ["accounting", "tally", "gst", "tds", "excel"]  # normalised like training data
    recs = body["recommendations"]
    assert [x["rank"] for x in recs] == [1, 2, 3]
    assert recs[0]["role"] == "Accountant" and recs[0]["family"] == "Accounting & Finance"
    conf = [x["confidence"] for x in recs]
    assert conf == sorted(conf, reverse=True) and sum(conf) <= 1.0 + 1e-3  # rounded to 4 dp
    top = recs[0]
    assert 0 <= top["readiness"] <= 1
    assert set(top["have"]).isdisjoint(top["missing"])
    assert {s["skill"] for s in top["learning_path"]} == set(top["missing"])
    prio = [s["priority"] for s in top["learning_path"]]
    assert prio == sorted(prio, reverse=True)


def test_unknown_skills_are_reported_not_fatal(client):
    r = client.post("/predict", json={"skills": [*ACCOUNTANT, "underwater basket weaving"]})
    assert r.status_code == 200
    assert r.json()["unknown_skills"] == ["underwater basket weaving"]


def test_too_few_known_skills_is_rejected_with_suggestions(client):
    r = client.post("/predict", json={"skills": ["accounting", "tally", "tallly", "zzz"]})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["skills_used"] == ["accounting", "tally"]
    assert set(detail["unknown_skills"]) == {"tallly", "zzz"}
    assert "suggestions" in detail


@pytest.mark.parametrize(
    "payload",
    [
        {"skills": []},
        {"skills": ACCOUNTANT, "experience_years": -1},
        {"skills": ACCOUNTANT, "top_k": 11},
        {"skills": "accounting, tally"},
        {"experience_years": 2},
    ],
)
def test_invalid_requests_get_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_experience_is_optional_and_top_k_is_respected(client):
    r = client.post("/predict", json={"skills": ACCOUNTANT, "top_k": 2})
    assert r.status_code == 200
    assert len(r.json()["recommendations"]) == 2


def test_skill_search_puts_prefix_matches_first(client):
    r = client.get("/skills", params={"q": "ta"})
    assert r.status_code == 200
    matches = r.json()["matches"]
    assert matches[0] == "tally"
    assert all("ta" in m for m in matches)


def test_roles_lists_every_class(client):
    assert {r["role"] for r in client.get("/roles").json()} == {"Accountant", "Frontend Developer", "Staff Nurse"}


# ── recommender + bundle ─────────────────────────────────────────────────────


def test_readiness_is_weighted_share_of_core_skills(bundle):
    rec = Recommender(bundle)
    core = rec.roles["Accountant"]["core_skills"]
    score, have, missing = rec.readiness("Accountant", ["tally", "gst"])
    assert have == [s for s in core if s in ("tally", "gst")]
    assert score == pytest.approx((core["tally"] + core["gst"]) / sum(core.values()), abs=1e-4)
    assert set(have) | set(missing) == set(core)


def test_growth_is_a_clipped_ratio():
    assert _growth({"share_2019": 0.01, "share_2025": 0.02}) == pytest.approx(2.0)
    assert _growth({"share_2019": 0.01, "share_2025": 0.10}) == 2.0  # clipped
    assert _growth({"share_2019": 0.10, "share_2025": 0.01}) == 0.5  # clipped
    assert _growth({"share_2019": 0.0, "share_2025": 0.0}) == 1.0


class NotTrusted(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)


def test_bundle_refuses_a_model_with_untrusted_types(tmp_path, bundle):
    pipe = Pipeline([("step", NotTrusted())]).fit([[1]])
    with pytest.raises(SystemExit, match="not in TRUSTED_TYPES"):
        write_local(tmp_path / "b", pipe, bundle, {"model_name": "x", "version": "x", "algorithm": "x"})


# ── resume upload (the extractor itself is tested in tests/test_resume.py; here: the endpoint around it) ──

ACCOUNTANT_CV = ["Made-up Person", "", "SKILLS", "Tally, GST, TDS, Accounting, MS Excel, Underwater Basket Weaving"]


def test_health_lists_the_features(client):
    assert client.get("/health").json()["features"] == {"resume_upload": True, "course_links": True}


def test_resume_pdf_and_docx_prefill_skills_in_the_models_spelling(client):
    from tests.resume_samples import make_docx, make_pdf

    for name, data in [("cv.pdf", make_pdf([ACCOUNTANT_CV])), ("cv.docx", make_docx(ACCOUNTANT_CV))]:
        r = client.post("/extract-skills", files={"file": (name, data, "application/octet-stream")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert {"tally", "gst", "tds", "accounting", "excel"} <= set(body["skills"]), (name, body)
        assert {"tally", "gst", "tds", "accounting", "excel"} <= set(body["from_skills_section"]), (name, body)
        assert set(body["from_skills_section"]) <= set(body["skills"])
        assert body["message"] is None
        # ...and those skills go straight into /predict
        assert client.post("/predict", json={"skills": body["skills"]}).json()["recommendations"][0]["role"] == (
            "Accountant"
        )


def test_resume_upload_rejects_wrong_type_and_big_files(client):
    from src.serving.app import MAX_RESUME_BYTES

    r = client.post("/extract-skills", files={"file": ("cv.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
    assert client.post("/extract-skills", files={"file": ("cv.txt", b"python", "text/plain")}).status_code == 415
    big = b"%PDF-" + b"x" * MAX_RESUME_BYTES
    assert client.post("/extract-skills", files={"file": ("cv.pdf", big, "application/pdf")}).status_code == 413


def test_broken_or_scanned_resumes_get_a_message_the_user_can_read(client):
    from tests.resume_samples import make_pdf

    r = client.post("/extract-skills", files={"file": ("cv.pdf", b"%PDF-1.4 garbage", "application/pdf")})
    assert r.status_code == 422 and "could not be read" in r.json()["detail"]
    r = client.post("/extract-skills", files={"file": ("scan.pdf", make_pdf([[]]), "application/pdf")})
    assert r.status_code == 200
    assert r.json()["skills"] == [] and "scanned" in r.json()["message"]


def test_learning_path_links_courses(client):
    top = client.post("/predict", json={"skills": ["accounting", "tally", "tds", "excel", "html"]}).json()
    steps = {s["skill"]: s["courses"] for r in top["recommendations"] for s in r["learning_path"]}
    assert steps["gst"] == [
        {"title": "GST Basics", "provider": "NPTEL", "url": "https://onlinecourses.nptel.ac.in/gst"}
    ]
    assert all(isinstance(c, list) for c in steps.values())  # skills without a course: an empty list, not missing


# ── skill gap: synonyms, vague tags, course relevance (configs/skill_equivalents.yaml) ──


@pytest.fixture
def gap(bundle):
    eq = {
        "same_skill": [["ci/cd", "continuous integration"]],
        "too_vague": {"api", "development"},
        "no_courses": {"automation"},
    }
    r = Recommender(bundle, equivalents=eq)
    core = {"fast api": 0.4, "flask": 0.3, "api": 0.2, "python development": 0.1}
    core |= {"continuous integration": 0.2, "automation": 0.1}
    r.roles["Test Role"] = {"core_skills": core, "family": "Test"}
    for s in ("fastapi", "fast api", "python", "python development"):  # names the vocabulary knows
        r.co_index.setdefault(s, 0)
    r.canon = r._same_skill_map(eq["same_skill"])
    r.members.clear()
    for name, c in r.canon.items():
        r.members[c].add(name)
    r.courses = {
        "flask": [
            {"title": "REST APIs with Flask", "provider": "Coursera", "url": "https://example.org/1"},
            {
                "title": "Advanced Data Engineering with Snowflake",
                "provider": "Coursera",
                "url": "https://example.org/2",
            },
        ],
        "automation": [{"title": "Industrial Automation", "provider": "SWAYAM", "url": "https://example.org/3"}],
    }
    return r


def test_synonyms_count_as_the_same_skill(gap):
    score, have, missing = gap.readiness("Test Role", ["fastapi", "python", "ci/cd"])
    assert set(have) == {"fastapi", "python", "ci/cd"}  # fast api, python development, continuous integration
    assert missing == ["flask", "automation"]
    assert score == round((0.4 + 0.1 + 0.2) / (0.4 + 0.3 + 0.1 + 0.2 + 0.1), 4)  # "api" left out entirely


def test_vague_tags_are_not_a_skill_gap(gap):
    _, have, missing = gap.readiness("Test Role", ["python"])
    assert "api" not in missing and "development" not in missing and "api" not in have


def test_courses_must_be_about_the_skill(gap):
    steps = {s["skill"]: s["courses"] for s in gap.learning_path("Test Role", ["python"], ["flask", "automation"])}
    assert [c["title"] for c in steps["flask"]] == ["REST APIs with Flask"]  # the Snowflake course is dropped
    assert steps["automation"] == []  # listed under no_courses: better none than a wrong one


def test_real_config_loads_and_twins_merge(bundle):
    r = Recommender(bundle)
    assert "api" in r.vague and "automation" in r.no_courses
    assert r.same("continuous integration") == r.same("ci/cd")


# ── opt-in consent + 30-day retention ────────────────────────────────────────


def test_predict_does_not_record_without_consent(client):
    r = client.post("/predict", json={"skills": ACCOUNTANT})
    assert r.status_code == 200
    assert r.json()["consent_recorded"] is False
    assert client.app.state.consent_store.entries() == []


def test_predict_records_only_canonical_skills_with_30_day_expiry_when_consented(client, caplog):
    from datetime import datetime

    sentinel = "Secret Candidate Name XYZ"
    with caplog.at_level("INFO"):
        r = client.post(
            "/predict",
            json={"skills": [*ACCOUNTANT, sentinel], "experience_years": 2, "consent_for_training": True},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["consent_recorded"] is True
    entries = client.app.state.consent_store.entries()
    assert len(entries) == 1
    entry = entries[0]
    assert set(entry["skills"]) == set(body["skills_used"])
    assert sentinel not in entry["skills"]
    assert sentinel not in caplog.text
    recorded = datetime.fromisoformat(entry["recorded_at"])
    expires = datetime.fromisoformat(entry["expires_at"])
    assert (expires - recorded).days == 30


def test_consent_store_purges_records_after_30_days(tmp_path):
    import stat
    from datetime import UTC, datetime, timedelta

    from src.serving.consent import RETENTION_DAYS, ConsentStore

    log_path = tmp_path / "consented.jsonl"
    store = ConsentStore(log_path=log_path)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    store.record(
        known_skills=["python", "sql"],
        experience_years=1,
        top_role="Data Analyst",
        confidence=0.8,
        model_version="2",
        now=t0,
    )
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    assert len(store.entries(now=t0 + timedelta(days=RETENTION_DAYS - 1))) == 1
    assert store.entries(now=t0 + timedelta(days=RETENTION_DAYS, seconds=1)) == []
    assert log_path.read_text(encoding="utf-8") == ""
