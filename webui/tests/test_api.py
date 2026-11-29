"""API tests against the fake backend (no GPU or weights needed).

Run with: .venv/bin/python -m pytest webui/tests
"""

import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from webui.backend import FakeBackend
from webui.jobs import JobStore, Worker
from webui.server import create_app
from webui.spec import build_modes

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
       b"\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")


def make(tmp_path, delay=0.0, unload_after=0):
    store = JobStore(tmp_path)
    worker = Worker(store, FakeBackend(step_delay=delay, steps=3), unload_after=unload_after)
    worker.start()
    return TestClient(create_app(store, worker, build_modes())), store, worker


def wait(client, job_id, until=("done", "failed", "cancelled"), timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in until:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} stuck in {job['status']}")


def post(client, mode, params, files=None, **extra):
    data = {"mode": mode, "params": json.dumps(params), **extra}
    return client.post("/api/jobs", data=data, files=files or {})


@pytest.fixture
def app(tmp_path):
    return make(tmp_path)


def test_modes_lists_all_seven(app):
    client, _, _ = app
    ids = [m["id"] for m in client.get("/api/modes").json()["modes"]]
    assert ids == ["t2v", "i2v", "vc", "long", "interactive", "avatar_single", "avatar_multi"]


def test_t2v_runs_and_serves_video(app):
    client, store, _ = app
    r = post(client, "t2v", {"prompt": "a cat", "use_distill": True})
    assert r.status_code == 200, r.text
    job = wait(client, r.json()["id"])
    assert job["status"] == "done"
    assert job["params"]["height"] == 480 and job["params"]["width"] == 832  # defaults filled in
    assert "num_inference_steps" not in job["params"]  # hidden when distill is on
    out = job["outputs"][0]
    assert out["primary"] and not out["partial"]
    video = client.get(f"/files/{job['id']}/{out['file']}")
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"
    assert video.content[4:8] == b"ftyp"
    dl = client.get(f"/files/{job['id']}/{out['file']}?download=1")
    assert "attachment" in dl.headers["content-disposition"]
    ranged = client.get(f"/files/{job['id']}/{out['file']}", headers={"Range": "bytes=0-9"})
    assert ranged.status_code == 206 and len(ranged.content) == 10


@pytest.mark.parametrize("mode,params,files,message", [
    ("t2v", {"prompt": ""}, None, "Prompt is required"),
    ("t2v", {"prompt": "x", "height": 500}, None, "multiple of 16"),
    ("t2v", {"prompt": "x", "num_inference_steps": 0, "use_distill": False}, None, "at least 1"),
    ("i2v", {"prompt": "x"}, None, "Image is required"),
    ("i2v", {"prompt": "x"}, {"image": ("a.gif", b"GIF89a", "image/gif")}, "unsupported file type"),
    ("interactive", {"prompts": "only one"}, None, "at least two prompts"),
    ("avatar_single", {"prompt": "x", "stage_1": "ai2v"}, {"audio": ("a.wav", b"RIFF", "audio/wav")},
     "Reference image is required"),
    ("avatar_multi", {"prompt": "x"}, {"image": ("a.png", PNG, "image/png")}, "at least one person"),
    ("avatar_multi", {"prompt": "x", "bbox1": "1,2,3,4"},
     {"image": ("a.png", PNG, "image/png"), "audio1": ("a.wav", b"RIFF", "audio/wav")}, "both people"),
    ("avatar_multi", {"prompt": "x", "bbox1": "5,2,3,4", "bbox2": "1,2,3,4"},
     {"image": ("a.png", PNG, "image/png"), "audio1": ("a.wav", b"RIFF", "audio/wav")}, "min < max"),
])
def test_validation(app, mode, params, files, message):
    client, _, _ = app
    r = post(client, mode, params, files)
    assert r.status_code == 422
    assert message in r.json()["detail"]


def test_at2v_does_not_need_image(app):
    client, _, _ = app
    r = post(client, "avatar_single", {"prompt": "x", "stage_1": "at2v", "length_mode": "segments"},
             {"audio": ("speech.mp3", b"ID3", "audio/mpeg")})
    assert r.status_code == 200, r.text
    assert r.json()["inputs"] == {"audio": "audio.mp3"}


def test_avatar_multi_derives_bbox_and_disables_mix_for_v1_5(app):
    client, _, _ = app
    r = post(client, "avatar_multi",
             {"prompt": "x", "model_version": "avatar-v1.5", "bbox1": "1, 2, 30, 40", "bbox2": "5,6,70,80",
              "length_mode": "segments"},
             {"image": ("a.png", PNG, "image/png"), "audio2": ("b.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 200, r.text
    p = r.json()["params"]
    assert p["bbox"] == {"person1": [1, 2, 30, 40], "person2": [5, 6, 70, 80], "others": []}
    assert p["mix_steps"] == 0


def test_interactive_splits_prompts(app):
    client, _, _ = app
    r = post(client, "interactive", {"prompts": "first\n\n second \nthird"})
    job = wait(client, r.json()["id"])
    assert job["params"]["prompt_list"] == ["first", "second", "third"]
    assert job["status"] == "done"


def test_reuse_copies_inputs(app):
    client, store, _ = app
    r1 = post(client, "i2v", {"prompt": "x"}, {"image": ("cat.png", PNG, "image/png")})
    first = wait(client, r1.json()["id"])
    r2 = post(client, "i2v", {"prompt": "y"}, reuse_from=first["id"])
    assert r2.status_code == 200, r2.text
    second = r2.json()
    assert second["inputs"] == {"image": "image.png"}
    assert (store.dir(second["id"]) / "inputs" / "image.png").read_bytes() == PNG


def test_file_serving_rejects_traversal_and_metadata(app):
    client, _, _ = app
    job = wait(client, post(client, "t2v", {"prompt": "x"}).json()["id"])
    assert client.get(f"/files/{job['id']}/job.json").status_code == 404
    assert client.get(f"/files/{job['id']}/../../etc/passwd").status_code == 404
    assert client.get(f"/files/{job['id']}/%2e%2e/%2e%2e/etc/passwd").status_code == 404
    assert client.get("/files/not-a-job/x.mp4").status_code == 404


def test_cancel_running_and_queued(tmp_path):
    client, _, _ = make(tmp_path, delay=0.05)
    a = post(client, "long", {"prompt": "x", "length_mode": "clips", "num_segments": 10}).json()
    b = post(client, "t2v", {"prompt": "y"}).json()
    wait(client, a["id"], until=("running",))
    assert client.get(f"/api/jobs/{b['id']}").json()["queue_position"] == 1
    assert client.post(f"/api/jobs/{b['id']}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{a['id']}/cancel").json()["cancelling"] is True
    assert wait(client, a["id"])["status"] == "cancelled"
    assert client.get(f"/api/jobs/{b['id']}").json()["status"] == "cancelled"


def test_progress_is_reported(tmp_path):
    client, _, _ = make(tmp_path, delay=0.05)
    job_id = post(client, "long", {"prompt": "x", "length_mode": "clips", "num_segments": 3}).json()["id"]
    seen = set()
    end = time.time() + 20
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] == "running" and job["progress"].get("steps"):
            seen.add(job["progress"]["stage"])
            assert job["progress"]["stages"] == ["Enhance prompt", "Load model", "Clip 1/3", "Clip 2/3", "Clip 3/3"]
        if job["status"] == "done":
            break
        time.sleep(0.02)
    assert len(seen) >= 2
    assert job["status"] == "done" and job["progress"] == {}


def test_delete(app):
    client, store, _ = app
    job = wait(client, post(client, "t2v", {"prompt": "x"}).json()["id"])
    assert client.delete(f"/api/jobs/{job['id']}").json() == {"ok": True}
    assert not store.dir(job["id"]).exists()
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_jobs_survive_restart(tmp_path):
    client, store, _ = make(tmp_path)
    job = wait(client, post(client, "t2v", {"prompt": "persist me"}).json()["id"])
    # Simulate a crash mid-job for a second record.
    (tmp_path / "20260101-000000-abcdef").mkdir()
    (tmp_path / "20260101-000000-abcdef" / "job.json").write_text(json.dumps(
        {"id": "20260101-000000-abcdef", "mode": "t2v", "params": {}, "inputs": {}, "status": "running"}))
    client2, _, _ = make(tmp_path)
    jobs = {j["id"]: j for j in client2.get("/api/jobs").json()["jobs"]}
    assert jobs[job["id"]]["status"] == "done"
    assert jobs[job["id"]]["params"]["prompt"] == "persist me"
    assert jobs["20260101-000000-abcdef"]["status"] == "failed"
    assert "Interrupted" in jobs["20260101-000000-abcdef"]["error"]


def test_index_and_static(app):
    client, _, _ = app
    assert "LongCat-Video Studio" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_unload_now(app):
    client, _, _ = app
    wait(client, post(client, "t2v", {"prompt": "x"}).json()["id"])
    assert client.get("/api/status").json()["loaded_model"] == "fake-base"
    assert client.post("/api/unload").json() == {"ok": True}
    end = time.time() + 5
    while client.get("/api/status").json()["loaded_model"] and time.time() < end:
        time.sleep(0.05)
    assert client.get("/api/status").json()["loaded_model"] is None


def test_unload_refused_while_busy(tmp_path):
    client, _, _ = make(tmp_path, delay=0.05)
    job = post(client, "long", {"prompt": "x", "length_mode": "clips", "num_segments": 5}).json()
    wait(client, job["id"], until=("running",))
    assert client.post("/api/unload").status_code == 409
    client.post(f"/api/jobs/{job['id']}/cancel")


def test_unload_after_idle(tmp_path, monkeypatch):

    client, _, worker = make(tmp_path, unload_after=0.2)
    # Make the idle check run often instead of every 5 s.
    real_get = worker.queue.get
    monkeypatch.setattr(worker.queue, "get", lambda timeout=None: real_get(timeout=0.05))
    wait(client, post(client, "t2v", {"prompt": "x"}).json()["id"])
    end = time.time() + 5
    while client.get("/api/status").json()["loaded_model"] and time.time() < end:
        time.sleep(0.05)
    status = client.get("/api/status").json()
    assert status["loaded_model"] is None
    assert status["unload_after_min"] > 0


def test_unload_setting_from_ui_is_saved(tmp_path):
    client, store, worker = make(tmp_path)
    assert client.post("/api/settings", json={"unload_after_min": 30}).json()["unload_after_min"] == 30
    assert worker.unload_after == 1800
    assert client.get("/api/status").json()["unload_after_min"] == 30
    assert store.settings() == {"unload_after_min": 30}
    assert client.post("/api/settings", json={"unload_after_min": -1}).status_code == 422
    assert client.post("/api/settings", json={"nope": 1}).status_code == 400
    assert client.post("/api/settings", json={"unload_after_min": 0}).json()["unload_after_min"] is None
    assert JobStore(tmp_path).settings() == {"unload_after_min": 0}  # survives a restart


def estimate(client, mode, params):
    return client.post("/api/estimate", json={"mode": mode, "params": params}).json()


def test_estimate_before_start_uses_earlier_runs(tmp_path):
    client, store, _ = make(tmp_path, delay=0.02)
    first = estimate(client, "t2v", {"prompt": "x"})
    assert first["seconds"] > 0 and "Load model" in first["unknown_stages"]

    wait(client, post(client, "t2v", {"prompt": "x"}).json()["id"])
    again = estimate(client, "t2v", {"prompt": "y"})
    assert again["seconds"] > 0 and not again["unknown_stages"]
    assert again["runs"] == 1
    assert again["includes_load"] is False  # the base model is still loaded
    assert (tmp_path / "timings.json").is_file()

    # Different settings have their own timings: no 720p refine has run yet.
    assert estimate(client, "t2v", {"prompt": "y", "use_refine": True})["unknown_stages"] == ["Refine to 720p"]
    # The avatar model was never loaded or timed.
    assert estimate(client, "avatar_single", {"prompt": "y", "stage_1": "at2v", "length_mode": "segments"})["unknown_stages"]
    # Fewer steps means a shorter estimate for the same kind of stage.
    short = estimate(client, "t2v", {"prompt": "y", "distill_steps": 2})["seconds"]
    assert short < again["seconds"]
    # The prompt doesn't matter, so an empty one still gets an estimate.
    assert estimate(client, "t2v", {"prompt": ""})["seconds"] == again["seconds"]
    # An invalid form gives a reason instead of an estimate.
    assert estimate(client, "t2v", {"prompt": "y", "height": 500})["reason"]


def test_running_and_queued_jobs_get_time_estimates(tmp_path):
    client, _, _ = make(tmp_path, delay=0.03)
    wait(client, post(client, "long", {"prompt": "warm up", "length_mode": "clips", "num_segments": 2}).json()["id"])
    a = post(client, "long", {"prompt": "x", "length_mode": "clips", "num_segments": 3}).json()
    b = post(client, "long", {"prompt": "y", "length_mode": "clips", "num_segments": 2}).json()
    wait(client, a["id"], until=("running",))
    end = time.time() + 10
    while time.time() < end:
        jobs = {j["id"]: j for j in client.get("/api/jobs").json()["jobs"]}
        ra, qb = jobs[a["id"]], jobs[b["id"]]
        if ra["status"] == "running" and ra["eta_seconds"] is not None:
            break
        time.sleep(0.02)
    assert ra["eta_seconds"] > 0
    assert ra["stage_eta_seconds"] is not None and ra["stage_eta_seconds"] <= ra["eta_seconds"]
    assert qb["status"] == "queued"
    assert qb["start_in_seconds"] is not None and qb["duration_seconds"] > 0
    assert qb["eta_seconds"] >= qb["start_in_seconds"]
    wait(client, b["id"])
    done = client.get(f"/api/jobs/{b['id']}").json()
    assert "eta_seconds" not in done


def test_timings_learn_steps_actually_run(tmp_path):
    from webui.estimate import Timings

    t = Timings(tmp_path / "timings.json")
    # A refine planned for 50 steps that ran 26 (it skips half the schedule), 10 s/step, 20 s overhead.
    t.record("refine:720p", duration=280, steps=26, sec_per_step=10, planned_steps=50)
    assert t.stage("refine:720p", 50) == pytest.approx(280)
    assert t.stage("refine:720p", 100) == pytest.approx(540)  # twice the plan: 52 real steps
    assert Timings(tmp_path / "timings.json").get("refine:720p")["n"] == 1  # saved to disk


def wav(seconds: float) -> bytes:
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(16000 * seconds), dtype=np.float32), 16000, format="WAV")
    return buf.getvalue()


@pytest.mark.parametrize("seconds,version,expected", [
    (3.0, "avatar-v1.6", 1),     # 93 frames at 25 fps = 3.72 s fit in one segment
    (3.72, "avatar-v1.6", 1),
    (3.8, "avatar-v1.6", 2),
    (10.0, "avatar-v1.6", 3),    # 250 frames: 93 + 80 * 2 = 253
    (10.0, "avatar-v1.0", 2),    # 160 frames at 16 fps: 93 + 80 = 173
])
def test_avatar_length_matches_audio(app, seconds, version, expected):
    client, _, _ = app
    r = post(client, "avatar_single", {"prompt": "x", "stage_1": "at2v", "model_version": version},
             {"audio": ("speech.wav", wav(seconds), "audio/wav")})
    assert r.status_code == 200, r.text
    p = r.json()["params"]
    assert p["length_mode"] == "audio" and p["num_segments"] == expected
    assert p["audio_seconds"] == pytest.approx(seconds, abs=0.01)


@pytest.mark.parametrize("audio_type,expected_seconds", [("para", 4.0), ("add", 10.0)])
def test_two_person_length_follows_audio_timing(app, audio_type, expected_seconds):
    client, _, _ = app
    r = post(client, "avatar_multi", {"prompt": "x", "audio_type": audio_type},
             {"image": ("a.png", PNG, "image/png"), "audio1": ("a.wav", wav(4), "audio/wav"),
              "audio2": ("b.wav", wav(6), "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["params"]["audio_seconds"] == pytest.approx(expected_seconds, abs=0.01)


def test_unreadable_audio_is_rejected_and_cleaned_up(app):
    client, store, _ = app
    before = set(store.root.iterdir())
    r = post(client, "avatar_single", {"prompt": "x", "stage_1": "at2v"}, {"audio": ("a.wav", b"RIFFjunk", "audio/wav")})
    assert r.status_code == 422 and "valid audio" in r.json()["detail"]
    assert set(store.root.iterdir()) == before


def test_long_video_target_duration(app):
    client, _, _ = app
    r = post(client, "long", {"prompt": "x", "length_mode": "seconds", "duration_s": 30})
    # 30 s at 15 fps = 450 frames: 93 + 80 * 5 = 493 covers it, 93 + 80 * 4 = 413 doesn't.
    assert r.json()["params"]["num_segments"] == 6


def test_estimate_uses_audio_length_from_the_browser(app):
    client, _, _ = app
    no_audio = estimate(client, "avatar_single", {"stage_1": "at2v"})
    assert no_audio["seconds"] is None and "audio" in no_audio["note"]
    e = estimate(client, "avatar_single", {"stage_1": "at2v", "_audio_durations": {"audio": 10.0}})
    assert e["segments"] == 3 and e["audio_seconds"] == 10.0


# ---------------------------------------------------------------------------
# Prompt upscaler, against a fake OpenAI-compatible server
# ---------------------------------------------------------------------------

class FakeLLM:
    def __init__(self, reply="<think>hmm</think>Prompt: \"A detailed scene.\"", status=200):
        self.requests = []
        self.reply, self.status = reply, status

    def __call__(self, request):
        import httpx

        self.requests.append(request)
        if request.headers.get("authorization") not in (None, "Bearer sk-test"):
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen"}, {"id": "gemma-4"}]})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "model exploded"}})
        body = json.loads(request.content)
        user = body["messages"][1]["content"]
        text = user if isinstance(user, str) else user[0]["text"]
        reply = self.reply if "{" not in self.reply else self.reply.format(prompt=text.split("\n")[-1])
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})


def llm_app(tmp_path, fake=None, **kw):
    import httpx

    client, store, worker = make(tmp_path, **kw)
    fake = fake or FakeLLM()
    worker.llm_transport = httpx.MockTransport(fake)
    client.post("/api/settings", json={"llm_url": "http://llm.local/v1", "llm_model": "gemma-4",
                                       "llm_api_key": "sk-test"})
    return client, store, fake


def test_llm_settings_never_return_the_key(tmp_path):
    client, store, _ = llm_app(tmp_path)
    s = client.get("/api/settings").json()
    assert s["llm_url"] == "http://llm.local/v1" and s["llm_model"] == "gemma-4" and s["llm_has_key"] is True
    assert "sk-test" not in json.dumps(s)
    assert "sk-test" not in (tmp_path / "settings.json").read_text()
    assert json.loads((tmp_path / "secrets.json").read_text()) == {"llm_api_key": "sk-test"}
    assert (tmp_path / "secrets.json").stat().st_mode & 0o777 == 0o600
    assert client.post("/api/settings", json={"llm_url": "ftp://x"}).status_code == 422
    assert client.post("/api/settings", json={"llm_api_key": ""}).json()["llm_has_key"] is False
    assert store.secrets() == {}


def test_key_in_settings_file_moves_to_secrets_file(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"llm_url": "http://llm.local/v1", "llm_api_key": "sk-old"}))
    store = JobStore(tmp_path)
    assert store.settings() == {"llm_url": "http://llm.local/v1"}
    assert store.secrets() == {"llm_api_key": "sk-old"}
    assert (tmp_path / "secrets.json").stat().st_mode & 0o777 == 0o600
    assert JobStore(tmp_path).llm_settings()["llm_api_key"] == "sk-old"


def test_llm_model_list(tmp_path):
    client, _, fake = llm_app(tmp_path)
    assert client.post("/api/llm/models", json={}).json() == {"models": ["gemma-4", "qwen"]}
    assert fake.requests[-1].url == "http://llm.local/v1/models"
    bad = client.post("/api/llm/models", json={"api_key": "wrong"})
    assert bad.status_code == 502 and "bad key" in bad.json()["detail"]


def test_prompt_is_enhanced_before_generating(tmp_path):
    client, _, fake = llm_app(tmp_path)
    job = wait(client, post(client, "t2v", {"prompt": "a cat"}).json()["id"])
    p = job["params"]
    assert job["status"] == "done"
    assert p["original_prompt"] == "a cat"
    assert p["prompt"] == "A detailed scene."  # <think>, "Prompt:" and quotes stripped
    assert p["enhance_status"] == "enhanced by gemma-4"
    body = json.loads(fake.requests[-1].content)
    assert body["model"] == "gemma-4" and "a cat" in body["messages"][1]["content"]


def test_enhance_toggle_off(tmp_path):
    client, _, fake = llm_app(tmp_path)
    job = wait(client, post(client, "t2v", {"prompt": "a cat", "enhance_prompt": False}).json()["id"])
    assert job["params"]["prompt"] == "a cat" and "original_prompt" not in job["params"]
    assert not [r for r in fake.requests if r.url.path.endswith("/chat/completions")]


def test_enhance_failure_falls_back_to_original(tmp_path):
    client, _, _ = llm_app(tmp_path, fake=FakeLLM(status=500))
    job = wait(client, post(client, "t2v", {"prompt": "a cat"}).json()["id"])
    assert job["status"] == "done" and job["params"]["prompt"] == "a cat"
    assert "model exploded" in job["params"]["enhance_status"]


def test_enhance_skipped_without_llm(app):
    client, _, _ = app
    job = wait(client, post(client, "t2v", {"prompt": "a cat"}).json()["id"])
    assert job["params"]["prompt"] == "a cat"
    assert job["params"]["enhance_status"].startswith("skipped")


def _real_png():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_image_and_audio_are_sent_when_allowed(tmp_path):
    client, _, fake = llm_app(tmp_path)
    files = {"image": ("p.png", _real_png(), "image/png"), "audio": ("s.wav", wav(2), "audio/wav")}
    wait(client, post(client, "avatar_single", {"prompt": "a singer", "enhance_send_audio": True}, files).json()["id"])
    parts = json.loads(fake.requests[-1].content)["messages"][1]["content"]
    kinds = [p["type"] for p in parts]
    assert "image_url" in kinds and "input_audio" in kinds
    assert next(p for p in parts if p["type"] == "image_url")["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Defaults: the image goes, the audio doesn't.
    wait(client, post(client, "avatar_single", {"prompt": "a singer"}, files).json()["id"])
    kinds = [p["type"] for p in json.loads(fake.requests[-1].content)["messages"][1]["content"]]
    assert "image_url" in kinds and "input_audio" not in kinds

    wait(client, post(client, "avatar_single", {"prompt": "a singer", "enhance_send_image": False}, files).json()["id"])
    assert isinstance(json.loads(fake.requests[-1].content)["messages"][1]["content"], str)  # text only


def test_interactive_enhances_each_line_with_context(tmp_path):
    client, _, fake = llm_app(tmp_path, fake=FakeLLM(reply="Detailed: {prompt}"))
    job = wait(client, post(client, "interactive", {"prompts": "first\nsecond"}).json()["id"])
    p = job["params"]
    assert p["original_prompt_list"] == ["first", "second"]
    assert p["prompt_list"] == ["Detailed: first", "Detailed: second"]
    second_call = json.loads(fake.requests[-1].content)["messages"][1]["content"]
    assert "Earlier steps" in second_call and "Detailed: first" in second_call


def test_enhance_is_a_progress_stage(tmp_path):
    client, _, _ = llm_app(tmp_path)
    job = post(client, "t2v", {"prompt": "a cat"}).json()
    seen = set()
    end = time.time() + 10
    while time.time() < end:
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] == "running":
            seen.update(j["progress"]["stages"])
        if j["status"] == "done":
            break
        time.sleep(0.01)
    assert {"Enhance prompt", "Load model"} <= seen



def test_llm_writes_the_prompt_from_the_image(tmp_path):
    client, _, fake = llm_app(tmp_path)
    r = post(client, "i2v", {"prompt": ""}, {"image": ("p.png", _real_png(), "image/png")})
    assert r.status_code == 200, r.text
    job = wait(client, r.json()["id"])
    assert job["status"] == "done"
    assert job["params"]["original_prompt"] == "" and job["params"]["prompt"] == "A detailed scene."
    assert job["params"]["enhance_status"] == "written by gemma-4"
    parts = json.loads(fake.requests[-1].content)["messages"][1]["content"]
    assert "no prompt" in parts[0]["text"] and parts[2]["type"] == "image_url"


@pytest.mark.parametrize("mode,params,files,message", [
    ("t2v", {"prompt": ""}, {}, "Prompt is required"),  # nothing to write it from
    ("i2v", {"prompt": "", "enhance_prompt": False}, {"image": ("p.png", PNG, "image/png")}, "turn on Enhance"),
    ("i2v", {"prompt": "", "enhance_send_image": False}, {"image": ("p.png", PNG, "image/png")}, "turn on sending"),
    # Audio-only avatar: the audio must be sent.
    ("avatar_single", {"prompt": "", "stage_1": "at2v", "length_mode": "segments"},
     {"audio": ("s.wav", b"RIFF", "audio/wav")}, "turn on sending"),
])
def test_empty_prompt_rules(tmp_path, mode, params, files, message):
    client, _, _ = llm_app(tmp_path)
    r = post(client, mode, params, files)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_empty_prompt_needs_an_llm(app):
    client, _, _ = app
    r = post(client, "i2v", {"prompt": ""}, {"image": ("p.png", PNG, "image/png")})
    assert r.status_code == 422 and "no LLM" in r.json()["detail"]


def test_empty_prompt_fails_the_job_if_the_llm_fails(tmp_path):
    client, _, _ = llm_app(tmp_path, fake=FakeLLM(status=500))
    job = wait(client, post(client, "i2v", {"prompt": ""}, {"image": ("p.png", _real_png(), "image/png")}).json()["id"])
    assert job["status"] == "failed" and "couldn't write one" in job["error"]


def test_model_loading_is_estimated(tmp_path):
    from webui.estimate import Timings, running_estimate
    from webui.plans import load_kind, plan

    t = Timings(tmp_path / "t.json")
    p = {"width": 832, "height": 480, "use_distill": True}
    prog = {"plan": plan("t2v", p), "stage": 0, "stage_started": 100.0}
    # Nothing was ever timed: rough defaults.
    assert running_estimate(prog, t, now=110.0) == (pytest.approx(30), pytest.approx(30 + 16 * 50 + 50))

    t.record("load:base", duration=60, steps=0, sec_per_step=None)
    assert running_estimate(prog, t, now=110.0)[0] == pytest.approx(50)
    t.record(prog["plan"][1]["kind"], duration=170, steps=16, sec_per_step=10, planned_steps=16)
    assert running_estimate(prog, t, now=110.0) == (pytest.approx(50), pytest.approx(220))
    assert running_estimate(prog, t, now=110.0, skip_load=True) == (0.0, pytest.approx(170))

    # Avatar checkpoints are timed separately; one never loaded is scaled by the known load times.
    v16 = {"model_version": "avatar-v1.6"}
    assert load_kind("avatar_single", v16) == "load:avatar-v1.6"
    assert load_kind("avatar_single", {**v16, "use_int8": True}) == "load:avatar-v1.6:int8"
    assert t.stage("load:avatar-v1.6", 0) == pytest.approx(240 * 60 / 40)
    # Untimed generation is scaled by the speed of the kinds that did run.
    assert t.lookup("vc:480p:distill")["sps"] == pytest.approx(10)
    assert t.lookup("t2v:832x480:cfg")["sps"] == pytest.approx(20)


def test_form_estimate_breaks_out_loading(tmp_path):
    client, _, worker = make(tmp_path)
    worker.timings.record("load:base", 60, 0, None)
    e = estimate(client, "t2v", {})
    assert e["seconds"] > 60 and e["load_seconds"] == pytest.approx(60)
    assert e["unknown_stages"] == ["Generate 832x480 (fast)"]
    worker.timings.record("t2v:832x480:distill", 170, 16, 10, 16)
    e = estimate(client, "t2v", {})
    assert e["seconds"] == pytest.approx(60 + 170 + 15) and e["runs"] == 1  # 15 s allowed for the LLM
    worker.backend.loaded = "base"
    assert estimate(client, "t2v", {})["load_seconds"] is None


def test_cancel_while_the_model_is_loading(tmp_path):
    client, _, worker = make(tmp_path, delay=5)  # the simulated load takes 20 s
    job = post(client, "t2v", {"prompt": "x"}).json()
    wait(client, job["id"], until=("running",))
    time.sleep(0.3)
    assert worker.backend.loaded is None
    start = time.time()
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert wait(client, job["id"], timeout=5)["status"] == "cancelled"
    assert time.time() - start < 2
    assert worker.backend.loaded is None


def test_interrupt_spares_cleanup_code():
    from webui.progress import Cancelled, interruptible

    state = {"cancel": False, "cleaned": False}

    class Resource:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.release()

        def release(self):
            state["cleaned"] = True

    def work():
        pass

    with pytest.raises(Cancelled):
        with interruptible(lambda: state["cancel"]):
            with Resource():
                state["cancel"] = True
                work()
    assert state["cleaned"]


def test_every_planned_stage_has_an_estimate(tmp_path):
    from webui.estimate import Timings, running_estimate
    from webui.plans import plan

    t = Timings(tmp_path / "t.json")
    avatar = {"model_version": "avatar-v1.6", "num_segments": 3, "enhance_prompt": True}
    base = {"width": 832, "height": 480, "resolution": "720p", "use_refine": True, "enhance_prompt": True,
            "num_segments": 2, "prompt_list": ["a", "b"]}
    for mode in ("t2v", "i2v", "vc", "long", "interactive", "avatar_single", "avatar_multi"):
        stages = plan(mode, avatar if mode.startswith("avatar") else base)
        for i, s in enumerate(stages):
            stage_left, total = running_estimate({"plan": stages, "stage": i, "stage_started": 100.0}, t, now=101.0)
            assert stage_left > 0 and total >= stage_left, (mode, s)


def test_time_left_counts_down_within_a_step(tmp_path):
    from webui.estimate import Timings, running_estimate

    t = Timings(tmp_path / "t.json")
    t.record("k", 120, 10, 10, 10)  # 10 s per step and 20 s around them
    p = {"plan": [{"label": "x", "kind": "k", "steps": 10}], "stage": 0, "stage_started": 0.0,
         "step": 4, "steps": 10, "sec_per_step": 10.0, "step_at": 1000.0}
    assert running_estimate(p, t, now=1000.0)[0] == pytest.approx(70)
    assert running_estimate(p, t, now=1007.0)[0] == pytest.approx(63)
    assert running_estimate({**p, "step": 10}, t, now=1004.0)[0] == pytest.approx(6)


def test_audio_stages_follow_the_uploaded_files(tmp_path):
    client, _, worker = make(tmp_path)
    r = post(client, "avatar_multi", {"prompt": "x", "length_mode": "segments", "num_segments": 1},
             {"image": ("a.png", PNG, "image/png"), "audio2": ("b.wav", wav(6), "audio/wav")}).json()
    assert r["params"]["audio_durations"] == {"audio2": pytest.approx(6, abs=0.01)}
    from webui.plans import plan

    labels = [s["label"] for s in plan("avatar_multi", r["params"])]
    assert "Separate vocals (person 2)" in labels and "Separate vocals (person 1)" not in labels
    assert "Encode audio" in labels


def test_vocal_chunks_match_the_separator():
    from webui.plans import _VOCAL_CHUNK, _VOCAL_STRIDE, _VOCAL_TRIM, vocal_chunks

    for seconds, wanted in ((3, 4.7), (10, 4.7), (81.95, 82.0), (300, 20)):
        n = min(int(seconds * 44100), -int(-wanted * 44100 // 1) + _VOCAL_CHUNK)
        gen = _VOCAL_CHUNK - 2 * _VOCAL_TRIM
        pad = gen + _VOCAL_TRIM - n % gen
        assert vocal_chunks(seconds, wanted) == len(range(0, n + _VOCAL_TRIM + pad, _VOCAL_STRIDE))


def test_cancel_while_waiting_for_the_llm(tmp_path):
    import httpx

    client, _, worker = make(tmp_path)
    client.post("/api/settings", json={"llm_url": "http://llm.local/v1", "llm_model": "m"})

    def slow(request):
        time.sleep(6)
        return httpx.Response(200, json={"choices": [{"message": {"content": "late"}}]})

    worker.llm_transport = httpx.MockTransport(slow)
    job = post(client, "t2v", {"prompt": "x", "enhance_prompt": True}).json()
    wait(client, job["id"], until=("running",))
    time.sleep(0.3)
    client.post(f"/api/jobs/{job['id']}/cancel")
    job = wait(client, job["id"], timeout=2)
    assert job["status"] == "cancelled" and job["params"]["prompt"] == "x"


@pytest.mark.parametrize("label", ["Separate vocals", "Encode audio", "Segment 1/1"])
def test_cancel_in_any_stage(tmp_path, label):
    client, store, worker = make(tmp_path, delay=2)  # each stage or step takes 2 s or more
    worker.backend.loaded = "x"
    worker.backend.step_delay = 0.3
    job = post(client, "avatar_single", {"prompt": "x", "stage_1": "at2v", "length_mode": "segments",
                                         "num_segments": 1}, {"audio": ("a.wav", wav(2), "audio/wav")}).json()
    end = time.time() + 15
    while time.time() < end:
        p = store.get(job["id"]).progress
        if p.get("stages") and p["stage"] >= 0 and p["stages"][p["stage"]] == label:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("stage never started")
    worker.backend.step_delay = 5
    client.post(f"/api/jobs/{job['id']}/cancel")
    start = time.time()
    assert wait(client, job["id"], timeout=3)["status"] == "cancelled"
    assert time.time() - start < 1.5


def test_interrupt_spares_finally_blocks():
    from webui.progress import Cancelled, interruptible

    state = {"cancel": False, "steps": []}

    def call(name):
        state["steps"].append(name)

    with pytest.raises(Cancelled):
        with interruptible(lambda: state["cancel"]):
            try:
                state["cancel"] = True
                call("work")
            finally:
                call("cleanup 1")
                call("cleanup 2")
    assert state["steps"] == ["cleanup 1", "cleanup 2"]


def test_cancel_while_encoding_keeps_the_previous_video(tmp_path):
    import threading

    import numpy as np

    from webui.media import save_mp4
    from webui.progress import Cancelled, interruptible

    out = tmp_path / "result.mp4"
    out.write_bytes(b"earlier")
    flag = threading.Event()
    threading.Timer(0.3, flag.set).start()
    frames = np.random.default_rng(0).integers(0, 255, (120, 480, 832, 3), dtype=np.uint8)
    with pytest.raises(Cancelled):
        with interruptible(flag.is_set):
            save_mp4(frames, out, 25)
    assert out.read_bytes() == b"earlier" and list(tmp_path.iterdir()) == [out]


def _llm(replies, calls):
    """A fake LLM that gives each reply in turn, repeating the last one."""
    import httpx

    def handler(request):
        reply = replies[min(len(calls), len(replies) - 1)]
        calls.append(reply)
        if isinstance(reply, type):
            raise reply("boom")
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "no"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return httpx.MockTransport(handler)


def test_llm_failures_are_retried(monkeypatch):
    import httpx

    from webui import prompt_enhance as pe

    monkeypatch.setattr(pe, "RETRY_DELAYS", (0, 0, 0))
    cfg = pe.LLMConfig("http://llm.local/v1", "m")

    def run(*replies):
        calls, attempts = [], []
        try:
            out = pe.enhance(cfg, "t2v", "x", transport=_llm(replies, calls), on_attempt=attempts.append)
        except pe.EnhanceError as e:
            out = e
        assert attempts == list(range(len(calls)))
        return out, len(calls)

    assert run(503, httpx.ConnectError, "", "good") == ("good", 4)
    assert run(429, "good") == ("good", 2)
    out, n = run(500)
    assert n == 4 and "500" in str(out) and "after 3 retries" in str(out)
    for final in (401, 404, httpx.ReadTimeout):
        out, n = run(final, "good")
        assert isinstance(out, pe.EnhanceError) and n == 1


def test_cancel_stops_the_retries(tmp_path, monkeypatch):
    from webui import prompt_enhance as pe

    monkeypatch.setattr(pe, "RETRY_DELAYS", (0.5, 0.5, 0.5))
    client, _, worker = make(tmp_path)
    client.post("/api/settings", json={"llm_url": "http://llm.local/v1", "llm_model": "m"})
    calls = []
    worker.llm_transport = _llm([503], calls)
    job = post(client, "t2v", {"prompt": "x", "enhance_prompt": True}).json()
    end = time.time() + 5
    while not calls and time.time() < end:
        time.sleep(0.01)
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert wait(client, job["id"], timeout=2)["status"] == "cancelled"
    time.sleep(1.2)
    assert len(calls) == 1


def _segment_progress(stage, step, sps, measured=None):
    kind = "avatar:avatar-v1.6:480p:distill:cont"
    plan = [{"label": f"Segment {i}", "kind": kind, "steps": 8} for i in range(10)]
    return {"plan": plan, "stage": stage, "step": step, "steps": 8, "sec_per_step": sps, "stage_started": 0,
            "step_at": 1000.0, "measured": measured or {}}


def _slow_timings(tmp_path):
    from webui.estimate import Timings

    t = Timings(tmp_path / "t.json")
    for _ in range(25):  # earlier runs: 60 s per step
        t.record("avatar:avatar-v1.6:480p:distill:cont", 520, 8, 60.0, 8)
    return t


def test_estimate_uses_the_jobs_own_speed(tmp_path):
    from webui.estimate import running_estimate

    t = _slow_timings(tmp_path)
    kind = "avatar:avatar-v1.6:480p:distill:cont"
    done = {kind: {"sps": 28.0, "overhead": 40.0, "ratio": 1.0}}
    stage, total = running_estimate(_segment_progress(1, 4, 28.0, done), t, now=1000.0)
    assert total - stage == pytest.approx(8 * (8 * 28 + 40))  # eight segments still to start
    # Before a segment has finished, the live speed counts, but not the first step alone.
    stage, total = running_estimate(_segment_progress(1, 4, 28.0), t, now=1000.0)
    assert total - stage == pytest.approx(8 * (8 * 28 + 40))
    stage, total = running_estimate(_segment_progress(1, 1, 28.0), t, now=1000.0)
    assert total - stage == pytest.approx(8 * 520)
    assert t.get(kind)["sps"] == pytest.approx(60)  # the saved average is left as it was


def test_finished_stages_are_measured_for_the_job(tmp_path, monkeypatch):
    from webui import jobs
    from webui.estimate import Timings

    clock = [1000.0]
    monkeypatch.setattr(jobs.time, "time", lambda: clock[0])
    store = JobStore(tmp_path)
    job = jobs.Job(id="j", mode="avatar_single", params={}, inputs={})
    store.add(job)
    ctx = jobs.JobContext(job, store, Timings(tmp_path / "t.json"))
    ctx.set_stages([{"label": x, "kind": "avatar:k:480p", "steps": 2} for x in ("a", "b", "c")])
    for label, sps in (("a", 10.0), ("b", 20.0)):
        ctx.stage(label)
        for step in range(3):
            ctx.on_step(step, 2)
            clock[0] += sps if step < 2 else 5.0
    ctx.stage("c")
    own = job.progress["measured"]["avatar:k:480p"]
    assert own["sps"] == pytest.approx(15.0) and own["overhead"] == pytest.approx(5.0)
