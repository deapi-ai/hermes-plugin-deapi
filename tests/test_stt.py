"""Speech-to-text backend: upload, language hint, result parsing, error envelope (never raises)."""

from __future__ import annotations

import json

import pytest

from conftest import REQUEST_ID, FakeResponse, catalog_page, job, stt_provider, submitted

OGG = b"OggS" + b"\x00" * 60
CT2_RESULT = json.dumps({"text": " Hello from a voice note. ", "language": "en", "ts_level": None,
                         "diarization_available": True, "segments": []})


@pytest.fixture
def provider():
    return stt_provider.DeapiTranscriptionProvider()


@pytest.fixture
def voice_note(tmp_path):
    path = tmp_path / "voice.ogg"
    path.write_bytes(OGG)
    return str(path)


def ok_routes(http, final=None):
    http.add("GET", "/models", catalog_page())
    http.add("POST", "/audio/transcriptions", submitted())
    http.add("GET", f"/jobs/{REQUEST_ID}", job("processing"),
             final or job("done", result=CT2_RESULT, result_url=None))


def test_upload_and_inline_json_result(http, provider, voice_note):
    ok_routes(http)
    result = provider.transcribe(voice_note, language="en-US")
    assert result == {"success": True, "transcript": "Hello from a voice note.", "provider": "deapi",
                      "model": "WhisperLargeV3Ct2", "request_id": REQUEST_ID, "cost_usd": 0.0021,
                      "cost_is_estimate": False, "language": "en"}
    post = http.posts()[0]
    assert post["path"] == "/audio/transcriptions" and post["json"] is None
    assert post["data"] == {"model": "WhisperLargeV3Ct2", "include_ts": "false",
                            "return_result_in_response": "true", "lang": "en"}
    assert post["files"] == [("source_file", ("audio.ogg", OGG, "audio/ogg"))]


def test_no_language_means_auto_detect(http, provider, voice_note):
    ok_routes(http)
    for language in (None, "auto", ""):
        http.calls.clear()
        result = provider.transcribe(voice_note, language=language)
        assert result["success"] and "lang" not in http.posts()[0]["data"] and "language" not in result


def test_plain_text_result_is_taken_as_is(http, provider, voice_note):
    ok_routes(http, final=job("done", result="Plain transcript.\n", result_url=None))
    result = provider.transcribe(voice_note)
    assert result["transcript"] == "Plain transcript." and result["model"] == "WhisperLargeV3Ct2"


def test_result_url_is_downloaded_when_not_inline(http, downloads, provider, voice_note):
    url = "https://results.example/transcript.json"
    downloads.served[url] = CT2_RESULT.encode()
    ok_routes(http, final=job("done", result=None, result_url=url))
    result = provider.transcribe(voice_note)
    assert result["transcript"] == "Hello from a voice note."
    assert downloads.calls == [(url, stt_provider.MAX_TRANSCRIPT_BYTES)]


def test_silence_is_an_empty_success(http, provider, voice_note):
    ok_routes(http, final=job("done", result=json.dumps({"text": "", "segments": []}), result_url=None))
    result = provider.transcribe(voice_note)
    assert result["success"] is True and result["transcript"] == ""


def test_config_model_and_foreign_model_note(http, provider, voice_note, config):
    ok_routes(http)
    config({"stt": {"deapi": {"model": "WhisperLargeV3Ct2"}}})
    assert provider.default_model() == "WhisperLargeV3Ct2"
    assert provider.transcribe(voice_note)["model"] == "WhisperLargeV3Ct2"
    http.calls.clear()
    # Hermes passes stt.deapi.model as ``model``; a model id from another provider falls back.
    config({"stt": {"deapi": {"model": "whisper-1"}}})
    result = provider.transcribe(voice_note, model="whisper-1")
    assert result["model"] == "WhisperLargeV3Ct2" and "'whisper-1' is not in" in result["note"]


def test_language_outside_the_model_list_is_dropped(http, provider, voice_note):
    limited = [dict(m) for m in catalog_page().json()["data"]]
    for model in limited:
        if model["slug"] == "WhisperLargeV3Ct2":
            model["info"] = {**model["info"], "limits": {**model["info"]["limits"], "languages": ["en", "de"]}}
    http.add("GET", "/models", catalog_page(limited))
    http.add("POST", "/audio/transcriptions", submitted())
    http.add("GET", f"/jobs/{REQUEST_ID}", job("done", result=CT2_RESULT, result_url=None))
    result = provider.transcribe(voice_note, language="pl")
    assert result["success"] and "lang" not in http.posts()[0]["data"]
    assert "auto-detected" in result["note"]


@pytest.mark.parametrize("value, expected", [
    ("en", "en"), ("en-US", "en"), ("pt_BR", "pt"), ("PL", "pl"), ("auto", None), ("english", None),
    (None, None), ("", None)])
def test_normalize_language(value, expected):
    assert stt_provider.normalize_language(value) == expected


def test_transcript_text_shapes():
    assert stt_provider.transcript_text(CT2_RESULT) == "Hello from a voice note."
    assert stt_provider.transcript_text("{not json") == "{not json"
    assert stt_provider.transcript_text({"text": "x"}) == "x"
    assert stt_provider.transcript_text(None) == ""


def test_errors_come_back_as_envelopes(http, provider, voice_note, tmp_path, monkeypatch):
    weird = tmp_path / "voice.xyz"
    weird.write_bytes(OGG)
    result = provider.transcribe(str(weird))
    assert result["success"] is False and result["error_type"] == "unsupported_format"
    big = tmp_path / "big.wav"
    big.write_bytes(b"\x00" * (stt_provider.MAX_AUDIO_BYTES + 1))
    assert provider.transcribe(str(big))["error_type"] == "source_too_large"
    assert provider.transcribe(str(tmp_path / "missing.ogg"))["error_type"] == "invalid_file"
    assert http.calls == []
    monkeypatch.delenv("DEAPI_API_KEY")
    result = provider.transcribe(voice_note)
    assert result == {"success": False, "transcript": "", "provider": "deapi", "error_type": "auth_required",
                      "model": "", "error": result["error"]}
    assert "DEAPI_API_KEY" in result["error"]


def test_api_errors_and_failed_jobs(http, provider, voice_note):
    http.add("GET", "/models", catalog_page())
    http.add("POST", "/audio/transcriptions",
             FakeResponse(422, {"message": "Insufficient balance.", "code": "insufficient_balance"}))
    result = provider.transcribe(voice_note)
    assert result["success"] is False and result["error_type"] == "insufficient_balance"
    assert result["transcript"] == ""

    http.routes[("POST", "/audio/transcriptions")] = [submitted()]
    http.add("GET", f"/jobs/{REQUEST_ID}", job("error", error_reason="SOURCE_UNPROCESSABLE", retryable=False))
    result = provider.transcribe(voice_note)
    assert result["error_type"] == "job_failed" and "SOURCE_UNPROCESSABLE" in result["error"]
    assert result["request_id"] == REQUEST_ID


def test_unexpected_exceptions_never_escape(http, provider, voice_note, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(stt_provider.client, "fetch_models", boom)
    result = provider.transcribe(voice_note)
    assert result["success"] is False and result["error_type"] == "api_error"


def test_picker_rows(http, provider):
    http.add("GET", "/models", catalog_page())
    rows = provider.list_models()
    assert [r["id"] for r in rows] == ["WhisperLargeV3Ct2"]
    assert "language hint" in rows[0]["strengths"] and "speaker labels" in rows[0]["strengths"]
    assert provider.default_model() == "WhisperLargeV3Ct2"
    assert provider.streaming_capable is False


# ---------------------------------------------------------------------------- fast (sync) transcription

SYNC_REQUEST_ID = "2fb1dd5e-ea5a-4175-aae9-24e16faaac3f"
TOO_LONG = ("The audio is 66.0 s long; synchronous transcription takes up to 60 s. "
            "Use /api/v2/audio/transcriptions for longer audio.")


def synced(text: str = " Dzień dobry. ", **extra) -> FakeResponse:
    return FakeResponse(200, {"data": {"request_id": SYNC_REQUEST_ID, "transcription": text, "duration": 9.528,
                                       "language": "pl", "price": 0.003812, **extra}})


@pytest.fixture(autouse=True)
def no_sync_memory():
    stt_provider.clear_sync_state()
    yield
    stt_provider.clear_sync_state()


@pytest.fixture
def sync_on(config):
    config({"stt": {"deapi": {"sync": True}}})


def paths(http):
    return [(c["method"], c["path"]) for c in http.calls]


def test_fast_transcription_is_off_by_default(http, provider, voice_note):
    ok_routes(http)
    assert provider.transcribe(voice_note)["success"]
    assert ("POST", "/audio/transcriptions/sync") not in paths(http)


def test_fast_transcription_answers_in_one_request(http, provider, voice_note, sync_on):
    http.add("POST", "/audio/transcriptions/sync", synced())
    result = provider.transcribe(voice_note, language="en")
    assert result == {"success": True, "transcript": "Dzień dobry.", "provider": "deapi",
                      "model": "FluidSpeechPro", "request_id": SYNC_REQUEST_ID, "cost_usd": 0.003812,
                      "cost_is_estimate": False, "language": "pl"}
    # No catalog, no job, no polling: one POST.
    assert paths(http) == [("POST", "/audio/transcriptions/sync")]
    post = http.posts()[0]
    assert post["data"] == {"model": "FluidSpeechPro"}
    assert post["files"] == [("source_file", ("audio.ogg", OGG, "audio/ogg"))]
    assert post["headers"]["Accept"] == "application/json"


def test_fast_transcription_model_and_string_switch(http, provider, voice_note, config):
    config({"stt": {"deapi": {"sync": "true", "sync_model": "SomeFastModel"}}})
    http.add("POST", "/audio/transcriptions/sync", synced())
    result = provider.transcribe(voice_note)
    assert result["model"] == "SomeFastModel" and http.posts()[0]["data"] == {"model": "SomeFastModel"}


def test_silence_from_fast_transcription_is_an_empty_success(http, provider, voice_note, sync_on):
    http.add("POST", "/audio/transcriptions/sync", synced(""))
    result = provider.transcribe(voice_note)
    assert result["success"] is True and result["transcript"] == ""


def test_too_long_recording_goes_to_regular_transcription(http, provider, voice_note, sync_on):
    http.add("POST", "/audio/transcriptions/sync",
             FakeResponse(422, {"message": TOO_LONG, "errors": {"source_file": [TOO_LONG]}}))
    ok_routes(http)
    result = provider.transcribe(voice_note)
    assert result["success"] is True and result["model"] == "WhisperLargeV3Ct2"
    assert result["transcript"] == "Hello from a voice note."
    # deAPI's own message, which states the current limit, and the fallback.
    assert TOO_LONG in result["note"] and "used regular transcription" in result["note"]
    assert paths(http)[0] == ("POST", "/audio/transcriptions/sync")
    assert ("POST", "/audio/transcriptions") in paths(http)
    # The same upload goes to both endpoints.
    assert http.posts()[0]["files"] == http.posts()[1]["files"]
    # A recording turned down says nothing about the next one: fast transcription is tried again.
    http.calls.clear()
    provider.transcribe(voice_note)
    assert paths(http)[0] == ("POST", "/audio/transcriptions/sync")


@pytest.mark.parametrize("refusal", [
    FakeResponse(404, {"message": "Not Found"}),
    FakeResponse(422, {"message": "This model is not available on your plan.",
                       "errors": {"model": ["This model is not available on your plan."]}}),
], ids=["404", "422-model"])
def test_no_access_falls_back_and_is_remembered(http, provider, voice_note, sync_on, monkeypatch, refusal):
    now = [1000.0]
    monkeypatch.setattr(stt_provider.client, "_clock", lambda: now[0])
    http.add("POST", "/audio/transcriptions/sync", refusal)
    ok_routes(http)
    result = provider.transcribe(voice_note, language="en")
    assert result["success"] is True and result["model"] == "WhisperLargeV3Ct2" and result["language"] == "en"
    assert "not available for this request (HTTP 404 / 422 on model)" in result["note"]
    assert "used regular transcription" in result["note"]

    # The next recordings skip it...
    http.calls.clear()
    assert "note" not in provider.transcribe(voice_note)
    assert ("POST", "/audio/transcriptions/sync") not in paths(http)

    # ...until the account is asked again.
    now[0] += stt_provider.SYNC_UNAVAILABLE_TTL_S
    http.calls.clear()
    provider.transcribe(voice_note)
    assert paths(http)[0] == ("POST", "/audio/transcriptions/sync")


@pytest.mark.parametrize("refusal, error_type", [
    (FakeResponse(422, {"message": "Not enough balance.", "code": "insufficient_balance",
                        "errors": {"balance": ["Not enough balance."]}}), "insufficient_balance"),
    (FakeResponse(401, {"message": "Unauthenticated."}), "auth_error"),
    (FakeResponse(500, {"message": "Server Error"}), "unknown_state"),
], ids=["balance", "auth", "5xx"])
def test_other_refusals_are_reported_not_retried(http, provider, voice_note, sync_on, refusal, error_type):
    http.add("POST", "/audio/transcriptions/sync", refusal)
    result = provider.transcribe(voice_note)
    assert result["success"] is False and result["error_type"] == error_type
    assert result["model"] == "FluidSpeechPro"
    # Nothing else is sent: a second transcription could be billed twice.
    assert paths(http) == [("POST", "/audio/transcriptions/sync")]
    if error_type == "unknown_state":
        assert "the transcription may have been accepted" in result["error"]


def test_an_answer_without_a_transcript_is_an_error(http, provider, voice_note, sync_on):
    http.add("POST", "/audio/transcriptions/sync", FakeResponse(200, {"data": {"request_id": SYNC_REQUEST_ID}}))
    result = provider.transcribe(voice_note)
    assert result["success"] is False and result["error_type"] == "invalid_response"
