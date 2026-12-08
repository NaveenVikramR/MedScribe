"""
PHI guards. These tests FAIL if raw note text reaches a log record, if
identifiers leave the process unredacted, or if local-only mode lets a
network client start.
"""

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

NAME, PHONE, MRN, DOB = "Rosalind Featherstonehaugh", "415-555-0199", "MRN: QX88213", "04/12/1951"
SENTENCE = "she mentioned the blue heron by the quarry"
GARBLED = "atorvastatn"
TRANSCRIPT = (
    f"Patient name: {NAME}. DOB {DOB}. {MRN}. Phone {PHONE}. "
    f"Patient: I take {GARBLED} 20 mg every night and Lisinopril 10 mg; {SENTENCE}."
)
FORBIDDEN = [NAME, "Featherstonehaugh", PHONE, "QX88213", DOB, SENTENCE, GARBLED, "blue heron"]


def _assert_clean(text: str):
    leaked = [f for f in FORBIDDEN if f.lower() in text.lower()]
    assert not leaked, f"note text reached the log/output: {leaked}"


@pytest.fixture
def all_logs(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


# ── 1. Offline correction path ───────────────────────────────────────────────

def test_local_correction_logs_no_note_text(all_logs, monkeypatch):
    monkeypatch.setenv("MEDSCRIBE_LOCAL_ONLY", "1")
    from backend.correction.service import correct_transcript
    res = correct_transcript(TRANSCRIPT)
    assert res.candidates_extracted > 0          # it really ran
    _assert_clean(all_logs.text)


# ── 2. Groq extractor path (fake client): outbound redaction + clean errors ─

class _FakeGroq:
    def __init__(self, content):
        self.sent = []
        self._content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))])


def test_groq_extractor_redacts_outbound_and_logs_nothing(all_logs, monkeypatch):
    monkeypatch.delenv("MEDSCRIBE_LOCAL_ONLY", raising=False)
    from backend.correction import extractor
    fake = _FakeGroq(json.dumps({"candidates": [
        {"raw_term": GARBLED, "normalized_term": "atorvastatin", "category": "medication", "confidence": 0.9},
        {"raw_term": "not in the text at all", "normalized_term": "x", "category": "unknown", "confidence": 0.1},
    ]}))
    monkeypatch.setattr(extractor, "_client", fake)
    out = extractor.extract_medical_candidates(TRANSCRIPT)
    assert [c.raw_term for c in out] == [GARBLED]   # validated against the ORIGINAL transcript
    sent = json.dumps(fake.sent)
    for ident in (NAME, PHONE, "QX88213", DOB):
        assert ident not in sent, f"identifier left the process: {ident}"
    assert GARBLED in sent                            # clinical content is still sent
    _assert_clean(all_logs.text)


def test_groq_parse_error_does_not_echo_response(all_logs, monkeypatch):
    monkeypatch.delenv("MEDSCRIBE_LOCAL_ONLY", raising=False)
    from backend.correction import extractor
    monkeypatch.setattr(extractor, "_client", _FakeGroq("not json: " + TRANSCRIPT))
    with pytest.raises(ValueError) as ei:
        extractor.extract_medical_candidates(TRANSCRIPT)
    _assert_clean(str(ei.value))
    _assert_clean(all_logs.text)


def test_soap_structurer_and_generator_do_not_log_content(all_logs, monkeypatch):
    monkeypatch.delenv("MEDSCRIBE_LOCAL_ONLY", raising=False)
    from backend.soap import generator, structurer
    monkeypatch.setattr(structurer, "_client", _FakeGroq("garbage " + TRANSCRIPT))
    with pytest.raises(ValueError) as ei:
        structurer.structure_transcript(TRANSCRIPT)
    _assert_clean(str(ei.value))
    assert NAME not in json.dumps(structurer._client.sent)
    generator._patch_missing_facts({"plan": "x"}, {"plan": [SENTENCE, GARBLED]})
    _assert_clean(all_logs.text)


# ── 3. Retrieval never logs the query ───────────────────────────────────────

def test_retrieval_does_not_log_query(all_logs, monkeypatch):
    from contextlib import contextmanager

    from backend.rag import retrieve as r

    class _Cur:
        def execute(self, *a):
            pass

        def fetchall(self):
            return [("MED01001", "Atorvastatin", "Medication", 0.93, "canonical_name", "Atorvastatin", None)]

    @contextmanager
    def fake_cursor(commit=False):
        yield _Cur()

    monkeypatch.setattr(r, "db_cursor", fake_cursor)
    monkeypatch.setattr(r, "embed_text", lambda q: [0.0] * 384)
    r.retrieve_medical_terms(GARBLED + " " + SENTENCE, top_k=3)
    _assert_clean(all_logs.text)


# ── 4. Local-only mode blocks every network client ──────────────────────────

def test_local_only_blocks_groq_clients(monkeypatch):
    monkeypatch.setenv("MEDSCRIBE_LOCAL_ONLY", "1")
    from backend.correction import extractor
    from backend.privacy.config import OutboundBlocked, prepare_outbound
    from backend.soap import generator, structurer
    for mod in (extractor, structurer, generator):
        monkeypatch.setattr(mod, "_client", None)
        with pytest.raises(OutboundBlocked):
            mod._get_client()
    with pytest.raises(OutboundBlocked):
        prepare_outbound("anything", "groq")


def test_local_only_correction_never_constructs_a_groq_client(monkeypatch):
    # A stand-in `groq` module whose client constructor fails the test. It replaces
    # the real package if installed, and also lets the test run without it
    # (requirements-eval.txt does not install groq).
    import sys
    import types
    monkeypatch.setenv("MEDSCRIBE_LOCAL_ONLY", "1")

    def boom(*a, **k):
        raise AssertionError("Groq client constructed in local-only mode")
    fake = types.ModuleType("groq")
    fake.Groq = boom
    monkeypatch.setitem(sys.modules, "groq", fake)
    from backend.correction.service import correct_transcript
    correct_transcript(TRANSCRIPT)


# ── 5. Audit DB, log filter ─────────────────────────────────────────────────

def test_audit_db_does_not_store_transcript_by_default(tmp_path, monkeypatch):
    from backend.correction.models import CandidateAudit
    from backend.extraction.audit_log import fetch_all, log_audit_entries
    monkeypatch.delenv("MEDSCRIBE_AUDIT_STORE_TRANSCRIPT", raising=False)
    db = tmp_path / "a.sqlite3"
    log_audit_entries("local", [CandidateAudit(raw_term=GARBLED, action="flagged", similarity=0.8)],
                      transcript_id="t", transcript_text=TRANSCRIPT, db_path=db)
    assert fetch_all(db)[0]["transcript_text"] is None
    monkeypatch.setenv("MEDSCRIBE_AUDIT_STORE_TRANSCRIPT", "1")
    log_audit_entries("local", [CandidateAudit(raw_term=GARBLED, action="flagged", similarity=0.8)],
                      transcript_id="t2", transcript_text=TRANSCRIPT, db_path=db)
    stored = fetch_all(db)[1]["transcript_text"]
    assert NAME not in stored and PHONE not in stored and DOB not in stored


def test_redacting_filter_strips_identifiers_and_exception_text():
    from backend.privacy.safe_logging import RedactingFilter
    try:
        raise ValueError(TRANSCRIPT)
    except ValueError:
        import sys
        rec = logging.LogRecord("x", logging.ERROR, __file__, 1, "call %s at %s", (NAME.split()[0] and "Dr. " + NAME, PHONE),
                                sys.exc_info())
    RedactingFilter().filter(rec)
    out = rec.getMessage()
    assert PHONE not in out and "Featherstonehaugh" not in out and rec.exc_info is None


def test_redaction_keeps_clinical_content():
    from backend.privacy.redaction import redact
    t = "Patient: Sulfa, I think. Patient: I take Warfarin 5 mg. Follow up in 4-6 weeks, labs in April. HTN."
    assert redact(t).text == t


# ── 6. Static guard: no logging call is handed transcript-derived variables ─

SENSITIVE = {"transcript", "raw_transcript", "corrected_transcript", "transcript_text", "raw_term",
             "normalized_term", "query", "text", "text_content", "raw_content", "original_term",
             "corrected_term", "structure_json", "outbound", "texts", "raw", "content"}
LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


def _sensitive_refs(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "type"):
        return []
    if isinstance(node, ast.Name) and node.id in SENSITIVE:
        return [node.id]
    if isinstance(node, ast.Attribute) and node.attr in SENSITIVE:
        return [node.attr]
    found = []
    for child in ast.iter_child_nodes(node):
        found += _sensitive_refs(child)
    return found


def test_no_logging_call_receives_note_text():
    offenders = []
    for path in (ROOT / "backend").rglob("*.py"):
        if path.name.startswith("test_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in LOG_METHODS
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ("log", "logger", "logging")):
                fmt = node.args[:1] if node.args and not isinstance(node.args[0], ast.Constant) else []
                for arg in fmt + node.args[1:] + [k.value for k in node.keywords]:
                    refs = _sensitive_refs(arg)
                    if refs:
                        offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {refs}")
    assert not offenders, "logging calls that may emit note text:\n" + "\n".join(offenders)
