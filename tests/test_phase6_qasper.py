"""Phase 6 — offline QASPER loading, chunk building and the builtin fixture.

All datasets here are small synthetic fixtures written into ``tmp_path``. No
dataset is downloaded, no network call is made and the repository ``data/``
tree is never touched (``repo_data_guard`` enforces that).

Strict Python 3.9.6: ``from __future__ import annotations``; no PEP 604 unions
and no lowercase builtin generics at runtime.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.evaluation import qasper
from app.evaluation.metrics import relevant_chunk_ids
from app.evaluation.qasper import (
    QASPER_CHUNK_OVERLAP,
    QASPER_CHUNK_SIZE,
    EvaluationSample,
    build_fixture_chunks,
    builtin_fixture,
    load_qasper_directory,
    load_qasper_fixture,
)
from app.ingestion.chunker import Chunk

pytestmark = pytest.mark.usefixtures("repo_data_guard")

SOLAR_SENTENCE = (
    "The champion device reached 21.4 percent power conversion efficiency."
)
PASSIVATION_SENTENCE = (
    "A thin layer of phenethylammonium bromide passivated the perovskite surface."
)

PAPER_PAYLOAD = {
    "paper-1": {
        "title": "Passivation strategies",
        "qas": [
            {
                "question_id": "q1",
                "question": "What power conversion efficiency did the champion device reach?",
                "answers": [
                    {
                        "annotation_id": "a1",
                        "answer": {
                            "free_form_answer": "21.4 percent",
                            "extractive_spans": ["21.4 percent"],
                            "yes_no": False,
                            "unanswerable": False,
                        },
                    }
                ],
                "evidence": [[SOLAR_SENTENCE, PASSIVATION_SENTENCE]],
                "unanswerable": False,
            },
            {
                "question_id": "q2",
                "question": "Was the device measured in ambient air?",
                "answers": [],
                "evidence": [],
                "unanswerable": True,
            },
            {
                "question_id": "q3",
                "question": "Which layer passivated the surface?",
                "answers": [{"answer": {"free_text": ""}}],
                "evidence": [],
                "unanswerable": False,
            },
            {
                "question_id": "q4",
                "question": "What was the measured series resistance?",
                "answers": [
                    {
                        "answer": {
                            "free_form_answer": "",
                            "extractive_spans": ["1.2 ohm square centimetre"],
                            "yes_no": False,
                        }
                    }
                ],
                "evidence": [["Series resistance was 1.2 ohm square centimetre."]],
                "unanswerable": False,
            },
        ],
    }
}

SAMPLES_PAYLOAD = {
    "samples": [
        {
            "sample_id": "coastal-1",
            "query": "How much did the living shoreline reduce retreat?",
            "answers": ["45 percent"],
            "evidence_texts": ["The living shoreline reduced shoreline retreat by 45 percent."],
            "paper_id": "coastal-2023",
            "question_id": "q1",
        },
        {
            "sample_id": "coastal-2",
            "query": "This one is unanswerable",
            "answers": ["ignored"],
            "evidence_texts": [],
            "unanswerable": True,
        },
        {
            "sample_id": "coastal-3",
            "query": "This one has no gold answer",
            "answers": [],
            "evidence_texts": [],
        },
    ]
}


def _write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _long_text(word_count: int = 1200) -> str:
    return " ".join("t{0}".format(index) for index in range(word_count))


def _shared_suffix_prefix_len(previous: str, following: str) -> int:
    """Longest ``k`` with ``previous`` ending in ``following[:k]``."""
    left = previous.rstrip()
    right = following.lstrip()
    for k in range(min(len(left), len(right)), 0, -1):
        if left.endswith(right[:k]):
            return k
    return 0


# ── QASPER paper layout ────────────────────────────────────────────
def test_load_qasper_fixture_parses_paper_layout_and_skips_unanswerable(tmp_path):
    path = _write(tmp_path / "papers" / "papers.json", PAPER_PAYLOAD)

    samples = load_qasper_fixture(path)

    by_id = {sample.sample_id: sample for sample in samples}
    # q2 is unanswerable, q3 has no non-empty answer: both are skipped.
    assert set(by_id) == {"paper-1:q1", "paper-1:q4"}

    first = by_id["paper-1:q1"]
    assert first.query == PAPER_PAYLOAD["paper-1"]["qas"][0]["question"]
    assert first.paper_id == "paper-1"
    assert first.question_id == "q1"
    assert first.answers == ["21.4 percent"]
    assert first.evidence_texts == [SOLAR_SENTENCE, PASSIVATION_SENTENCE]
    assert all(isinstance(sample, EvaluationSample) for sample in samples)

    # Extractive spans are harvested as answers too.
    assert by_id["paper-1:q4"].answers == ["1.2 ohm square centimetre"]


def test_load_qasper_fixture_parses_samples_layout(tmp_path):
    path = _write(tmp_path / "papers" / "samples.json", SAMPLES_PAYLOAD)

    samples = load_qasper_fixture(path)

    assert len(samples) == 1
    assert samples[0].sample_id == "coastal-1"
    assert samples[0].query.startswith("How much did the living shoreline")
    assert samples[0].answers == ["45 percent"]
    assert samples[0].paper_id == "coastal-2023"
    assert samples[0].evidence_texts == [
        "The living shoreline reduced shoreline retreat by 45 percent."
    ]


def test_load_qasper_fixture_accepts_a_bare_list(tmp_path):
    payload = [
        {"query": "What is measured?", "answers": ["Accuracy"], "evidence_texts": ["v"]},
        {"query": "", "answers": ["skipped"], "evidence_texts": []},
    ]
    path = _write(tmp_path / "papers" / "list.json", payload)

    samples = load_qasper_fixture(path)

    assert len(samples) == 1
    assert samples[0].query == "What is measured?"
    assert samples[0].answers == ["Accuracy"]


def test_load_qasper_fixture_errors_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_qasper_fixture(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_qasper_fixture(broken)
    assert "Invalid JSON" in str(excinfo.value)


# ── QASPER directory loading ───────────────────────────────────────
def test_load_qasper_directory_reads_every_json_file(tmp_path):
    directory = tmp_path / "qasper"
    _write(directory / "a_papers.json", PAPER_PAYLOAD)
    _write(directory / "b_samples.json", SAMPLES_PAYLOAD)
    (directory / "notes.txt").write_text("ignored", encoding="utf-8")

    samples = load_qasper_directory(directory)

    # 2 answerable paper questions + 1 answerable sample; sorted file order.
    assert [sample.sample_id for sample in samples] == [
        "paper-1:q1",
        "paper-1:q4",
        "coastal-1",
    ]
    assert samples == load_qasper_directory(directory)


def test_load_qasper_directory_rejects_missing_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_qasper_directory(tmp_path / "nope")

    file_path = tmp_path / "a_file.json"
    file_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_qasper_directory(file_path)


# ── Chunk building ─────────────────────────────────────────────────
def test_build_fixture_chunks_honours_the_512_64_configuration():
    assert QASPER_CHUNK_SIZE == 512
    assert QASPER_CHUNK_OVERLAP == 64

    papers = {"solar-2024": {"body": _long_text()}}
    default_chunks = build_fixture_chunks(papers)
    explicit_chunks = build_fixture_chunks(papers, chunk_size=512, chunk_overlap=64)
    narrow_chunks = build_fixture_chunks(papers, chunk_size=128, chunk_overlap=16)

    assert default_chunks
    assert [chunk.model_dump() for chunk in default_chunks] == [
        chunk.model_dump() for chunk in explicit_chunks
    ]

    # A smaller window must yield strictly more chunks for the same text.
    assert len(narrow_chunks) > len(default_chunks)

    for chunks in (default_chunks, explicit_chunks, narrow_chunks):
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
        assert all(chunk.token_count > 0 for chunk in chunks)
        assert [chunk.chunk_id for chunk in chunks] == [
            "solar-2024_chunk_{0}".format(index) for index in range(len(chunks))
        ]
        assert {chunk.doc_id for chunk in chunks} == {"solar-2024"}
        assert {chunk.doc_filename for chunk in chunks} == {"solar-2024.txt"}

    # Consecutive chunks really overlap: the head of the next chunk repeats the
    # tail of the previous one, and the 64-token overlap is larger than the
    # 16-token overlap.
    default_overlap = [
        _shared_suffix_prefix_len(
            default_chunks[index].text, default_chunks[index + 1].text
        )
        for index in range(len(default_chunks) - 1)
    ]
    narrow_overlap = [
        _shared_suffix_prefix_len(
            narrow_chunks[index].text, narrow_chunks[index + 1].text
        )
        for index in range(len(narrow_chunks) - 1)
    ]
    assert default_overlap and all(value > 0 for value in default_overlap)
    assert narrow_overlap and all(value > 0 for value in narrow_overlap)
    assert min(default_overlap) > max(narrow_overlap)


def test_build_fixture_chunks_accepts_samples_and_tuples():
    sample = EvaluationSample(
        sample_id="solar-2024:q1",
        query="What efficiency was reached?",
        answers=["21.4 percent"],
        evidence_texts=[SOLAR_SENTENCE],
        paper_id="solar-2024",
        question_id="q1",
    )

    from_samples = build_fixture_chunks([sample])
    assert from_samples
    assert {chunk.doc_id for chunk in from_samples} == {"solar-2024"}
    assert SOLAR_SENTENCE.split()[0] in from_samples[0].text

    from_tuples = build_fixture_chunks([("coastal-2023", SOLAR_SENTENCE)])
    assert from_tuples
    assert {chunk.doc_id for chunk in from_tuples} == {"coastal-2023"}

    assert build_fixture_chunks([]) == []
    assert build_fixture_chunks({"empty": {"body": "   "}}) == []


# ── Built-in fixture ───────────────────────────────────────────────
def test_builtin_fixture_is_a_small_answerable_corpus():
    samples, chunks = builtin_fixture()

    assert len(samples) >= 4
    assert len(chunks) >= 2
    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert all(chunk.token_count > 0 for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    # The paper configuration (512-token windows) is what produced the corpus.
    assert max(chunk.token_count for chunk in chunks) == QASPER_CHUNK_SIZE

    chunk_ids = {chunk.chunk_id for chunk in chunks}
    sample_ids = [sample.sample_id for sample in samples]
    assert len(set(sample_ids)) == len(sample_ids)

    for sample in samples:
        assert sample.query.strip()
        assert sample.answers
        assert sample.evidence_texts
        # Gold evidence must resolve to real chunk ids (verbatim substrings).
        matched = relevant_chunk_ids(sample.evidence_texts, chunks)
        assert matched, sample.sample_id
        assert set(matched) <= chunk_ids


def test_builtin_fixture_is_deterministic_and_needs_no_io(monkeypatch):
    socket_connect = socket.socket.connect

    def refuse_network(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("builtin_fixture must not open a network connection")

    def refuse_read(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("builtin_fixture must not read a dataset file")

    first_samples, first_chunks = builtin_fixture()

    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setattr(qasper, "_read_json", refuse_read)

    second_samples, second_chunks = builtin_fixture()

    assert [sample.sample_id for sample in first_samples] == [
        sample.sample_id for sample in second_samples
    ]
    assert [(chunk.chunk_id, chunk.text) for chunk in first_chunks] == [
        (chunk.chunk_id, chunk.text) for chunk in second_chunks
    ]
    assert socket.socket.connect is refuse_network
    # Restore the original attribute for the rest of the suite.
    monkeypatch.setattr(socket.socket, "connect", socket_connect)


def test_builtin_fixture_chunks_are_document_ordered():
    _, chunks = builtin_fixture()

    by_doc: Dict[str, List[int]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk.position)
    assert len(by_doc) >= 2
    for doc_id, positions in by_doc.items():
        assert positions == sorted(positions), doc_id
        assert positions == list(range(len(positions))), doc_id
