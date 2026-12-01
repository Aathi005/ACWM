"""Phase-2: real FAISSVectorStore (faiss.IndexFlatIP + L2-normalised float32 cosine).

Small deterministic numpy.float32 fixtures only; no paid APIs; no network;
all persistence under pytest ``tmp_path``. Strict Python 3.9.6: ``Optional``/
``Union``/``List``/``Dict`` from ``typing``; no ``X | Y``; no builtin generics.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pytest

from app.ingestion.chunker import Chunk
from app.vector_store.base import ChunkMetadata, VectorStore
from app.vector_store.faiss_store import FAISSVectorStore, metadata_from_chunk

DIM = 4
REQUIRED_RECORD_KEYS = {
    "doc_id",
    "chunk_id",
    "position",
    "page_num",
    "token_count",
    "section",
    "doc_filename",
    "text",
    "chunk_index",
    "page",
}


def _f32(rows: Any) -> np.ndarray:
    """Deterministic float32 array."""
    return np.asarray(rows, dtype=np.float32)


def _meta(chunk_id: str, **kw: Any) -> ChunkMetadata:
    base: Dict[str, Any] = dict(
        chunk_id=chunk_id,
        doc_id="doc1",
        doc_filename="doc.txt",
        chunk_index=0,
        page=None,
        token_count=0,
        section=None,
        text="",
    )
    base.update(kw)
    return ChunkMetadata(**base)


def _store(tmp_path: Any, name: str = "vs", dimension: int = DIM) -> FAISSVectorStore:
    return FAISSVectorStore(dimension=dimension, store_path=tmp_path / name)


# Four orthogonal basis vectors + one near-"a" vector for cosine ordering.
_EMB4 = _f32(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
_IDS4 = ["a", "b", "c", "d"]


# ----------------------------------------------------------------------
# Protocol + construction
# ----------------------------------------------------------------------

def test_isinstance_vector_store_runtime_protocol(tmp_path: Any) -> None:
    store = _store(tmp_path)
    assert isinstance(store, VectorStore) is True
    assert store.dimension == DIM


def test_dimension_honored(tmp_path: Any) -> None:
    assert _store(tmp_path, dimension=7).dimension == 7
    assert _store(tmp_path, dimension=1).dimension == 1


# ----------------------------------------------------------------------
# add / build / search: cosine order + scores
# ----------------------------------------------------------------------

def test_build_index_add_search_cosine_order_and_scores(tmp_path: Any) -> None:
    store = _store(tmp_path)
    emb = _f32(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    ids = ["a", "b", "c", "d"]
    store.build_index(emb, ids)
    assert store.index_size == 4

    matches = store.search(_f32([1.0, 0.0, 0.0, 0.0]), top_k=10)
    assert len(matches) == 4
    scores = [m.score for m in matches]
    assert scores == sorted(scores, reverse=True)

    # self-match ~= 1.0, first
    assert matches[0].chunk_id == "a"
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)
    # near "a" ranks above orthogonal ones
    assert matches[1].chunk_id == "b"
    # orthogonal ~= 0.0
    orth = {m.chunk_id: m.score for m in matches}
    assert orth["c"] == pytest.approx(0.0, abs=1e-6)
    assert orth["d"] == pytest.approx(0.0, abs=1e-6)

    # position == rank
    assert [m.position for m in matches] == list(range(4))

    # query input need not be pre-normalised; self-match still ~= 1.0
    m2 = store.search(_f32([2.0, 0.0, 0.0, 0.0]), top_k=1)
    assert m2[0].chunk_id == "a"
    assert m2[0].score == pytest.approx(1.0, abs=1e-5)


def test_self_match_one_orthogonal_zero(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)
    for cid in _IDS4:
        own = store.search(store.get_vector(cid), top_k=1)  # type: ignore[arg-type]
        assert own[0].chunk_id == cid
        assert own[0].score == pytest.approx(1.0, abs=1e-5)
    # "a" orthogonal to "b"
    res = {m.chunk_id: m.score for m in store.search(_f32([1, 0, 0, 0]), top_k=4)}
    assert res["b"] == pytest.approx(0.0, abs=1e-6)


def test_top_k_clamps_to_ntotal_and_empty(tmp_path: Any) -> None:
    store = _store(tmp_path)
    assert store.search(_f32([1, 0, 0, 0]), top_k=5) == []  # empty index

    store.build_index(_EMB4, _IDS4)
    assert len(store.search(_f32([1, 0, 0, 0]), top_k=1)) == 1
    assert len(store.search(_f32([1, 0, 0, 0]), top_k=3)) == 3
    assert len(store.search(_f32([1, 0, 0, 0]), top_k=4)) == 4
    assert len(store.search(_f32([1, 0, 0, 0]), top_k=100)) == 4  # clamp
    assert store.search(_f32([1, 0, 0, 0]), top_k=0) == []
    # position contiguous 0..k-1
    got = store.search(_f32([1, 0, 0, 0]), top_k=3)
    assert [m.position for m in got] == [0, 1, 2]


def test_metadata_attached_to_matches(tmp_path: Any) -> None:
    store = _store(tmp_path)
    meta = _meta(
        "a",
        doc_id="docX",
        doc_filename="file.txt",
        chunk_index=3,
        page=7,
        token_count=42,
        section="intro",
        text="hello world",
    )
    store.build_index(_f32([[1, 0, 0, 0]]), ["a"], metadata=[meta])
    m = store.search(_f32([1, 0, 0, 0]), top_k=1)[0]
    assert m.metadata.chunk_id == "a"
    assert m.metadata.doc_id == "docX"
    assert m.metadata.doc_filename == "file.txt"
    assert m.metadata.chunk_index == 3
    assert m.metadata.page == 7
    assert m.metadata.token_count == 42
    assert m.metadata.section == "intro"
    assert m.metadata.text == "hello world"


def test_metadata_optional_none_and_dict_forms(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)  # metadata=None default
    assert store.search(_f32([1, 0, 0, 0]), top_k=1)[0].metadata.chunk_id == "a"

    store2 = _store(tmp_path, name="vs2")
    store2.build_index(
        _EMB4,
        _IDS4,
        metadata={"a": _meta("a", doc_id="dd", text="x")},  # Dict form
    )
    assert store2.get_metadata("a").doc_id == "dd"  # type: ignore[union-attr]
    # unspecified ids fall back to defaults
    assert store2.get_metadata("b").doc_id == ""  # type: ignore[union-attr]


def test_add_vectors_appends_and_extends(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_f32([[1, 0, 0, 0], [0, 1, 0, 0]]), ["a", "b"])
    assert store.index_size == 2
    store.add_vectors(_f32([[0, 0, 1, 0]]), ["c"])
    assert store.index_size == 3
    assert store.chunk_ids == ["a", "b", "c"]
    assert store.search(_f32([0, 0, 1, 0]), top_k=1)[0].chunk_id == "c"
    # appended vectors are L2-normalised too
    assert np.linalg.norm(store.get_vector("c")) == pytest.approx(1.0, abs=1e-5)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# remove / rebuild
# ----------------------------------------------------------------------

def test_remove_vectors_clean_rebuild_keeps_others_ordered(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)
    assert store.index_size == 4

    store.remove_vectors(["b"])
    assert store.index_size == 3
    assert store.chunk_ids == ["a", "c", "d"]  # ordered, clean rebuild
    assert store.get_vector("b") is None
    assert "b" not in {m.chunk_id for m in store.search(_f32([1, 0, 0, 0]), top_k=4)}
    # others still searchable; "a" (self-match) first, rest present
    rest = [m.chunk_id for m in store.search(_f32([1, 0, 0, 0]), top_k=3)]
    assert rest[0] == "a"
    assert sorted(rest) == ["a", "c", "d"]

    # unknown ids are no-ops
    before = list(store.chunk_ids)
    store.remove_vectors(["zzz", "nope"])
    assert store.index_size == 3
    assert store.chunk_ids == before
    store.remove_vectors([])
    assert store.index_size == 3


def test_remove_vectors_multiple_and_all(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)
    store.remove_vectors(["a", "c"])
    assert store.chunk_ids == ["b", "d"]
    assert store.index_size == 2
    store.remove_vectors(["b", "d"])
    assert store.index_size == 0
    assert store.search(_f32([1, 0, 0, 0]), top_k=4) == []


def test_rebuild_index_replaces(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)
    new = _f32([[1, 0, 0, 0], [0, 1, 0, 0]])
    store.rebuild_index(new, ["x", "y"])
    assert store.index_size == 2
    assert store.chunk_ids == ["x", "y"]
    assert store.get_vector("a") is None
    assert set(m.chunk_id for m in store.search(_f32([1, 0, 0, 0]), top_k=4)) == {"x", "y"}


# ----------------------------------------------------------------------
# empty-index invariants
# ----------------------------------------------------------------------

def test_empty_index_invariants_fresh_and_cleared(tmp_path: Any) -> None:
    for store in (_store(tmp_path, name="fresh"), _store(tmp_path, name="cleared")):
        if store.store_path.name == "cleared":
            store.build_index(_EMB4, _IDS4)
            store.clear()
        assert store.index_size == 0
        assert store.search(_f32([1, 0, 0, 0]), top_k=5) == []
        assert store.get_vector("a") is None
        gv = store.get_vectors([])
        assert gv.shape == (0, DIM)
        assert gv.dtype == np.float32
        assert store.pairwise_similarity("a", "b") == 0.0
        assert store.chunk_ids == []


# ----------------------------------------------------------------------
# get_vector / get_vectors
# ----------------------------------------------------------------------

def test_get_vector_known_normalized_copy_none_unknown_mutation_safe(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_f32([[3.0, 4.0, 0.0, 0.0]]), ["a"])  # not unit norm input
    v = store.get_vector("a")
    assert v is not None
    assert v.dtype == np.float32
    assert v.shape == (DIM,)
    # stored L2-normalised: [3,4,0,0]/5 == [0.6,0.8,0,0]
    assert np.allclose(v, _f32([0.6, 0.8, 0.0, 0.0]), atol=1e-6)
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)

    snapshot = v.copy()
    v[:] = 999.0  # mutate returned copy
    again = store.get_vector("a")
    assert np.allclose(again, snapshot, atol=1e-6)  # unaffected by mutation
    assert store.get_vector("unknown") is None


def test_get_vectors_order_preserving_empty_unknown(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_EMB4, _IDS4)
    got = store.get_vectors(["c", "a", "d", "b"])
    assert got.shape == (4, DIM)
    assert got.dtype == np.float32
    # order matches requested chunk_ids
    assert np.allclose(got[0], _f32([0, 0, 1, 0]))  # c
    assert np.allclose(got[1], _f32([1, 0, 0, 0]))  # a
    assert np.allclose(got[2], _f32([0, 0, 0, 1]))  # d
    assert np.allclose(got[3], _f32([0, 1, 0, 0]))  # b

    empty = store.get_vectors([])
    assert empty.shape == (0, DIM)
    assert empty.dtype == np.float32

    with pytest.raises(KeyError):
        store.get_vectors(["a", "missing"])


# ----------------------------------------------------------------------
# pairwise_similarity
# ----------------------------------------------------------------------

def test_pairwise_similarity_self_orthogonal_symmetric_unknown(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(
        _f32([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]]),
        ["a", "b", "c", "d"],
    )
    assert store.pairwise_similarity("a", "a") == pytest.approx(1.0, abs=1e-5)
    assert store.pairwise_similarity("c", "c") == pytest.approx(1.0, abs=1e-5)
    # orthogonal
    assert store.pairwise_similarity("a", "b") == pytest.approx(0.0, abs=1e-6)
    assert store.pairwise_similarity("a", "d") == pytest.approx(0.0, abs=1e-6)
    # symmetric
    assert store.pairwise_similarity("a", "c") == pytest.approx(
        store.pairwise_similarity("c", "a"), abs=1e-6
    )
    # "a"·"c" == 1/sqrt(2) on stored normalised vectors
    assert store.pairwise_similarity("a", "c") == pytest.approx(2 ** -0.5, abs=1e-5)
    # unknown / empty
    assert store.pairwise_similarity("a", "nope") == 0.0
    assert store.pairwise_similarity("nope", "a") == 0.0
    assert store.pairwise_similarity("nope", "nope") == 0.0


def test_pairwise_similarity_uses_stored_vectors_no_reembed(tmp_path: Any) -> None:
    store = _store(tmp_path)
    store.build_index(_f32([[1, 0, 0, 0], [1, 1, 0, 0]]), ["a", "c"])
    va = store.get_vector("a")
    vc = store.get_vector("c")
    assert va is not None and vc is not None
    manual = float(np.dot(va, vc) / (np.linalg.norm(va) * np.linalg.norm(vc)))
    assert store.pairwise_similarity("a", "c") == pytest.approx(manual, abs=1e-6)


# ----------------------------------------------------------------------
# persistence
# ----------------------------------------------------------------------

def test_save_and_reload_persistence_roundtrip(tmp_path: Any) -> None:
    d = tmp_path / "store"
    store = FAISSVectorStore(dimension=DIM, store_path=d)
    emb = _f32([[1, 0, 0, 0], [0, 2, 0, 0]])
    ids = ["a", "b"]
    metas = [
        _meta(
            "a", doc_id="docA", doc_filename="a.txt", chunk_index=0,
            page=1, token_count=11, section="intro", text="alpha text",
        ),
        _meta(
            "b", doc_id="docA", doc_filename="a.txt", chunk_index=1,
            page=2, token_count=22, section=None, text="beta text",
        ),
    ]
    store.build_index(emb, ids, metadata=metas)

    before = store.search(_f32([1, 0, 0, 0]), top_k=4)
    vec_a_before = store.get_vector("a")
    vecs_before = store.get_vectors(ids)

    store.save_index()

    # on-disk layout
    assert (d / "faiss.index").is_file()
    assert (d / "embeddings.npy").is_file()
    assert (d / "metadata.json").is_file()
    payload = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert payload["dimension"] == DIM
    assert payload["chunk_ids"] == ids
    assert len(payload["records"]) == 2
    rec0 = payload["records"][0]
    assert REQUIRED_RECORD_KEYS.issubset(set(rec0.keys()))
    assert rec0["doc_id"] == "docA"
    assert rec0["chunk_id"] == "a"
    assert rec0["position"] == rec0["chunk_index"] == 0
    assert rec0["page_num"] == rec0["page"] == 1
    assert rec0["token_count"] == 11
    assert rec0["section"] == "intro"
    assert rec0["doc_filename"] == "a.txt"
    assert rec0["text"] == "alpha text"

    saved_emb = np.load(str(d / "embeddings.npy"), allow_pickle=False)
    assert saved_emb.shape == (2, DIM)
    assert saved_emb.dtype == np.float32

    # fresh instance reloads
    store2 = FAISSVectorStore(dimension=DIM, store_path=d)
    assert store2.load_index() is True
    assert store2.index_size == 2
    assert store2.dimension == DIM
    assert np.allclose(store2.get_vector("a"), vec_a_before, atol=1e-6)  # type: ignore[arg-type]
    assert np.allclose(store2.get_vectors(ids), vecs_before, atol=1e-6)
    assert store2.pairwise_similarity("a", "a") == pytest.approx(1.0, abs=1e-5)
    assert store2.pairwise_similarity("a", "b") == pytest.approx(0.0, abs=1e-6)

    after = store2.search(_f32([1, 0, 0, 0]), top_k=4)
    assert [m.chunk_id for m in after] == [m.chunk_id for m in before]
    assert [m.score for m in after] == pytest.approx([m.score for m in before], abs=1e-6)
    assert [m.position for m in after] == [m.position for m in before]

    # metadata fields survive round-trip
    ma = store2.search(_f32([1, 0, 0, 0]), top_k=4)
    by_id = {m.chunk_id: m.metadata for m in ma}
    a = by_id["a"]
    assert a.doc_id == "docA" and a.doc_filename == "a.txt"
    assert a.chunk_id == "a" and a.chunk_index == 0
    assert a.page == 1 and a.token_count == 11
    assert a.section == "intro" and a.text == "alpha text"
    b = by_id["b"]
    assert b.chunk_index == 1 and b.page == 2 and b.token_count == 22
    assert b.section is None and b.text == "beta text"


def test_save_index_path_override(tmp_path: Any) -> None:
    store = FAISSVectorStore(dimension=DIM, store_path=tmp_path / "default")
    store.build_index(_EMB4, _IDS4)
    snap = tmp_path / "snap"
    store.save_index(path=snap)
    assert (snap / "faiss.index").is_file()
    assert (snap / "embeddings.npy").is_file()
    assert (snap / "metadata.json").is_file()

    other = FAISSVectorStore(dimension=DIM, store_path=tmp_path / "elsewhere")
    assert other.load_index(path=snap) is True
    assert other.index_size == 4


def test_empty_index_save_load_roundtrip(tmp_path: Any) -> None:
    d = tmp_path / "empty"
    store = FAISSVectorStore(dimension=DIM, store_path=d)
    assert store.index_size == 0
    store.save_index()
    assert (d / "faiss.index").is_file()
    assert (d / "embeddings.npy").is_file()
    assert (d / "metadata.json").is_file()
    payload = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert payload["dimension"] == DIM
    assert payload["chunk_ids"] == []
    assert payload["records"] == []
    assert np.load(str(d / "embeddings.npy"), allow_pickle=False).shape == (0, DIM)

    store2 = FAISSVectorStore(dimension=DIM, store_path=d)
    assert store2.load_index() is True
    assert store2.index_size == 0
    assert store2.search(_f32([1, 0, 0, 0]), top_k=5) == []
    assert store2.get_vector("a") is None
    assert store2.get_vectors([]).shape == (0, DIM)
    assert store2.pairwise_similarity("a", "a") == 0.0


# ----------------------------------------------------------------------
# corrupt / missing load -> False, no exception, no partial state
# ----------------------------------------------------------------------

def _populated_saved(tmp_path: Any) -> Any:
    d = tmp_path / "saved"
    s = FAISSVectorStore(dimension=DIM, store_path=d)
    s.build_index(_EMB4, _IDS4)
    s.save_index()
    return d


def test_load_index_missing_dir_and_files(tmp_path: Any) -> None:
    store = _store(tmp_path)
    assert store.load_index(tmp_path / "does_not_exist") is False

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert store.load_index(empty_dir) is False

    # saved then a required file removed
    d = _populated_saved(tmp_path)
    (d / "metadata.json").unlink()
    assert _store(tmp_path, name="x1").load_index(d) is False

    d2 = _populated_saved(tmp_path / "second")
    (d2 / "faiss.index").unlink()
    assert _store(tmp_path, name="x2").load_index(d2) is False

    d3 = _populated_saved(tmp_path / "third")
    (d3 / "embeddings.npy").unlink()
    assert _store(tmp_path, name="x3").load_index(d3) is False


def test_load_index_corrupt_faiss_index_bytes(tmp_path: Any) -> None:
    d = _populated_saved(tmp_path)
    (d / "faiss.index").write_bytes(b"\x00garbage-not-a-faiss-index\xff\xfe")
    store = _store(tmp_path, name="x")
    assert store.load_index(d) is False  # no exception
    assert store.index_size == 0  # no partial state


def test_load_index_corrupt_metadata_json(tmp_path: Any) -> None:
    for i, blob in enumerate(
        [b"{not json", b"\x00\x01\x02", b"[]", b'"a string"', b"null", b"{}", b'{"dimension": 4}']
    ):
        d = _populated_saved(tmp_path / ("c%d" % i))
        (d / "metadata.json").write_bytes(blob)
        store = _store(tmp_path, name="x%d" % i)
        assert store.load_index(d) is False, blob
        assert store.index_size == 0


def test_load_index_corrupt_embeddings_npy(tmp_path: Any) -> None:
    d = _populated_saved(tmp_path)
    (d / "embeddings.npy").write_bytes(b"not a numpy file")
    assert _store(tmp_path, name="x").load_index(d) is False


def test_load_index_no_partial_state_preserves_existing(tmp_path: Any) -> None:
    d = _populated_saved(tmp_path)
    good = _store(tmp_path, name="good")
    good.build_index(_f32([[1, 0, 0, 0]]), ["keep"])
    size_before = good.index_size
    vec_before = good.get_vector("keep").copy()  # type: ignore[union-attr]
    search_before = [m.chunk_id for m in good.search(_f32([1, 0, 0, 0]), top_k=4)]

    # corrupt the source dir
    (d / "faiss.index").write_bytes(b"corrupt!")
    assert good.load_index(d) is False
    assert good.index_size == size_before
    assert good.chunk_ids == ["keep"]
    assert np.allclose(good.get_vector("keep"), vec_before, atol=1e-6)  # type: ignore[arg-type]
    assert [m.chunk_id for m in good.search(_f32([1, 0, 0, 0]), top_k=4)] == search_before


def test_load_index_never_raises(tmp_path: Any) -> None:
    store = _store(tmp_path)
    # a path that is a file, not a dir
    f = tmp_path / "afile"
    f.write_text("x", encoding="utf-8")
    assert store.load_index(f) is False
    assert store.load_index(tmp_path / "afile" / "nested") is False


# ----------------------------------------------------------------------
# metadata_from_chunk
# ----------------------------------------------------------------------

def test_metadata_from_chunk(tmp_path: Any) -> None:
    chunk = Chunk(
        chunk_id="doc_chunk_2",
        doc_id="doc",
        doc_filename="doc.txt",
        text="some chunk text",
        page_num=5,
        position=2,
        token_count=17,
    )
    m = metadata_from_chunk(chunk)
    assert isinstance(m, ChunkMetadata)
    assert m.chunk_id == "doc_chunk_2"
    assert m.doc_id == "doc"
    assert m.doc_filename == "doc.txt"
    assert m.chunk_index == 2  # <- Chunk.position
    assert m.page == 5  # <- Chunk.page_num
    assert m.token_count == 17
    assert m.text == "some chunk text"
    assert m.section is None
