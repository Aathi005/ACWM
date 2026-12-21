"""
QASPER loading (local files only) and the deterministic built-in fixture.

Everything here is **offline**: nothing is downloaded, no network call is made
and no dataset is fabricated. ``load_qasper_fixture`` reads a local JSON file
that either follows the QASPER paper layout::

    {
      "<paper_id>": {
        "title": "...",
        "qas": [
          {
            "question_id": "...",
            "question": "...",
            "answers": [{"answer": {"free_form_answer": "...",
                                    "extractive_spans": ["..."],
                                    "yes_no": false}}],
            "evidence": [["sentence one.", "sentence two."], ["..."]],
            "unanswerable": false
          }
        ]
      }
    }

or the compact fixture layout::

    {"samples": [{"sample_id": "...", "query": "...", "answers": ["..."],
                  "evidence_texts": ["..."], "paper_id": "...",
                  "question_id": "..."}]}

A bare JSON list of sample objects is accepted too. Unanswerable questions and
entries with no non-empty answer are skipped, so the harness never scores a
method against a gold answer that does not exist.

``builtin_fixture`` returns a small, fully inline, deterministic four-paper /
seven-question corpus. Its evidence strings are verbatim substrings of the
chunked text, which lets ``Recall@5`` and evidence coverage map gold evidence
onto real chunk ids without any fuzzy guessing.

Python 3.9.6: ``Optional``/``Any``/``Dict``/``List``/``Tuple`` from ``typing``;
no PEP 604 unions; no lowercase builtin generics.
"""

import json
from collections.abc import Mapping as _MappingABC
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field

from app.ingestion.chunker import Chunk, TextChunker
from app.ingestion.text_extractor import ExtractedDocument, PageContent

__all__ = [
    "EvaluationSample",
    "QASPER_CHUNK_SIZE",
    "QASPER_CHUNK_OVERLAP",
    "load_qasper_fixture",
    "load_qasper_directory",
    "build_fixture_chunks",
    "builtin_fixture",
]

#: Paper-spec chunking configuration (512 tokens / 64 overlap).
QASPER_CHUNK_SIZE = 512
QASPER_CHUNK_OVERLAP = 64


# ---------------------------------------------------------------------------
# Sample contract
# ---------------------------------------------------------------------------


class EvaluationSample(BaseModel):
    """One benchmark question with its gold answers and evidence."""

    sample_id: str
    query: str
    answers: List[str] = Field(default_factory=list)
    evidence_texts: List[str] = Field(default_factory=list)
    paper_id: str = ""
    question_id: str = ""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _flatten_strings(value: Any) -> List[str]:
    """Recursively collect non-empty strings from nested lists/tuples/mappings."""
    collected: List[str] = []
    if value is None:
        return collected
    if isinstance(value, str):
        if value.strip():
            collected.append(value)
        return collected
    if isinstance(value, _MappingABC):
        for item in value.values():
            collected.extend(_flatten_strings(item))
        return collected
    if isinstance(value, (list, tuple)):
        for item in value:
            collected.extend(_flatten_strings(item))
        return collected
    text = str(value)
    if text.strip():
        collected.append(text)
    return collected


def _text_of(value: Any) -> str:
    """Join every non-empty string found in ``value``, one per line."""
    return "\n".join(_flatten_strings(value)).strip()


def _dedupe(values: Sequence[str]) -> List[str]:
    """De-duplicate strings, preserving first-seen order."""
    seen: Dict[str, int] = {}
    unique: List[str] = []
    for value in values:
        if value not in seen:
            seen[value] = len(unique)
            unique.append(value)
    return unique


def _answer_strings(raw_answers: Any) -> List[str]:
    """Extract answer strings from QASPER-style or plain answer payloads."""
    if raw_answers is None:
        return []
    items = (
        list(raw_answers)
        if isinstance(raw_answers, (list, tuple))
        else [raw_answers]
    )
    answers: List[str] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            if item.strip():
                answers.append(item.strip())
            continue
        if isinstance(item, _MappingABC):
            answer = item.get("answer", item)
            if isinstance(answer, str):
                if answer.strip():
                    answers.append(answer.strip())
                continue
            if isinstance(answer, _MappingABC):
                texts: List[str] = []
                free = answer.get("free_form_answer")
                if free is not None and str(free).strip():
                    texts.append(str(free).strip())
                spans = answer.get("extractive_spans")
                if isinstance(spans, str):
                    spans = [spans]
                for span in spans or []:
                    if span is not None and str(span).strip():
                        texts.append(str(span).strip())
                yes_no = answer.get("yes_no")
                if isinstance(yes_no, bool):
                    # QASPER stores "yes"/"no" answers only in ``yes_no``; a
                    # ``False`` paired with real free-form/spans text is just the
                    # dataset's default flag, not a "no" answer.
                    if not texts:
                        texts.append("yes" if yes_no else "no")
                elif yes_no is not None and str(yes_no).strip():
                    texts.append(str(yes_no).strip())
                answers.extend(texts)
            continue
        text = str(item).strip()
        if text:
            answers.append(text)
    return _dedupe(answers)


def _evidence_strings(raw_evidence: Any) -> List[str]:
    """Flatten QASPER evidence paragraphs into per-sentence verbatim spans."""
    spans: List[str] = []
    if raw_evidence is None:
        return spans
    paragraphs = (
        list(raw_evidence)
        if isinstance(raw_evidence, (list, tuple))
        else [raw_evidence]
    )
    for paragraph in paragraphs:
        if paragraph is None:
            continue
        if isinstance(paragraph, str):
            if paragraph.strip():
                spans.append(paragraph.strip())
            continue
        for sentence in _flatten_strings(paragraph):
            spans.append(sentence.strip())
    return _dedupe(spans)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _sample_from_mapping(
    item: Any, source: str, index: int
) -> Optional[EvaluationSample]:
    """Build a sample from the compact/fixture layout (or ``None`` to skip)."""
    if not isinstance(item, _MappingABC):
        return None
    query = item.get("query") or item.get("question") or ""
    query = str(query or "").strip()
    if not query:
        return None
    if bool(item.get("unanswerable", False)):
        return None

    answers = _answer_strings(item.get("answers"))
    if not answers:
        return None

    evidence = _evidence_strings(
        item.get("evidence_texts", item.get("evidence"))
    )
    paper_id = str(item.get("paper_id") or item.get("doc_id") or source or "")
    question_id = str(item.get("question_id") or item.get("id") or index)
    sample_id = str(
        item.get("sample_id")
        or "{0}:{1}".format(paper_id or source or "sample", question_id)
    )
    return EvaluationSample(
        sample_id=sample_id,
        query=query,
        answers=answers,
        evidence_texts=evidence,
        paper_id=paper_id,
        question_id=question_id,
    )


def _sample_from_qasper(
    paper_id: str, qa: Any, source: str, index: int
) -> Optional[EvaluationSample]:
    """Build a sample from one QASPER ``qas`` entry (or ``None`` to skip)."""
    if not isinstance(qa, _MappingABC):
        return None
    if bool(qa.get("unanswerable", False)):
        return None
    query = str(qa.get("question") or qa.get("query") or "").strip()
    if not query:
        return None
    answers = _answer_strings(qa.get("answers"))
    if not answers:
        return None

    question_id = str(qa.get("question_id") or qa.get("id") or index)
    return EvaluationSample(
        sample_id="{0}:{1}".format(paper_id or source or "sample", question_id),
        query=query,
        answers=answers,
        evidence_texts=_evidence_strings(qa.get("evidence")),
        paper_id=str(paper_id or ""),
        question_id=question_id,
    )


def _samples_from_payload(data: Any, source: str) -> List[EvaluationSample]:
    """Dispatch on the payload shape and return every *answerable* sample."""
    samples: List[EvaluationSample] = []

    if isinstance(data, _MappingABC) and isinstance(
        data.get("samples"), (list, tuple)
    ):
        for index, item in enumerate(data["samples"]):
            sample = _sample_from_mapping(item, source, index)
            if sample is not None:
                samples.append(sample)
        return samples

    if isinstance(data, (list, tuple)):
        for index, item in enumerate(data):
            sample = _sample_from_mapping(item, source, index)
            if sample is not None:
                samples.append(sample)
        return samples

    if isinstance(data, _MappingABC):
        for paper_id, paper in data.items():
            if not isinstance(paper, _MappingABC):
                continue
            questions = paper.get("qas")
            if not isinstance(questions, (list, tuple)):
                questions = paper.get("questions") or []
            if not isinstance(questions, (list, tuple)):
                continue
            for index, qa in enumerate(questions):
                sample = _sample_from_qasper(str(paper_id), qa, source, index)
                if sample is not None:
                    samples.append(sample)
        return samples

    return samples


def _read_json(path: Union[str, Path]) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError("QASPER fixture not found: {0}".format(file_path))
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Invalid JSON in QASPER fixture {0}: {1}".format(file_path, exc)
        ) from exc


def load_qasper_fixture(path: Union[str, Path]) -> List[EvaluationSample]:
    """Load answerable samples from one local JSON fixture (never downloads)."""
    file_path = Path(path)
    return _samples_from_payload(_read_json(file_path), file_path.stem)


def load_qasper_directory(path: Union[str, Path]) -> List[EvaluationSample]:
    """Load every ``*.json`` fixture in ``path`` (sorted, offline, read-only)."""
    directory = Path(path)
    if not directory.exists():
        raise FileNotFoundError("QASPER directory not found: {0}".format(directory))
    if not directory.is_dir():
        raise ValueError("Not a directory: {0}".format(directory))

    samples: List[EvaluationSample] = []
    for file_path in sorted(directory.iterdir(), key=lambda p: str(p).lower()):
        if not file_path.is_file() or file_path.suffix.lower() != ".json":
            continue
        samples.extend(load_qasper_fixture(file_path))
    return samples


# ---------------------------------------------------------------------------
# Chunk building
# ---------------------------------------------------------------------------


def _paper_texts(source: Any) -> List[Tuple[str, str]]:
    """Normalise papers/samples into ordered ``(paper_id, text)`` pairs."""
    if source is None:
        return []

    entries: List[Tuple[str, Any]] = []
    if isinstance(source, _MappingABC):
        entries = [(str(key), value) for key, value in source.items()]
    else:
        for item in list(source):
            if isinstance(item, EvaluationSample):
                evidence = _evidence_strings(item.evidence_texts)
                paper_id = item.paper_id or item.sample_id or "sample"
                entries.append((str(paper_id), evidence if evidence else item.query))
            elif isinstance(item, _MappingABC):
                paper_id = str(
                    item.get("paper_id")
                    or item.get("doc_id")
                    or item.get("sample_id")
                    or "sample"
                )
                body = None
                for key in (
                    "body",
                    "paragraphs",
                    "full_text",
                    "text",
                    "abstract",
                    "sections",
                    "title",
                ):
                    if item.get(key):
                        body = item[key]
                        break
                if body is None:
                    body = item.get("evidence_texts") or item.get("evidence")
                if body is None:
                    body = item.get("query") or item.get("question")
                entries.append((paper_id, body))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                entries.append((str(item[0]), item[1]))
            else:
                entries.append(("sample", item))

    merged: Dict[str, int] = {}
    pairs: List[Tuple[str, str]] = []
    for paper_id, value in entries:
        text = _text_of(value)
        if not text.strip():
            continue
        key = paper_id or "sample"
        if key in merged:
            index = merged[key]
            pairs[index] = (key, pairs[index][1] + "\n" + text)
        else:
            merged[key] = len(pairs)
            pairs.append((key, text))
    return pairs


def build_fixture_chunks(
    papers_or_samples: Any,
    chunk_size: int = QASPER_CHUNK_SIZE,
    chunk_overlap: int = QASPER_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Chunk local papers/samples with the project ``TextChunker``.

    Accepts a ``paper_id -> paper`` mapping, a sequence of paper dicts, a
    sequence of :class:`EvaluationSample`, or ``(paper_id, text)`` tuples. The
    resulting ``Chunk`` objects carry deterministic ids
    (``<paper_id>_chunk_<n>``) so experiment artifacts are reproducible.
    """
    chunker = TextChunker(chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
    chunks: List[Chunk] = []
    for paper_id, text in _paper_texts(papers_or_samples):
        if not text.strip():
            continue
        document = ExtractedDocument(
            doc_id=str(paper_id),
            filename="{0}.txt".format(paper_id),
            pages=[PageContent(page_num=1, text=text)],
            total_pages=1,
            metadata={"source": "fixture"},
        )
        chunks.extend(chunker.chunk_document(document))
    return chunks


# ---------------------------------------------------------------------------
# Built-in deterministic fixture (2 papers, 5 questions)
# ---------------------------------------------------------------------------

_SOLAR_EFFICIENCY = (
    "The champion device reached 21.4 percent power conversion efficiency "
    "after 500 hours of operation."
)
_SOLAR_PASSIVATION = (
    "A thin layer of phenethylammonium bromide passivated the perovskite surface."
)
_SOLAR_PASSIVATION_EFFECT = (
    "The passivation layer reduced non-radiative recombination at the grain "
    "boundaries."
)
_SOLAR_CURRENT = (
    "An antireflection coating increased the short-circuit current by 1.8 "
    "milliamps per square centimeter."
)
_SOLAR_STABILITY = (
    "Stability tests showed that 92 percent of the initial efficiency remained "
    "after 1000 hours."
)

_COASTAL_RETREAT = (
    "The living shoreline reduced shoreline retreat by 45 percent relative to "
    "hardened bulkheads."
)
_COASTAL_REEF = (
    "Oyster reef breakwaters attenuated wave energy before it reached the marsh edge."
)
_COASTAL_ACCRETION = (
    "Sediment accretion averaged 6 millimetres per year behind the reef structures."
)
_COASTAL_LIMIT_SETTING = (
    "The authors note that the results are limited to low-energy estuarine "
    "settings with a modest tidal range."
)
_COASTAL_LIMIT_FISH = (
    "The study did not measure long-term effects on fish communities because the "
    "monitoring period was short."
)

_RIVER_STORAGE = (
    "The restored floodplain stored 38 percent more water during the spring peak "
    "than the channelised reach."
)
_RIVER_TAXA = (
    "Macroinvertebrate richness increased by 12 taxa after the second year of "
    "monitoring."
)

_WIND_AEP = (
    "Wake steering increased the annual energy production of the wind farm by 3.1 "
    "percent relative to the baseline controller."
)
_WIND_PAPER_ID = "wind-2021"

_SOLAR_PAPER_ID = "solar-2024"
_COASTAL_PAPER_ID = "coastal-2023"
_RIVER_PAPER_ID = "river-2022"

_SOLAR_TEXT = "\n".join(
    [
        " ".join(
            [
                "Title: Passivation and Antireflection Strategies for Perovskite "
                "Solar Cells.",
                "The authors fabricated inverted perovskite solar cells with a "
                "nickel oxide hole transport layer.",
                _SOLAR_EFFICIENCY,
                _SOLAR_PASSIVATION,
                _SOLAR_PASSIVATION_EFFECT,
                _SOLAR_CURRENT,
                "The antireflection coating was deposited by spin coating at 2000 "
                "revolutions per minute.",
                _SOLAR_STABILITY,
            ]
        ),
        "Previous reports on inverted architectures focused on interfacial "
        "engineering rather than on the bulk absorber. Most of those reports "
        "placed efficiencies between 18 and 20 percent and relied on spin-coated "
        "hole transport layers with limited thermal stability. The authors "
        "motivate the present work by noting that surface passivation and optical "
        "management must improve together to move beyond 21 percent. They describe "
        "a fabrication sequence that starts with a cleaned indium tin oxide "
        "substrate, continues with a nickel oxide layer annealed at 300 degrees "
        "Celsius, and ends with thermal evaporation of the metal contact. Each "
        "layer was characterised by X-ray diffraction, scanning electron "
        "microscopy and photoluminescence spectroscopy. The reported measurements "
        "were repeated on twelve nominally identical devices, and the authors "
        "state that the spread in efficiency across the batch stayed below 0.4 "
        "percentage points absolute.",
        "The stability experiment was carried out under continuous illumination at "
        "maximum power point tracking in a nitrogen atmosphere. The authors "
        "attribute the improved stability to suppressed ion migration at the "
        "passivated interface. A control device without the passivation treatment "
        "degraded to 61 percent of its initial efficiency over the same period, "
        "which the authors present as evidence that the surface treatment is the "
        "dominant factor. External quantum efficiency measurements indicate that "
        "most of the antireflection benefit falls between 500 and 700 nanometres. "
        "The authors acknowledge that the devices were measured in a glovebox and "
        "that ambient stability has not yet been demonstrated. They also note that "
        "spin coating may be difficult to scale to large areas and suggest slot "
        "die coating as a direction for future work. The paper closes with a brief "
        "outlook on tandem integration and on the need for standardised "
        "degradation protocols.",
        "Device characterisation followed the protocols reported in the supporting "
        "information. Current density voltage curves were recorded under a "
        "simulated air mass 1.5 global spectrum at 100 milliwatts per square "
        "centimetre, and the spectral mismatch was corrected before efficiencies "
        "were extracted. Hysteresis was measured by scanning from forward bias to "
        "short circuit and back at a fixed rate, and the reported values correspond "
        "to the stabilised maximum power point rather than to the reverse scan "
        "maximum. Series and shunt resistances were extracted from the dark current "
        "density voltage response. The authors also report shelf stability data for "
        "unencapsulated films stored in dry air at 25 degrees Celsius, which they "
        "describe as preliminary. Figures show cross sectional images and elemental "
        "maps that support the proposed layer sequence, although the authors do not "
        "quantify interfacial roughness.",
    ]
)

_COASTAL_TEXT = "\n".join(
    [
        " ".join(
            [
                "Title: Living Shorelines and Marsh Restoration in a Temperate "
                "Estuary.",
                "The study monitored six living shoreline sites over four years in "
                "a temperate estuary.",
                _COASTAL_RETREAT,
                _COASTAL_REEF,
                _COASTAL_ACCRETION,
                _COASTAL_LIMIT_SETTING,
                _COASTAL_LIMIT_FISH,
            ]
        ),
        "Shoreline armouring with bulkheads and riprap remains common along "
        "sheltered coasts, although hardened structures are widely associated with "
        "habitat loss and with the narrowing of the intertidal zone. Living "
        "shorelines instead combine vegetation, reef structures and graded "
        "sediment to absorb wave energy while preserving habitat continuity. The "
        "authors describe a monitoring design that pairs each restored site with a "
        "nearby reference site and records shoreline position from survey "
        "transects twice per year. Wave height was measured with pressure sensors "
        "deployed for two month intervals each season. Vegetation cover was "
        "estimated from quadrats placed along permanent transects. The authors "
        "report that reference sites retreated more slowly than unrestored control "
        "sites but faster than restored sites, and they caution that site "
        "selection was not random.",
        "Construction costs are reported per linear metre and are compared with the "
        "cost of a typical bulkhead replacement. The authors find that living "
        "shorelines cost less to install but require more frequent maintenance in "
        "the first three years. Volunteer planting contributed a substantial share "
        "of the labour, which the authors treat as both a strength and a limitation "
        "of the economic analysis. The discussion argues that permitting pathways "
        "for hybrid designs remain unclear in many jurisdictions and that "
        "monitoring standards vary between agencies. Finally, the authors propose a "
        "shared protocol for shoreline surveys so that future studies can be pooled "
        "across estuaries, and they call for longer monitoring periods before "
        "restoration outcomes are generalised to exposed coastlines.",
        "Field methods are described in sufficient detail for replication, "
        "including the spacing of survey transects and the depth of sediment pins. "
        "Water level was logged continuously at one station per site, and wave "
        "exposure was summarised as the mean of the highest decile of significant "
        "wave heights. The authors compare their retreat rates with regional "
        "estimates derived from aerial imagery collected over two decades, and they "
        "note that those estimates carry substantial positional uncertainty. "
        "Statistical models treat site as a random effect and include wave exposure "
        "and fetch as fixed covariates. The authors report confidence intervals for "
        "the main retreat estimate and discuss the sensitivity of their conclusions "
        "to the exclusion of the site that experienced a tropical storm during the "
        "monitoring window. They also describe how maintenance visits were "
        "triggered by volunteer reports rather than by a fixed schedule, which they "
        "identify as a source of irregularity.",
    ]
)

_RIVER_TEXT = "\n".join(
    [
        " ".join(
            [
                "Title: Floodplain Reconnection and Seasonal Water Storage in a "
                "Lowland River.",
                "The restoration project removed two levees and reconnected 40 "
                "hectares of floodplain to the main channel.",
                _RIVER_STORAGE,
                _RIVER_TAXA,
                "Dissolved nitrate concentrations at the outlet fell by 0.8 "
                "milligrams per litre during high flow events.",
                "Fish passage was monitored with passive integrated transponder "
                "antennas installed at three culverts.",
            ]
        ),
        "The catchment is dominated by intensive agriculture, and the river has "
        "been straightened and embanked for more than a century. Restoration "
        "planning began after a series of floods prompted a review of flood risk "
        "management across the region. The authors describe a before after control "
        "impact design with two restored reaches and two channelised reaches "
        "monitored for five years. Water level recorders were installed at the "
        "inlet and outlet of each reach. Groundwater wells were sampled monthly to "
        "characterise the exchange between the river and the floodplain aquifer. "
        "The authors estimate storage from a stage volume relationship calibrated "
        "with a lidar survey, and they acknowledge that the relationship is less "
        "reliable when the floodplain is only partially inundated.",
        "Water quality samples were collected during base flow and during storm "
        "events, and nitrate was analysed by ion chromatography. The authors report "
        "that the largest reductions coincided with the first storms after a dry "
        "period, which they interpret as evidence of accumulated nitrate flushing "
        "from the floodplain. They compare their results with two similar "
        "reconnection projects in neighbouring catchments and find broadly "
        "consistent nitrate removal rates. Limitations include the short monitoring "
        "period, the absence of a tracer experiment and the difficulty of "
        "separating the effect of reconnection from changes in fertiliser "
        "application. The paper closes by arguing that floodplain reconnection "
        "should be evaluated jointly for flood risk, water quality and biodiversity "
        "rather than for a single objective, and it recommends that future projects "
        "publish their monitoring data openly.",
        "Sampling effort was kept comparable between reaches, although high flows "
        "occasionally prevented access to two wells. The authors normalise storage "
        "estimates by reach length and report values both with and without the "
        "partial inundation correction. They note that the lidar survey predates the "
        "levee removal by three years, which they argue is acceptable because the "
        "floodplain surface was not graded during construction. A sensitivity "
        "analysis shows that the storage advantage persists when the two largest "
        "flood events are excluded. The authors also caution that their nitrate "
        "results are based on a limited number of storm events and should not be "
        "extrapolated to the whole year without additional sampling. All monitoring "
        "data and analysis scripts are archived in a public repository.",
    ]
)

_WIND_TEXT = "\n".join(
    [
        " ".join(
            [
                "Title: Wake Steering Control for Offshore Wind Farms.",
                "The field campaign tested wake steering at a 120 megawatt offshore "
                "wind farm over eight months.",
                _WIND_AEP,
                "The largest gains occurred at wind directions aligned with the "
                "turbine rows.",
                "Yaw misalignment was limited to 15 degrees to avoid excessive "
                "blade loads.",
                "The authors report that the controller reduced wake losses between "
                "the second and fifth rows by up to 18 percent.",
            ]
        ),
        "Wake steering deliberately misaligns upstream turbines so that their wakes "
        "are deflected away from downstream machines. The approach is attractive "
        "because it requires only a control software change, but its benefit "
        "depends strongly on atmospheric stability and on the accuracy of the wake "
        "model used to schedule the yaw offsets. The authors describe a lookup "
        "table controller derived from steady state simulations and refined with "
        "measurements from a scanning lidar. Turbine loads were monitored with "
        "strain gauges on the tower base and with blade root bending moment "
        "sensors. The campaign excluded periods when the wind farm operator "
        "curtailed production for grid reasons. The authors report that the "
        "controller was disabled during high wind shutdowns and that the measured "
        "gains are therefore conservative.",
        "Uncertainty is estimated by bootstrapping over ten minute intervals, and "
        "the authors discuss the sensitivity of the result to the choice of "
        "reference turbine. They also compare the measured gains with the "
        "predictions of two engineering wake models and find that both models "
        "overestimate the benefit at low wind speeds. The discussion notes that "
        "wake steering may increase fatigue loads on downstream rotors and that "
        "lifetime extensions or reductions must be included in any economic "
        "assessment. The authors recommend a staged deployment in which the "
        "controller is enabled for a subset of wind directions before it is applied "
        "farm wide, and they call for open sharing of operational data so that "
        "control strategies can be compared across sites.",
    ]
)


def _builtin_papers() -> Dict[str, Dict[str, Any]]:
    """Inline paper specs for :func:`builtin_fixture`."""
    return {
        _SOLAR_PAPER_ID: {"title": "Perovskite solar cells", "body": _SOLAR_TEXT},
        _COASTAL_PAPER_ID: {"title": "Living shorelines", "body": _COASTAL_TEXT},
        _RIVER_PAPER_ID: {"title": "Floodplain reconnection", "body": _RIVER_TEXT},
        _WIND_PAPER_ID: {"title": "Wake steering", "body": _WIND_TEXT},
    }


def builtin_fixture() -> Tuple[List[EvaluationSample], List[Chunk]]:
    """Deterministic inline corpus: 4 papers, 7 answerable questions.

    Evidence strings are verbatim substrings of the chunked paper text, so
    ``relevant_chunk_ids`` resolves them by exact normalised substring match.
    Chunking uses the paper configuration (512 tokens / 64 overlap); the corpus
    is long enough that ``full_context`` and the top-k baselines differ.
    """
    samples: List[EvaluationSample] = [
        EvaluationSample(
            sample_id="{0}:q1".format(_SOLAR_PAPER_ID),
            query="What power conversion efficiency did the champion device reach?",
            answers=["21.4 percent"],
            evidence_texts=[_SOLAR_EFFICIENCY],
            paper_id=_SOLAR_PAPER_ID,
            question_id="q1",
        ),
        EvaluationSample(
            sample_id="{0}:q2".format(_SOLAR_PAPER_ID),
            query=(
                "Which layer passivated the perovskite surface, and what did the "
                "passivation layer reduce?"
            ),
            answers=[
                "phenethylammonium bromide",
                "non-radiative recombination at the grain boundaries",
            ],
            evidence_texts=[_SOLAR_PASSIVATION, _SOLAR_PASSIVATION_EFFECT],
            paper_id=_SOLAR_PAPER_ID,
            question_id="q2",
        ),
        EvaluationSample(
            sample_id="{0}:q1".format(_COASTAL_PAPER_ID),
            query="How much did the living shoreline reduce shoreline retreat?",
            answers=["45 percent"],
            evidence_texts=[_COASTAL_RETREAT],
            paper_id=_COASTAL_PAPER_ID,
            question_id="q1",
        ),
        EvaluationSample(
            sample_id="{0}:q2".format(_COASTAL_PAPER_ID),
            query="What limitations did the coastal study report?",
            answers=[_COASTAL_LIMIT_SETTING, _COASTAL_LIMIT_FISH],
            evidence_texts=[_COASTAL_LIMIT_SETTING, _COASTAL_LIMIT_FISH],
            paper_id=_COASTAL_PAPER_ID,
            question_id="q2",
        ),
        EvaluationSample(
            sample_id="cross:q1",
            query=(
                "Compare the quantitative outcomes reported by the two studies."
            ),
            answers=[
                "21.4 percent power conversion efficiency",
                "45 percent reduction in shoreline retreat",
            ],
            evidence_texts=[_SOLAR_EFFICIENCY, _COASTAL_RETREAT],
            paper_id="{0}+{1}".format(_SOLAR_PAPER_ID, _COASTAL_PAPER_ID),
            question_id="q1",
        ),
        EvaluationSample(
            sample_id="{0}:q1".format(_RIVER_PAPER_ID),
            query=(
                "How much more water did the restored floodplain store during the "
                "spring peak than the channelised reach?"
            ),
            answers=["38 percent"],
            evidence_texts=[_RIVER_STORAGE],
            paper_id=_RIVER_PAPER_ID,
            question_id="q1",
        ),
        EvaluationSample(
            sample_id="{0}:q1".format(_WIND_PAPER_ID),
            query=(
                "By how much did wake steering increase the annual energy "
                "production of the wind farm?"
            ),
            answers=["3.1 percent"],
            evidence_texts=[_WIND_AEP],
            paper_id=_WIND_PAPER_ID,
            question_id="q1",
        ),
    ]

    chunks = build_fixture_chunks(_builtin_papers())
    return samples, chunks
