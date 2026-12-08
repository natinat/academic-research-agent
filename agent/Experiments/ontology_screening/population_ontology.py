"""Load a pinned BCIO workbook and retrieve local population references."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from sklearn.feature_extraction.text import TfidfVectorizer

from agent.shared_state import ResearchConstraint

DEFAULT_WORKBOOK = Path(__file__).with_name("data") / "BCIO_Population_Expanded.xlsx"
BCIO_COMMIT = "0f8565c70df579adad889c66b4b7a4b474432c73"
BCIO_SOURCE = (
    f"https://github.com/HumanBehaviourChangeProject/ontologies/blob/{BCIO_COMMIT}"
    "/Population/BCIO_Population_Expanded.xlsx"
)
BCIO_SHA256 = "3c8f54a2b39e0a65b28be802e95449c65a68d2c8f1fe4c45b462a9bcb1235051"
DEFAULT_MAX_ENTRIES = 5
MIN_SIMILARITY = 0.08


def _normalize_plurals(text: str, vocabulary: set[str], tokenize) -> str:
    normalized = []
    for token in tokenize(text):
        if token == "children":
            singular = "child"
        elif token.endswith("ies"):
            singular = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss"):
            singular = token[:-1]
        else:
            singular = token
        normalized.append(singular if singular in vocabulary else token)
    return " ".join(normalized)


@dataclass(frozen=True)
class OntologyEntry:
    ontology_id: str
    label: str
    definition: str | None
    synonyms: str | None
    relationships: dict[str, str]

    def search_text(self) -> str:
        # Parent and relationship targets can be too broad to anchor a lexical match.
        return " ".join(value for value in (self.label, self.definition, self.synonyms) if value)


class PopulationOntology:
    """Rank entries using lexical evidence from both sides of each lookup."""

    def __init__(self, path: Path):
        if path.suffix.lower() != ".xlsx":
            raise ValueError(f"Expected an .xlsx population ontology workbook: {path}")
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest()
        pinned = digest == BCIO_SHA256
        self.provenance = {
            "workbook": path.name,
            "sha256": digest,
            "source_url": BCIO_SOURCE if pinned else None,
            "repository_commit": BCIO_COMMIT if pinned else None,
            "download_date": "2026-12-07" if pinned else None,
        }
        try:
            self.entries = self._read_entries(payload)
        except (BadZipFile, InvalidFileException, KeyError) as error:
            raise ValueError(f"Invalid population ontology workbook: {path}") from error
        self.vectorizer = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b")
        self.tokenize = self.vectorizer.build_analyzer()
        texts = [entry.search_text() for entry in self.entries]
        self.vocabulary = {token for text in texts for token in self.tokenize(text)}
        self.vectors = self.vectorizer.fit_transform(self._normalize(text) for text in texts)

    def _normalize(self, text: str) -> str:
        return _normalize_plurals(text, self.vocabulary, self.tokenize)

    @staticmethod
    def _read_entries(payload: bytes) -> list[OntologyEntry]:
        workbook = load_workbook(BytesIO(payload), read_only=True, data_only=True)
        try:
            rows = iter(workbook.active.values)
            headings = next(rows, ())
            required = {"ID", "Label", "Definition"}
            if not required.issubset(headings) or any(headings.count(name) != 1 for name in required):
                raise ValueError("Ontology workbook requires unique ID, Label and Definition columns")
            relationship_columns = [
                name for name in headings if isinstance(name, str)
                and (name in {"Parent", "Logical definition"} or name.startswith("REL "))
            ]
            entries = {}
            for row in rows:
                if all(value is None for value in row):
                    continue
                data = dict(zip(headings, row))
                ontology_id, label = data["ID"], data["Label"]
                if not all(isinstance(value, str) and value.strip() for value in (ontology_id, label)):
                    raise ValueError("Each ontology row requires an identifier and label")
                if ontology_id in entries:
                    raise ValueError(f"Duplicate ontology identifier: {ontology_id}")
                entries[ontology_id] = OntologyEntry(
                    ontology_id, label, data["Definition"], data.get("Synonyms"),
                    {name: data[name] for name in relationship_columns if data.get(name) is not None},
                )
            if not entries:
                raise ValueError("Ontology workbook has no entries")
            return list(entries.values())
        finally:
            workbook.close()

    def retrieve(
        self, publication: dict, constraint: ResearchConstraint, *, max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> list[dict]:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        validation = publication["validation"]
        basis = validation["screening_basis"]
        if not validation["eligible"] or basis == "not_assessable":
            return []
        text = " ".join(
            publication.get(field) or ""
            for field in ("title", "abstract")
            if basis in (f"{field}_only", "title_and_abstract")
        )
        queries = self.vectorizer.transform([self._normalize(constraint.description), self._normalize(text)])
        similarity = (queries @ self.vectors.T).toarray()
        ranked = []
        for entry, constraint_score, publication_score in zip(self.entries, *similarity):
            score = float(min(constraint_score, publication_score))
            if score >= MIN_SIMILARITY:
                ranked.append((score, entry.ontology_id, entry))
        ranked.sort(key=lambda hit: (-hit[0], hit[1]))
        return [
            {
                "publication_id": publication["publication_id"],
                "constraint_id": constraint.constraint_id,
                "ontology_id": entry.ontology_id,
                "label": entry.label,
                "definition": entry.definition,
                "synonyms": entry.synonyms,
                "relationships": entry.relationships,
                "score": score,
            }
            for score, _, entry in ranked[:max_entries]
        ]
