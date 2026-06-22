"""
Data models for the structured clinical output layer.

Pipeline: corrected_transcript -> ClinicalStructure -> SOAPNote.
ClinicalStructure is the contract between the correction engine and SOAP
generation — the generator consumes this structure, not raw free text, so
it has no opportunity to "recall" facts that were never extracted.
"""

from dataclasses import dataclass, field


@dataclass
class MedicationItem:
    name: str
    dosage: str | None = None
    frequency: str | None = None
    route: str | None = None


@dataclass
class ConditionItem:
    name: str
    status: str = "active"  # "active" | "historical" | "family_history"


@dataclass
class ProcedureItem:
    name: str
    timing: str | None = None
    status: str = "completed"  # "completed" | "planned" | "ordered"


@dataclass
class SymptomItem:
    name: str
    duration: str | None = None
    severity: str | None = None


@dataclass
class AllergyItem:
    allergen: str
    reaction: str | None = None


@dataclass
class VitalItem:
    name: str
    value: str
    unit: str | None = None


@dataclass
class AssessmentItem:
    text: str


@dataclass
class PlanItem:
    text: str


@dataclass
class ClinicalStructure:
    """The structured schema produced after correction."""
    medications: list[MedicationItem] = field(default_factory=list)
    conditions: list[ConditionItem] = field(default_factory=list)
    procedures: list[ProcedureItem] = field(default_factory=list)
    symptoms: list[SymptomItem] = field(default_factory=list)
    allergies: list[AllergyItem] = field(default_factory=list)
    vitals: list[VitalItem] = field(default_factory=list)
    assessment_items: list[AssessmentItem] = field(default_factory=list)
    plan_items: list[PlanItem] = field(default_factory=list)
    model: str | None = None  # structurer model identifier, for drift monitoring


@dataclass
class SOAPNote:
    subjective: str
    objective: str
    assessment: str
    plan: str
    structured_source: ClinicalStructure
    generator_model: str | None = None  # generator model identifier, for drift monitoring
