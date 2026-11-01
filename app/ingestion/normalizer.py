import re
from app.schemas.document import SectionCategory

SECTION_PATTERNS = {
    SectionCategory.ABSTRACT: [
        r"\babstract\b", r"\bsummary\b"
    ],
    SectionCategory.INTRODUCTION: [
        r"\bintroduction\b", r"\bbackground\b", r"\bmotivation\b", r"\boverview\b"
    ],
    SectionCategory.RELATED_WORK: [
        r"\brelated work\b", r"\bliterature review\b", r"\bprior work\b", r"\bstate of the art\b"
    ],
    SectionCategory.METHODOLOGY: [
        r"\bmethod", r"\bmethodology\b", r"\bapproach\b", r"\bproposed\b",
        r"\bframework\b", r"\barchitecture\b", r"\bsystem design\b", r"\bmodel\b",
        r"\balgorithm\b", r"\bformulation\b", r"\bmaterials and methods\b"
    ],
    SectionCategory.DATASETS_EXPERIMENTS: [
        r"\bdataset", r"\bdata collection\b", r"\bexperiment", r"\bsetup\b",
        r"\bimplementation\b", r"\bbenchmark", r"\bevaluation protocol\b",
        r"\btraining details\b", r"\bhyperparameter"
    ],
    SectionCategory.RESULTS_FINDINGS: [
        r"\bresult", r"\bfinding", r"\bperformance\b", r"\bablation\b",
        r"\banalysis\b", r"\bquantitative\b", r"\bqualitative\b", r"\bcomparison\b",
        r"\bdiscussion\b"
    ],
    SectionCategory.LIMITATIONS_FUTURE: [
        r"\blimitation", r"\bthreat[s]? to validity\b", r"\bshortcoming",
        r"\bchallenge", r"\bfuture work\b", r"\bfuture direction", r"\bbroader impact\b"
    ],
    SectionCategory.CONCLUSION: [
        r"\bconclusion", r"\bconcluding\b"
    ],
}

def normalize_section_heading(raw_heading: str) -> SectionCategory:
    """Maps any noisy academic heading to a strict SectionCategory for metadata filtering."""
    if not raw_heading:
        return SectionCategory.OTHER

    # Strip section numbers like "3.2.1 " or "IV. " and convert to lowercase
    cleaned = re.sub(r"^([0-9]+(\.[0-9]+)*|[IVX]+)\.?\s*", "", raw_heading.strip()).lower()

    # Check Limitations first so "Discussion and Limitations" maps to Limitations
    priority_order = [
        SectionCategory.LIMITATIONS_FUTURE,
        SectionCategory.DATASETS_EXPERIMENTS,
        SectionCategory.RESULTS_FINDINGS,
        SectionCategory.METHODOLOGY,
        SectionCategory.RELATED_WORK,
        SectionCategory.ABSTRACT,
        SectionCategory.INTRODUCTION,
        SectionCategory.CONCLUSION,
    ]

    for category in priority_order:
        for pattern in SECTION_PATTERNS[category]:
            if re.search(pattern, cleaned):
                return category

    return SectionCategory.OTHER