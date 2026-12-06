import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HIGH_CONF_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
EXPLICIT_ID_PATTERN = re.compile(
    r"\b(?:ID|PIN|SSN|PASSPORT|ACCT|ACCOUNT)[\s:#-]*[A-Z0-9-]{5,15}\b",
    re.IGNORECASE,
)
# Phone-like sequences: high confidence when '+' or explicit prefix is present, lower when ambiguous digits
PHONE_CANDIDATE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]?\d{3,4}(?!\w)"
)
# Standalone long digit sequences (e.g., 7-12 digits) that may be IDs, phone numbers, or order/tracking numbers
AMBIGUOUS_DIGITS = re.compile(r"\b\d{7,12}\b")

SENSITIVE_KEYS = {
    "name",
    "full_name",
    "customer_name",
    "email",
    "phone",
    "phone_number",
    "address",
    "national_id",
    "account_number",
}

LOW_CONFIDENCE_THRESHOLD = 0.75


@dataclass
class ReviewItem:
    record_index: int
    field_path: str
    category: str
    candidate_span: str
    suggested_replacement: str
    confidence: float
    reason: str
    context_snippet: str


def _make_snippet(text: str, start: int, end: int, radius: int = 25) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return f"{prefix}{text[left:right]}{suffix}"


def process_string_with_qa(
    text: str,
    record_index: int,
    field_path: str,
    review_queue: list[ReviewItem],
    stats: dict[str, int],
) -> str:
    """Auto-redact high-confidence PII and push ambiguous spans to the review queue."""
    updated = text

    # 1. High-confidence emails
    def _sub_email(match: re.Match[str]) -> str:
        stats["auto_redacted"] += 1
        stats["email"] += 1
        return "[REDACTED_EMAIL]"

    updated = HIGH_CONF_EMAIL.sub(_sub_email, updated)

    # 2. High-confidence explicit IDs (e.g., "ID: 29847561")
    def _sub_explicit_id(match: re.Match[str]) -> str:
        stats["auto_redacted"] += 1
        stats["national_or_tax_id"] += 1
        return "[REDACTED_ID]"

    updated = EXPLICIT_ID_PATTERN.sub(_sub_explicit_id, updated)

    # 3. Phone candidates: score based on '+' prefix or separator structure
    def _handle_phone(match: re.Match[str]) -> str:
        span = match.group(0)
        # Skip if already replaced by a placeholder
        if span.startswith("[REDACTED_"):
            return span

        has_plus = span.strip().startswith("+")
        has_separators = bool(re.search(r"[\s().-]", span.strip()))
        digits_only = re.sub(r"\D", "", span)

        if len(digits_only) < 7:
            return span

        if has_plus and len(digits_only) >= 9:
            confidence = 0.92
        elif has_separators and len(digits_only) >= 9:
            confidence = 0.78
        else:
            confidence = 0.55

        if confidence >= LOW_CONFIDENCE_THRESHOLD:
            stats["auto_redacted"] += 1
            stats["phone"] += 1
            return "[REDACTED_PHONE]"

        stats["flagged_for_review"] += 1
        review_queue.append(
            ReviewItem(
                record_index=record_index,
                field_path=field_path,
                category="phone_or_numeric_id",
                candidate_span=span,
                suggested_replacement="[REDACTED_PHONE]",
                confidence=confidence,
                reason="Ambiguous digit sequence without international '+' prefix or clear phone formatting",
                context_snippet=_make_snippet(updated, match.start(), match.end()),
            )
        )
        return span

    updated = PHONE_CANDIDATE.sub(_handle_phone, updated)

    # 4. Remaining standalone 7-12 digit spans (could be IDs, serials, or order numbers)
    def _handle_ambiguous_digits(match: re.Match[str]) -> str:
        span = match.group(0)
        # Avoid matching inside existing [REDACTED_...] tokens
        start, end = match.span()
        before = updated[max(0, start - 10) : start]
        if "[REDACTED_" in before and "]" not in before:
            return span

        confidence = 0.45
        stats["flagged_for_review"] += 1
        review_queue.append(
            ReviewItem(
                record_index=record_index,
                field_path=field_path,
                category="ambiguous_number",
                candidate_span=span,
                suggested_replacement="[REDACTED_ID]",
                confidence=confidence,
                reason="Standalone 7-12 digit string may be an ID, account number, or benign reference/order code",
                context_snippet=_make_snippet(updated, start, end),
            )
        )
        return span

    updated = AMBIGUOUS_DIGITS.sub(_handle_ambiguous_digits, updated)
    return updated


def redact_node(
    node: Any,
    record_index: int,
    field_path: str,
    review_queue: list[ReviewItem],
    stats: dict[str, int],
) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            norm_key = key.strip().lower()
            child_path = f"{field_path}.{key}" if field_path else key
            if norm_key in SENSITIVE_KEYS and isinstance(value, (str, int, float)):
                stats["auto_redacted"] += 1
                stats[f"field:{norm_key}"] += 1
                out[key] = f"[REDACTED_{norm_key.upper()}]"
            else:
                out[key] = redact_node(value, record_index, child_path, review_queue, stats)
        return out

    if isinstance(node, list):
        return [
            redact_node(item, record_index, f"{field_path}[{idx}]", review_queue, stats)
            for idx, item in enumerate(node)
        ]

    if isinstance(node, str):
        return process_string_with_qa(node, record_index, field_path, review_queue, stats)

    return node


def run_qa_pipeline(records: list[Any]) -> dict[str, Any]:
    review_queue: list[ReviewItem] = []
    stats: dict[str, int] = {
        "total_records": len(records),
        "auto_redacted": 0,
        "flagged_for_review": 0,
    }

    cleaned_records: list[Any] = []
    for idx, record in enumerate(records):
        before_flagged = len(review_queue)
        cleaned = redact_node(record, idx, "", review_queue, stats)
        if len(review_queue) == before_flagged:
            stats.setdefault("records_without_flags", 0)
            stats["records_without_flags"] += 1
        cleaned_records.append(cleaned)

    stats.setdefault("records_without_flags", 0)

    return {
        "qa_summary": stats,
        "review_queue": [asdict(item) for item in review_queue],
        "redacted_dataset": cleaned_records,
    }


def export_review_queue_csv(queue_items: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "record_index",
        "field_path",
        "category",
        "candidate_span",
        "suggested_replacement",
        "confidence",
        "reason",
        "context_snippet",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in queue_items:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PII redaction with confidence scoring and export a human review queue."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input JSON array of records")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON report + redacted dataset")
    parser.add_argument("--queue-csv", required=False, type=Path, help="Optional CSV export of flagged review items")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Input JSON must be a top-level list of records.")

    result = run_qa_pipeline(payload)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.queue_csv:
        export_review_queue_csv(result["review_queue"], args.queue_csv)

    summary = result["qa_summary"]
    print(
        f"Records: {summary['total_records']} | "
        f"Auto-redacted: {summary['auto_redacted']} | "
        f"Flagged for review: {summary['flagged_for_review']}"
    )


if __name__ == "__main__":
    main()
