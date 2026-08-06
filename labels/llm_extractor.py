"""LLM-based radiology report label extractor for RSNA Knee Abnormality Detection."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from labels._common import (
    TARGETS,
    default_train_path,
    labels_to_dataframe,
    print_validation_results,
    validate_against_gold,
)

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 30
DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
}

SYSTEM_PROMPT = """You are an expert musculoskeletal radiologist extracting structured knee MRI findings from radiology reports for a machine learning competition.

Rules:
- Read reports in ANY language directly; do NOT translate.
- Distinguish explicit negation/normality ("intact", "no tear", "within normal limits") from silence (finding not discussed).
- Distinguish hedging/uncertainty ("possible", "cannot exclude", "suspicious for") from confident statements.
- Assign GRADED scores on [0,1], not binary thresholds. The competition metric is rank-based AUC.
- Fail closed: if unclear or not mentioned, use low score with low confidence and mentioned=false.
- Output ONLY valid JSON matching the requested schema. No markdown fences or commentary."""

USER_PROMPT_TEMPLATE = """Extract all 12 knee abnormality targets from this radiology report.

## Clinical rubric (per target)

1. **ACL** (Anterior Cruciate Ligament): tear, rupture, disruption, laxity, sprain, partial/full thickness injury, or chronic ACL deficiency. Negative: intact, normal, preserved, no tear. Uncertain: possible/partial tear if hedged.

2. **MCL** (Medial Collateral Ligament): tear, sprain, injury, thickening with injury pattern, partial rupture. Negative: intact/normal medial collateral. Do not confuse with medial meniscus.

3. **Medial Meniscus**: tear (horizontal, vertical, radial, bucket-handle, root), degeneration with tear, maceration, displaced fragment. Negative: intact/normal medial meniscus.

4. **Lateral Meniscus**: same pathology patterns as medial, lateral side. Negative: intact/normal lateral meniscus.

5. **Medial OA** (Medial compartment osteoarthritis): cartilage loss/chondropathy/chondromalacia, joint space narrowing, osteophytes, subchondral sclerosis/cysts in medial femorotibial compartment. Negative: preserved cartilage / no OA in medial compartment.

6. **Lateral OA**: same as medial OA but in lateral femorotibial compartment.

7. **PF OA** (Patellofemoral osteoarthritis): patellar or trochlear cartilage loss, chondromalacia patellae, patellofemoral joint space narrowing/osteophytes. Negative: preserved patellofemoral cartilage.

8. **Effusion**: joint effusion, synovial fluid, hydrarthrosis, fluid distension. Grade by size: trace/minimal → mild → moderate → large/tense. Negative: no effusion.

9. **Synovitis**: synovial thickening, synovial proliferation/hypertrophy, active synovitis, pannus. Negative: no synovitis. Note: may be implied by effusion but score synovitis only if synovium is discussed.

10. **Baker's** (Baker cyst / popliteal cyst): popliteal cyst, Baker cyst, gastrocnemius-semimembranosus bursitis with cyst. Negative: no Baker/popliteal cyst.

11. **Contusion** (Bone marrow contusion/bruise): bone marrow edema/contusion from trauma, bone bruise, kissing contusions. NOT reactive subchondral edema beneath cartilage defects alone (that is degenerative).

12. **Fracture**: acute/subacute fracture, stress fracture, avulsion fracture, cortical disruption. Negative: no fracture. Exclude microfracture surgery/prophylaxis mentions.

## Scoring anchors
- 0.0 + mentioned=false: finding not discussed (silence; NOT a confident negative)
- 0.05 + mentioned=true: explicit negation/normality ("no tear", "intact")
- 0.40: uncertain/hedged ("possible", "cannot exclude")
- 0.50: trace/minimal
- 0.65: mild
- 0.80: moderate/unqualified present
- 0.95: marked/severe/large

## Confidence [0,1]
- High (0.85-1.0): explicit, unambiguous statement
- Medium (0.5-0.8): hedged or inferred from clear context
- Low (0.05-0.4): silence or very weak inference

## Report
```
{report}
```

Return JSON:
{{
  "findings": {{
    "ACL": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "MCL": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Medial Meniscus": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Lateral Meniscus": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Medial OA": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Lateral OA": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "PF OA": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Effusion": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Synovitis": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Baker's": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Contusion": {{"score": 0.0, "confidence": 0.05, "mentioned": false}},
    "Fracture": {{"score": 0.0, "confidence": 0.05, "mentioned": false}}
  }}
}}"""


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _default_finding() -> dict[str, float | bool]:
    return {"score": 0.0, "confidence": 0.05, "mentioned": False}


def _parse_llm_response(raw: str) -> dict[str, dict[str, float | bool]]:
    """Parse and validate LLM JSON output."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()
        if text.startswith("json"):
            text = text[4:].strip()

    data = json.loads(text)
    findings = data.get("findings", data)

    result: dict[str, dict[str, float | bool]] = {}
    for target in TARGETS:
        entry = findings.get(target, _default_finding())
        if not isinstance(entry, dict):
            entry = _default_finding()
        score = _clamp(float(entry.get("score", 0.0)))
        conf = _clamp(float(entry.get("confidence", 0.05)))
        mentioned = bool(entry.get("mentioned", score > 0.05 or conf > 0.2))
        if not mentioned:
            score = 0.0
            conf = min(conf, 0.15)
        result[target] = {"score": score, "confidence": conf, "mentioned": mentioned}
    return result


async def _call_openai(
    client: Any,
    report: str,
    *,
    model: str,
    max_retries: int = 3,
) -> dict[str, dict[str, float | bool]]:
    from openai import AsyncOpenAI

    assert isinstance(client, AsyncOpenAI)
    prompt = USER_PROMPT_TEMPLATE.format(report=report[:12000])

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or "{}"
            return _parse_llm_response(content)
        except Exception as exc:
            last_error = exc
            wait = 2 ** attempt
            logger.warning("OpenAI attempt %d failed: %s; retrying in %ds", attempt + 1, exc, wait)
            await asyncio.sleep(wait)
    raise RuntimeError(f"OpenAI call failed after {max_retries} retries: {last_error}")


async def _call_anthropic(
    client: Any,
    report: str,
    *,
    model: str,
    max_retries: int = 3,
) -> dict[str, dict[str, float | bool]]:
    from anthropic import AsyncAnthropic

    assert isinstance(client, AsyncAnthropic)
    prompt = USER_PROMPT_TEMPLATE.format(report=report[:12000])

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=2048,
                temperature=0.0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.content[0].text
            return _parse_llm_response(content)
        except Exception as exc:
            last_error = exc
            wait = 2 ** attempt
            logger.warning("Anthropic attempt %d failed: %s; retrying in %ds", attempt + 1, exc, wait)
            await asyncio.sleep(wait)
    raise RuntimeError(f"Anthropic call failed after {max_retries} retries: {last_error}")


async def extract_report_async(
    client: Any,
    report: str,
    *,
    provider: str,
    model: str,
) -> dict[str, dict[str, float | bool]]:
    """Extract labels from one report using the configured LLM provider."""
    if not report or not str(report).strip():
        return {t: _default_finding() for t in TARGETS}

    if provider == "openai":
        return await _call_openai(client, str(report), model=model)
    if provider == "anthropic":
        return await _call_anthropic(client, str(report), model=model)
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Use 'openai' or 'anthropic'.")


async def extract_batch_async(
    reports: list[tuple[str, str]],
    *,
    provider: str,
    model: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrency: int | None = None,
) -> list[dict[str, dict[str, float | bool]]]:
    """Extract labels for a batch of (StudyInstanceUID, report) pairs."""
    if provider == "openai":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    elif provider == "anthropic":
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")

    concurrency = max_concurrency or batch_size
    semaphore = asyncio.Semaphore(concurrency)
    results: list[dict[str, dict[str, float | bool]] | None] = [None] * len(reports)

    async def _worker(idx: int, _uid: str, report: str) -> None:
        async with semaphore:
            try:
                results[idx] = await extract_report_async(
                    client, report, provider=provider, model=model
                )
            except Exception as exc:
                logger.error("Failed on study index %d: %s", idx, exc)
                results[idx] = {t: _default_finding() for t in TARGETS}

    for start in range(0, len(reports), batch_size):
        end = min(start + batch_size, len(reports))
        chunk = reports[start:end]
        tasks = [
            asyncio.create_task(_worker(start + i, uid, report))
            for i, (uid, report) in enumerate(chunk)
        ]
        await asyncio.gather(*tasks)
        logger.info("Processed %d / %d reports", end, len(reports))

    return [r if r is not None else {t: _default_finding() for t in TARGETS} for r in results]


def extract_reports(
    df: pd.DataFrame,
    *,
    provider: str | None = None,
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    report_col: str = "Report",
) -> pd.DataFrame:
    """Synchronous wrapper around async LLM extraction."""
    provider = provider or os.environ.get("LLM_PROVIDER", "openai").lower()
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider, DEFAULT_MODELS["openai"])

    pairs = list(
        zip(
            df["StudyInstanceUID"].astype(str).tolist(),
            df[report_col].fillna("").astype(str).tolist(),
            strict=True,
        )
    )

    labels = asyncio.run(
        extract_batch_async(pairs, provider=provider, model=model, batch_size=batch_size)
    )
    return labels_to_dataframe([p[0] for p in pairs], labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM-based knee report label extractor")
    parser.add_argument("--input", type=Path, default=default_train_path(), help="train.csv path")
    parser.add_argument("--output", type=Path, default=Path("labels_llm.parquet"), help="Output parquet")
    parser.add_argument("--validate", action="store_true", help="Compute AUC vs gold labels")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Async batch size (20-50)")
    parser.add_argument("--provider", type=str, default=None, help="openai or anthropic (or LLM_PROVIDER env)")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N reports (debug)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    provider = (args.provider or os.environ.get("LLM_PROVIDER", "openai")).lower()
    if provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY not set.")
        return 1
    if provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        logger.error("ANTHROPIC_API_KEY not set.")
        return 1

    if not args.input.exists():
        logger.error("Input file not found: %s", args.input)
        return 1

    logger.info("Loading %s", args.input)
    train_df = pd.read_csv(args.input)
    if args.limit:
        train_df = train_df.head(args.limit)
        logger.info("Limited to %d reports", len(train_df))

    model = args.model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    logger.info("Extracting with provider=%s model=%s batch_size=%d", provider, model, args.batch_size)

    labels_df = extract_reports(
        train_df,
        provider=provider,
        model=model,
        batch_size=args.batch_size,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    labels_df.to_parquet(args.output, index=False)
    logger.info("Wrote %s (%d rows)", args.output, len(labels_df))

    if args.validate:
        results = validate_against_gold(labels_df, train_df)
        print_validation_results(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
