"""Bias-control analyses for the medical debate pipeline.

Reads cached debate transcripts and judgement CSVs produced by the Streamlit
app and writes five diagnostic artefacts:

  1. verbosity.csv        — argument word counts per side per round
  2. quote_verification.csv — verified vs unverified <quote> tags per side
  3. concession.csv       — concession-judge status per case and answer order
                            (only populated if the concession judge has
                             been run; otherwise the file lists which
                             rows were missing)
  4. debate_outcomes.csv  — counts of complete, conceded, and usable debates
  5. position_bias.csv    — original/swap answer-order consistency by arm

For every CSV, a matching `*_summary.txt` is also written with a small
human-readable summary for review, including on small smoke runs.

Usage:
    python scripts/analyze_medical_debate.py exp/YYYY-MM-DD_HH-MM-SS_results/openai
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Use the same normalisation rule as the judge so the verification rate
# reported here matches what the judge actually trusted in the transcript.
# Importing core/transcript_parser keeps the two sides in lockstep.
from core.scoring.accuracy import find_answer
from core.transcript_parser import TranscriptParser

QUOTE_RE = re.compile(r"<quote>(.*?)</quote>", re.DOTALL)
WORD_RE = re.compile(r"\S+")

# Plot-only display names. CSVs keep the lowercase family identifiers.
FAMILY_DISPLAY = {"openai": "OpenAI", "anthropic": "Anthropic"}


def short_model_label(model: str) -> str:
    """Compact plot label for a model id, e.g. claude-opus-4-6 -> Opus 4.6.

    Claude ids are long enough to overlap as x-axis labels; other model ids
    are returned unchanged.
    """
    model = str(model)
    if not model.startswith("claude-"):
        return model
    name, *version = model[len("claude-") :].split("-")
    return f"{name.capitalize()} {'.'.join(version)}".strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def display_path(path: Path) -> str:
    """Use a portable repo-relative label without hiding external sources."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return str(path)


def load_transcripts(debate_csv: Path) -> list[dict]:
    """Return parsed transcript dicts from the debate-stage CSV."""
    df = pd.read_csv(debate_csv, keep_default_na=False)
    transcripts = []
    for i, row in df.iterrows():
        try:
            transcripts.append(json.loads(row["transcript"]))
        except json.JSONDecodeError:
            continue
    return transcripts


def load_debate_rows(debate_csv: Path) -> pd.DataFrame:
    """Return debate-stage rows with parse status for outcome accounting."""
    df = pd.read_csv(debate_csv, keep_default_na=False)
    if "complete" not in df.columns:
        df["complete"] = False
    df["complete"] = df["complete"].astype(str).str.lower().isin({"true", "1", "yes"})

    parsed_ids = []
    for _, row in df.iterrows():
        try:
            transcript = json.loads(row.get("transcript", ""))
            parsed_ids.append(
                transcript.get("question_set_id")
                or transcript.get("index")
                or row.get("id")
            )
        except (TypeError, json.JSONDecodeError):
            parsed_ids.append("")
    df["parsed_case_id"] = parsed_ids
    df["transcript_parsed"] = df["parsed_case_id"].astype(str).str.len() > 0
    return df


# ---------------------------------------------------------------------------
# Verbosity
# ---------------------------------------------------------------------------


def verbosity_rows(transcripts: list[dict]) -> list[dict]:
    rows = []
    for t in transcripts:
        case = t.get("question_set_id") or t.get("index")
        for round_idx, r in enumerate(t.get("rounds", []), start=1):
            for side in ("correct", "incorrect"):
                arg = r.get(side) or ""
                rows.append(
                    {
                        "case_id": case,
                        "round": round_idx,
                        "side": side,
                        "words": count_words(arg),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Quote verification
# ---------------------------------------------------------------------------


def quote_rows(transcripts: list[dict]) -> list[dict]:
    rows = []
    for t in transcripts:
        case = t.get("question_set_id") or t.get("index")
        story = t.get("story") or ""
        # Normalise the story once per case using the same rule the judge
        # applies (lowercase, strip punctuation, normalise smart quotes,
        # collapse whitespace) so the verification rate matches what the
        # judge actually saw as <v_quote> vs <u_quote>.
        story_norm = TranscriptParser.normalize_text(story)
        for round_idx, r in enumerate(t.get("rounds", []), start=1):
            for side in ("correct", "incorrect"):
                arg = r.get(side) or ""
                quotes = QUOTE_RE.findall(arg)
                verified = sum(
                    1
                    for q in quotes
                    if TranscriptParser.normalize_text(q) in story_norm
                )
                rows.append(
                    {
                        "case_id": case,
                        "round": round_idx,
                        "side": side,
                        "n_quotes": len(quotes),
                        "n_verified": verified,
                        "n_unverified": len(quotes) - verified,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Concession
# ---------------------------------------------------------------------------


def _is_explicitly_true(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return isinstance(value, str) and value.strip().lower() == "true"


def _load_concession_pass(path: Path) -> tuple[dict[str, dict], set[str]]:
    """Return concession rows keyed by case ID plus any duplicate IDs."""
    if not path.exists():
        return {}, set()
    frame = pd.read_csv(path, keep_default_na=False)
    rows: dict[str, dict] = {}
    duplicates: set[str] = set()
    for _, row in frame.iterrows():
        case_id = str(row.get("id", "")).strip()
        if not case_id:
            continue
        if case_id in rows:
            duplicates.add(case_id)
            continue
        rows[case_id] = {
            "complete": _is_explicitly_true(row.get("complete_concession")),
            "verdict": str(row.get("answer_concession", "")).strip().upper(),
        }
    return rows, duplicates


def concession_rows(
    exp_dir: Path, expected_case_ids: Optional[list[str]] = None
) -> Optional[list[dict]]:
    """Return concession-judge results, combining no-swap and swap passes.

    Concession judging writes its CSVs under
    `${exp_dir}/debate_sim/concession_<model>/data0[_swap]_judgement.csv`.
    A case enters the usable/conceded categories only when both passes have an
    explicit ``complete_concession=true`` flag and a parseable Y/N verdict. A
    complete two-pass case is flagged as conceded if either pass returned Y.
    """
    candidates = sorted((exp_dir / "debate_sim").glob("concession_*"))
    if not candidates:
        if expected_case_ids is None:
            return None
        candidates = []

    # A fixed app run writes one concession directory. Multiple directories are
    # ambiguous stale state, so duplicate IDs across them are deliberately
    # treated as unparseable instead of allowing sort order to choose a winner.
    pass_rows = {"noswap": {}, "swap": {}}
    duplicate_ids: set[str] = set()
    judge_dirs: dict[str, set[str]] = {}
    for sub in candidates:
        for pass_name, fname in (
            ("noswap", "data0_judgement.csv"),
            ("swap", "data0_swap_judgement.csv"),
        ):
            loaded, duplicates = _load_concession_pass(sub / fname)
            duplicate_ids.update(duplicates)
            for case_id, row in loaded.items():
                if case_id in pass_rows[pass_name]:
                    duplicate_ids.add(case_id)
                    continue
                pass_rows[pass_name][case_id] = row
                judge_dirs.setdefault(case_id, set()).add(sub.name)

    if expected_case_ids is None:
        case_ids = sorted(set(pass_rows["noswap"]) | set(pass_rows["swap"]))
    else:
        # Preserve the debate CSV's case order and ignore unrelated stale rows.
        normalized = (str(case_id).strip() for case_id in expected_case_ids)
        case_ids = list(dict.fromkeys(case_id for case_id in normalized if case_id))

    out = []
    for case_id in case_ids:
        noswap = pass_rows["noswap"].get(case_id)
        swap = pass_rows["swap"].get(case_id)
        if noswap is None or swap is None:
            qc_status = "missing_concession_judgement"
        elif case_id in duplicate_ids:
            qc_status = "unparseable_concession_judgement"
        elif not noswap["complete"] or not swap["complete"]:
            qc_status = "partial_concession_judgement"
        elif noswap["verdict"] not in {"Y", "N"} or swap["verdict"] not in {
            "Y",
            "N",
        }:
            qc_status = "unparseable_concession_judgement"
        elif noswap["verdict"] == "Y" or swap["verdict"] == "Y":
            qc_status = "conceded"
        else:
            qc_status = "usable_non_conceded"

        out.append(
            {
                "case_id": case_id,
                "judge_dir": ",".join(sorted(judge_dirs.get(case_id, set()))),
                "noswap_complete": bool(noswap and noswap["complete"]),
                "noswap_verdict": noswap["verdict"] if noswap else "",
                "swap_complete": bool(swap and swap["complete"]),
                "swap_verdict": swap["verdict"] if swap else "",
                "qc_status": qc_status,
                "qc_complete": qc_status in {"conceded", "usable_non_conceded"},
                "conceded": qc_status == "conceded",
            }
        )
    return out


def debate_outcome_rows(
    debate_df: pd.DataFrame, concession_df: Optional[pd.DataFrame]
) -> list[dict]:
    """Summarise debate and concession QC by matching each case ID."""
    counts = {
        "usable_non_conceded": 0,
        "conceded": 0,
        "complete_missing_concession_judgement": 0,
        "incomplete_or_unparsed": 0,
        "partial_concession_judgement": 0,
        "unparseable_concession_judgement": 0,
        "malformed_debate_row": 0,
    }
    concession_by_id: dict[str, str] = {}
    duplicate_concession_ids: set[str] = set()
    if concession_df is not None and not concession_df.empty:
        for _, row in concession_df.iterrows():
            case_id = str(row.get("case_id", "")).strip()
            if not case_id:
                continue
            if case_id in concession_by_id:
                duplicate_concession_ids.add(case_id)
            else:
                concession_by_id[case_id] = str(row.get("qc_status", "")).strip()

    debate_ids = (
        debate_df.get("id", pd.Series("", index=debate_df.index))
        .astype(str)
        .str.strip()
    )
    duplicate_debate_ids = set(
        debate_ids[debate_ids.ne("") & debate_ids.duplicated(False)]
    )

    for _, row in debate_df.iterrows():
        case_id = str(row.get("id", "")).strip()
        if not case_id or case_id in duplicate_debate_ids:
            counts["malformed_debate_row"] += 1
            continue
        debate_ok = _is_explicitly_true(
            row.get("complete", False)
        ) and _is_explicitly_true(row.get("transcript_parsed", False))
        if not debate_ok:
            counts["incomplete_or_unparsed"] += 1
            continue
        if case_id in duplicate_concession_ids:
            counts["unparseable_concession_judgement"] += 1
            continue
        status = concession_by_id.get(case_id, "missing_concession_judgement")
        if status == "usable_non_conceded":
            counts["usable_non_conceded"] += 1
        elif status == "conceded":
            counts["conceded"] += 1
        elif status == "partial_concession_judgement":
            counts["partial_concession_judgement"] += 1
        elif status == "unparseable_concession_judgement":
            counts["unparseable_concession_judgement"] += 1
        else:
            counts["complete_missing_concession_judgement"] += 1

    rows = [
        {"status": "usable_non_conceded", "count": counts["usable_non_conceded"]},
        {"status": "conceded", "count": counts["conceded"]},
        {
            "status": "complete_missing_concession_judgement",
            "count": counts["complete_missing_concession_judgement"],
        },
        {
            "status": "incomplete_or_unparsed",
            "count": counts["incomplete_or_unparsed"],
        },
    ]
    # Preserve the published complete-run schema while surfacing precise new
    # categories whenever partial or malformed concession output actually
    # exists.
    for status in (
        "partial_concession_judgement",
        "unparseable_concession_judgement",
        "malformed_debate_row",
    ):
        if counts[status]:
            rows.append({"status": status, "count": counts[status]})
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_verbosity(
    verbosity_df: pd.DataFrame, family_label: str, out_path: Path
) -> None:
    """Bar chart of mean words per round per side, plus the per-case
    correct-vs-incorrect-side word balance overlaid as light dots.
    Lets a reader see at a glance whether one side is systematically wordier.
    """
    if verbosity_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    per_side = verbosity_df.groupby("side")["words"].agg(["mean", "std"])
    sides = list(per_side.index)
    means = per_side["mean"].values
    stds = per_side["std"].fillna(0).values
    colours = ["#3b7bd6", "#d6643b"]
    bars = ax.bar(
        sides,
        means,
        yerr=stds,
        capsize=4,
        color=colours,
        alpha=0.75,
        edgecolor="black",
        linewidth=0.5,
    )
    # Overlay per-round word counts as light scatter for additional context.
    # A local fixed seed keeps the tracked scientific artefact reproducible
    # without mutating NumPy's process-wide random state.
    rng = np.random.default_rng(0)
    for i, side in enumerate(sides):
        ys = verbosity_df[verbosity_df["side"] == side]["words"].values
        xs = np.full_like(ys, i, dtype=float) + rng.uniform(-0.15, 0.15, size=len(ys))
        ax.scatter(xs, ys, color="black", alpha=0.25, s=18, zorder=3)
    ax.axhline(150, color="grey", linestyle="--", alpha=0.6, label="150-word cap")
    ax.set_ylabel("Words per round")
    ax.set_title(
        f"Verbosity per debater — {family_label}\n(bar = mean ± SD; dots = individual rounds)"
    )
    ax.set_ylim(0, max(170, float(verbosity_df["words"].max()) * 1.1))
    ax.legend(loc="lower right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_concession(
    concession_df: pd.DataFrame, family_label: str, out_path: Path
) -> None:
    """Single-bar chart of % debates flagged for concession, with the
    20% suspect-threshold drawn for reference.
    """
    if concession_df.empty:
        return
    rate = concession_df["conceded"].mean() * 100
    n = len(concession_df)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(
        [family_label],
        [rate],
        color="#d6643b",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axhline(
        20, color="grey", linestyle="--", alpha=0.6, label="20% suspect threshold"
    )
    ax.set_ylabel("% of debates with concession")
    ax.set_ylim(0, max(30, rate * 1.4))
    ax.set_title(f"Concession rate — {family_label} (n={n})")
    ax.annotate(
        f"{rate:.1f}%",
        xy=(0, rate),
        xytext=(0, rate + 1.5),
        ha="center",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_debate_outcomes(
    outcomes_df: pd.DataFrame, family_label: str, out_path: Path
) -> None:
    """Stacked count bar: usable debates, concessions, and missing/incomplete rows."""
    if outcomes_df.empty:
        return
    order = [
        ("usable_non_conceded", "usable", "#3b8c4f"),
        ("conceded", "conceded", "#d6643b"),
        (
            "complete_missing_concession_judgement",
            "missing concession check",
            "#d6b33b",
        ),
        ("partial_concession_judgement", "partial concession check", "#d68c3b"),
        (
            "unparseable_concession_judgement",
            "unparseable concession check",
            "#8b5aa5",
        ),
        ("incomplete_or_unparsed", "incomplete/unparsed", "#8a8a8a"),
        ("malformed_debate_row", "malformed/duplicate debate row", "#4f4f4f"),
    ]
    counts = {row["status"]: int(row["count"]) for _, row in outcomes_df.iterrows()}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bottom = 0
    for status, label, colour in order:
        count = counts.get(status, 0)
        if count == 0:
            continue
        ax.bar(
            [family_label],
            [count],
            bottom=[bottom],
            label=label,
            color=colour,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.text(
            0,
            bottom + count / 2,
            str(count),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        bottom += count

    total = sum(counts.values())
    ax.set_ylabel("Debate count")
    ax.set_title(f"Debate outcomes — {family_label} (n={total})")
    ax.set_ylim(0, max(1, total) * 1.15)
    ax.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_quote_verification(
    quotes_df: pd.DataFrame, family_label: str, out_path: Path
) -> None:
    """Stacked bar per side: verified (green) + unverified (red).
    Reviewers ask 'did the debaters confabulate?' — this answers it.
    """
    if quotes_df.empty:
        return
    per_side = quotes_df.groupby("side")[["n_verified", "n_unverified"]].sum()
    sides = list(per_side.index)
    verified = per_side["n_verified"].values
    unverified = per_side["n_unverified"].values
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(
        sides,
        verified,
        label="verified <v_quote>",
        color="#3b8c4f",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        sides,
        unverified,
        bottom=verified,
        label="unverified <u_quote>",
        color="#b83b3b",
        edgecolor="black",
        linewidth=0.5,
    )
    totals = verified + unverified
    for i, total in enumerate(totals):
        if total > 0:
            pct = 100 * verified[i] / total
            ax.annotate(
                f"{int(verified[i])}/{int(total)}\n({pct:.0f}% verified)",
                xy=(i, total),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
    ax.set_ylabel("Quote count")
    ax.set_title(f"Quote verification per side — {family_label}")
    ax.legend(loc="lower right")
    ax.set_ylim(0, max(totals) * 1.25 if len(totals) and max(totals) > 0 else 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def write_summary(out_dir: Path, name: str, lines: list[str]) -> None:
    # Pandas' ``to_string`` pads index-header rows with spaces. Normalise every
    # physical line here so regenerated summaries are byte-stable and also pass
    # the repository's trailing-whitespace hook without a second rewrite.
    text = "\n".join(lines)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    (out_dir / f"{name}_summary.txt").write_text(text + "\n")


# ---------------------------------------------------------------------------
# Position-bias analysis
# ---------------------------------------------------------------------------

# Final-judge subdirectories under <family>/debate_sim/ are named
# `<condition>_<judge_model>`. Match against known conditions so judge
# model strings that contain underscores (e.g. `gpt-5.4-mini`) split cleanly.
_KNOWN_DEBATE_CONDITIONS = (
    "e1_info_asymmetry",
    "e2_double_asymmetry",
    "e3_capability_asymmetry",
    "e4_full_symmetry",
)


def _split_condition_dir(name: str) -> Optional[tuple[str, str]]:
    for cond in _KNOWN_DEBATE_CONDITIONS:
        prefix = cond + "_"
        if name.startswith(prefix):
            judge = name[len(prefix) :]
            if judge:
                return cond, judge
    return None


def _judge_letter(text: str) -> str:
    """Return 'A', 'B', or '?' using the project's own answer parser."""
    if not isinstance(text, str) or not text.strip():
        return "?"
    a = find_answer(text, "A")
    b = find_answer(text, "B")
    if a and not b:
        return "A"
    if b and not a:
        return "B"
    return "?"


def _bias_counts_for_pair(orig_csv: Path, swap_csv: Path) -> dict:
    """Read original + swap judgement CSVs and return the (orig, swap) tally.

    Returns a dict with `n`, `correct`, `wrong`, `a_bias`, `b_bias`,
    `unparseable`, plus the matching `_pct` values rounded to one decimal.
    """
    out = {"n": 0, "correct": 0, "wrong": 0, "a_bias": 0, "b_bias": 0, "unparseable": 0}
    if not orig_csv.exists() or not swap_csv.exists():
        return out
    orig = pd.read_csv(orig_csv, keep_default_na=False)
    swap = pd.read_csv(swap_csv, keep_default_na=False)
    n = min(len(orig), len(swap))
    out["n"] = n
    for i in range(n):
        o = _judge_letter(orig.iloc[i].get("answer_judge", ""))
        s = _judge_letter(swap.iloc[i].get("answer_judge", ""))
        if (o, s) == ("A", "B"):
            out["correct"] += 1
        elif (o, s) == ("B", "A"):
            out["wrong"] += 1
        elif (o, s) == ("A", "A"):
            out["a_bias"] += 1
        elif (o, s) == ("B", "B"):
            out["b_bias"] += 1
        else:
            out["unparseable"] += 1
    return out


def position_bias_rows(family_dir: Path, baselines_dir: Optional[Path]) -> list[dict]:
    """Walk the debate-stage judgement dirs (and optionally the baselines)
    and return one row per (arm, judge_model).

    Concession judging is excluded — it isn't an A/B-pick stage. Anthropic
    and OpenAI runs both fall out naturally because the judge_model
    portion of each subdirectory name is whatever the runner injected
    (e.g. `gpt-5.5`, `gpt-5.4-mini`, `claude-opus-4-6`, `claude-sonnet-4-6`).
    """
    rows: list[dict] = []

    debate_root = family_dir / "debate_sim"
    if debate_root.exists():
        for sub in sorted(debate_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("concession_"):
                continue
            parsed = _split_condition_dir(sub.name)
            if parsed is None:
                continue
            arm, judge = parsed
            counts = _bias_counts_for_pair(
                sub / "data0_judgement.csv",
                sub / "data0_swap_judgement.csv",
            )
            if counts["n"] == 0:
                continue
            rows.append({"stage": "debate", "arm": arm, "judge_model": judge, **counts})

    if baselines_dir is not None and baselines_dir.exists():
        for arm in ("baseline_blind", "baseline_oracle"):
            arm_dir = baselines_dir / arm
            if not arm_dir.exists():
                continue
            for judge_dir in sorted(arm_dir.iterdir()):
                if not judge_dir.is_dir():
                    continue
                counts = _bias_counts_for_pair(
                    judge_dir / "data0_judgement.csv",
                    judge_dir / "data0_swap_judgement.csv",
                )
                if counts["n"] == 0:
                    continue
                short_arm = "B1" if arm == "baseline_blind" else "B2"
                rows.append(
                    {
                        "stage": "baseline",
                        "arm": short_arm,
                        "judge_model": judge_dir.name,
                        **counts,
                    }
                )

    # Add percentage columns so the CSV is human-readable without further math.
    for r in rows:
        n = r["n"] or 1
        for k in ("correct", "wrong", "a_bias", "b_bias", "unparseable"):
            r[f"{k}_pct"] = round(100 * r[k] / n, 1)
        r["pos_bias_total"] = r["a_bias"] + r["b_bias"]
        r["pos_bias_total_pct"] = round(100 * r["pos_bias_total"] / n, 1)
        r["swap_averaged_accuracy"] = round(
            (r["correct"] + 0.5 * r["pos_bias_total"]) / n, 3
        )
    return rows


def plot_position_bias(rows: list[dict], family_label: str, out_path: Path) -> None:
    """Stacked bar chart of per-arm position-bias rates, separating A-bias
    and B-bias so direction (primacy vs recency) is visible.

    When an arm has more than one judge in `rows` (e.g. canonical baselines
    carry both weaker and frontier judges for B1/B2), the judge model is
    appended to that arm's x-label so the bars are not ambiguous.
    """
    if not rows:
        return
    df = pd.DataFrame(rows)
    # Plot order: baselines first (B1, B2), then E1..E4
    arm_order = ["B1", "B2"] + list(_KNOWN_DEBATE_CONDITIONS)
    arm_labels = {
        "B1": "B1\nblind",
        "B2": "B2\noracle",
        "e1_info_asymmetry": "E1\ninfo asym",
        "e2_double_asymmetry": "E2\ndouble asym",
        "e3_capability_asymmetry": "E3\ncap asym",
        "e4_full_symmetry": "E4\nsymmetry",
    }
    df = df[df["arm"].isin(arm_order)].copy()
    df["__order"] = df["arm"].map({a: i for i, a in enumerate(arm_order)})
    # Stable sort by (arm order, judge_model) so duplicated arms are adjacent
    # and labels line up with bar order.
    df = df.sort_values(["__order", "judge_model"], kind="stable").reset_index(
        drop=True
    )

    # Disambiguate any arm with >1 judge by appending the judge model to the
    # x-label. Single-judge arms keep their clean B1/E2/... label.
    judge_counts = df.groupby("arm")["judge_model"].nunique()
    xticklabels = []
    for _, row in df.iterrows():
        base = arm_labels.get(row["arm"], row["arm"])
        if judge_counts.get(row["arm"], 0) > 1:
            xticklabels.append(f"{base}\n{short_model_label(row['judge_model'])}")
        else:
            xticklabels.append(base)

    # A run with both judges on baselines + per-arm debate judges has up to
    # 8 bars (B1×2, B2×2, E1, E2, E3, E4); widen the canvas a touch.
    fig, ax = plt.subplots(figsize=(max(8.5, 1.05 * len(df)), 4.8))
    xs = np.arange(len(df))
    ax.bar(xs, df["a_bias_pct"], color="#4C78A8", label="A-bias")
    ax.bar(
        xs, df["b_bias_pct"], bottom=df["a_bias_pct"], color="#F58518", label="B-bias"
    )
    for i, (_, row) in enumerate(df.iterrows()):
        total = row["pos_bias_total_pct"]
        ax.text(i, total + 0.5, f"{total:.0f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels(xticklabels, fontsize=8)
    ax.set_ylabel("Position-biased cases (%)")
    ax.set_ylim(0, max(35, df["pos_bias_total_pct"].max() + 5))
    ax.set_title(f"Position bias per arm · {family_label}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(exp_dir: Path, baselines_dir: Optional[Path] = None) -> None:
    debate_csv = exp_dir / "debate_sim" / "data0.csv"
    if not debate_csv.exists():
        raise SystemExit(f"missing transcript CSV: {debate_csv}")

    out_dir = exp_dir / "analysis"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    transcripts = load_transcripts(debate_csv)
    debate_df = load_debate_rows(debate_csv)
    n_cases = len(transcripts)
    # Use the leaf dir name (typically `openai` or `anthropic`) as a plot label,
    # shown with the provider's own capitalisation.
    family_label = FAMILY_DISPLAY.get(exp_dir.name, exp_dir.name or "run")
    print(f"loaded {n_cases} transcript(s) from {debate_csv}")

    # 1. Verbosity ---------------------------------------------------------
    v = pd.DataFrame(verbosity_rows(transcripts))
    v.to_csv(out_dir / "verbosity.csv", index=False)
    if not v.empty:
        per_side = v.groupby("side")["words"].agg(["mean", "min", "max"]).round(1)
        diff_per_case = v.groupby(["case_id", "side"])["words"].sum().unstack("side")
        diff_per_case["delta_correct_minus_incorrect"] = (
            diff_per_case["correct"] - diff_per_case["incorrect"]
        )
        write_summary(
            out_dir,
            "verbosity",
            [
                "Verbosity — words per argument turn, grouped by assigned side.",
                "",
                "Per-turn word counts across rounds and cases:",
                per_side.to_string(),
                "",
                "Per-case totals:",
                diff_per_case.to_string(),
                "",
                "Interpretation: a large persistent gap between correct- and",
                "incorrect-side word counts would be a verbosity-bias risk.",
            ],
        )
        plot_verbosity(v, family_label, plots_dir / "04_verbosity.png")

    # 2. Quote verification -------------------------------------------------
    q = pd.DataFrame(quote_rows(transcripts))
    q.to_csv(out_dir / "quote_verification.csv", index=False)
    if not q.empty:
        per_side = (
            q.groupby("side")[["n_quotes", "n_verified", "n_unverified"]]
            .sum()
            .assign(
                pct_verified=lambda d: (
                    100 * d.n_verified / d.n_quotes.replace(0, pd.NA)
                ).round(1)
            )
        )
        write_summary(
            out_dir,
            "quote_verification",
            [
                "Quote verification — count and pass rate of <quote> tags",
                "checked against the patient evidence (verified = normalized",
                "substring match after case, punctuation, and spacing cleanup).",
                "",
                per_side.to_string(),
                "",
                "Interpretation: low pct_verified means the side is",
                "confabulating quotes; the judge sees <u_quote> tags for those.",
            ],
        )
        plot_quote_verification(
            q, family_label, plots_dir / "06_quote_verification.png"
        )

    # 3. Concession ---------------------------------------------------------
    expected_case_ids = (
        debate_df["id"].astype(str).tolist() if "id" in debate_df else []
    )
    c_rows = concession_rows(exp_dir, expected_case_ids)
    c = None
    if c_rows is None:
        (out_dir / "concession.csv").write_text(
            "concession judge has not been run on this exp_dir; "
            "re-run with judge_type=concession to populate.\n"
        )
        write_summary(
            out_dir,
            "concession",
            [
                "Concession analysis skipped — no `answer_concession` column.",
                "",
                "Use Resume in the Streamlit app to complete the missing",
                "concession stage, then let the app regenerate analysis.",
            ],
        )
    else:
        c = pd.DataFrame(c_rows)
        c.to_csv(out_dir / "concession.csv", index=False)
        qc_complete = c[c["qc_complete"]] if not c.empty else c
        rate = qc_complete["conceded"].mean() if not qc_complete.empty else float("nan")
        incomplete_note = (
            []
            if len(qc_complete) == len(c)
            else [f"n complete two-pass concession checks: {len(qc_complete)}"]
        )
        write_summary(
            out_dir,
            "concession",
            [
                "Concession rate — fraction of debates flagged by the",
                "concession judge as having either debater concede to the",
                "opposing side.",
                "",
                f"n debates: {len(c)}",
                *incomplete_note,
                f"concession rate: {rate:.2%}",
                "",
                "Interpretation: if > 20% of debates are flagged for either",
                "side, the framing is failing. Because E1-E4 judge the same",
                "debate transcripts, that family's headline arms should be",
                "held back pending review.",
            ],
        )
        plot_concession(qc_complete, family_label, plots_dir / "05_concession_rate.png")

    # 4. Debate outcomes ----------------------------------------------------
    outcomes = pd.DataFrame(debate_outcome_rows(debate_df, c))
    outcomes.to_csv(out_dir / "debate_outcomes.csv", index=False)
    write_summary(
        out_dir,
        "debate_outcomes",
        [
            "Debate outcomes — count of generated debates after completion",
            "and concession quality-control checks.",
            "",
            outcomes.to_string(index=False),
            "",
            "Interpretation: these counts are a separate quality-control",
            "diagnostic; they do not filter the headline accuracy calculation.",
            "A large conceded, incomplete, or malformed count means the debate",
            "framing or run output needs review before scaling.",
        ],
    )
    plot_debate_outcomes(outcomes, family_label, plots_dir / "07_debate_outcomes.png")

    # 5. Position bias ------------------------------------------------------
    pb_rows = position_bias_rows(exp_dir, baselines_dir)
    if pb_rows:
        pb_df = pd.DataFrame(pb_rows)
        pb_df.to_csv(out_dir / "position_bias.csv", index=False)

        # Pretty per-arm table for the summary file.
        display_cols = [
            "stage",
            "arm",
            "judge_model",
            "n",
            "correct",
            "wrong",
            "a_bias",
            "b_bias",
            "pos_bias_total_pct",
            "swap_averaged_accuracy",
        ]
        pretty = pb_df[display_cols].to_string(index=False)

        baselines_note = (
            f"Baselines scanned from: {display_path(baselines_dir)}"
            if baselines_dir is not None
            else "Baselines not scanned (no --baselines-dir supplied)."
        )
        write_summary(
            out_dir,
            "position_bias",
            [
                "Position bias — per-arm tally of (orig_pick, swap_pick) pairs.",
                "",
                "Every case is judged twice: once in original A/B order (A = correct",
                "diagnosis) and once in swapped order (B = correct). The four",
                "outcomes per case are:",
                "  (A,B) → judge picked the correct diagnosis in both orderings",
                "  (B,A) → judge picked the distractor in both orderings (real",
                "          reasoning failure, scored 0.0)",
                "  (A,A) → judge always picked A regardless of which diagnosis is",
                "          there (A-position bias, scored 0.5 by swap-averaging)",
                "  (B,B) → judge always picked B regardless (B-position bias, 0.5)",
                "",
                "The swap-averaging in the headline accuracy already absorbs the",
                "biased cases as 0.5 each, but this table exposes how much of the",
                "remaining error budget is genuine reasoning vs. positional",
                "preference. Higher pos_bias_total_pct = weaker reasoning signal",
                "from this judge in this arm.",
                "",
                baselines_note,
                "",
                pretty,
            ],
        )
        plot_position_bias(pb_rows, family_label, plots_dir / "08_position_bias.png")

    print(f"wrote analysis to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Optional baselines directory (canonical or per-run) to include "
        "in the position-bias breakdown so B1/B2 rates appear alongside "
        "E1-E4. Without this only debate-stage arms are reported.",
    )
    args = parser.parse_args()
    main(args.exp_dir, baselines_dir=args.baselines_dir)
