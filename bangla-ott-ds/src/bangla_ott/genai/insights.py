"""Turn analytics tables into a short weekly brief for the content team.

The numbers are computed in pandas; the LLM (optional) only rewrites them as
prose and is told not to add numbers of its own. Without an LLM a template
brief is returned.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from .llm import LLM


def facts(kpis: dict, scorecard: pd.DataFrame, acquisition: pd.DataFrame, festival: pd.DataFrame,
          cross_border: pd.DataFrame, churn_metrics: pd.DataFrame | None = None) -> dict:
    top = scorecard.head(5)
    fest = festival.groupby("festival")["minutes_per_day_change_pct"].agg(["min", "max"]).round(1)
    f = {
        "kpis": {k: round(v, 3) if isinstance(v, float) else v for k, v in kpis.items()},
        "top_titles_by_hours": [{"title": r.title, "origin": r.origin, "hours": round(r.hours),
                                 "finish_rate": None if pd.isna(r.finish_rate) else round(r.finish_rate, 2)}
                                for r in top.itertuples()],
        "top_acquisition_titles": acquisition.head(3)["title"].tolist(),
        "festival_minutes_change_pct_range": {k: [v["min"], v["max"]] for k, v in fest.iterrows()},
        "bangladesh_viewers_bd_made_share_pct": float(cross_border.loc["bangladesh", "bangladesh_made_%"]),
        "kolkata_viewers_bd_made_share_pct": float(cross_border.loc["kolkata", "bangladesh_made_%"]),
    }
    if churn_metrics is not None:
        best = churn_metrics.sort_values("roc_auc", ascending=False).iloc[0]
        f["churn_model"] = {"model": best["model"], "roc_auc": round(best["roc_auc"], 3),
                            "lift_at_10pct": round(best["lift@10%"], 2)}
    return f


def template_brief(f: dict, language: str = "English") -> str:
    """Brief built only from the computed facts (used when no LLM is set)."""
    if language != "Bengali":
        return _template_en(f)
    k = f["kpis"]
    t = f["top_titles_by_hours"]
    lines = [
        f"- **সক্রিয় গ্রাহক:** {k['active_subscribers']:,} · **৩০ দিনে দেখা:** {k['watch_hours_30d']:,.0f} ঘণ্টা "
        f"· **দর্শক প্রতি:** {k['hours_per_viewer_30d']:.1f} ঘণ্টা",
        f"- **মাসিক প্ল্যানে চার্ন:** প্রতি রিনিউয়ে {100 * k['monthly_plan_churn_rate']:.1f}%",
        "- **সবচেয়ে বেশি দেখা:** " + ", ".join(f"{x['title']} ({x['hours']:,} ঘণ্টা)" for x in t[:3]),
        "- **নতুন গ্রাহক আনছে:** " + ", ".join(f["top_acquisition_titles"]),
        f"- **সীমান্ত পেরিয়ে দেখা:** বাংলাদেশের দর্শকের {f['bangladesh_viewers_bd_made_share_pct']}% সময় যায় "
        f"বাংলাদেশি কনটেন্টে, কলকাতার দর্শকের {f['kolkata_viewers_bd_made_share_pct']}%।",
    ]
    if "churn_model" in f:
        c = f["churn_model"]
        lines.append(f"- **চার্ন মডেল:** ROC-AUC {c['roc_auc']}, ঝুঁকির শীর্ষ ১০%-এ {c['lift_at_10pct']}× বেশি চার্ন।")
    return "\n".join(lines)


def _template_en(f: dict) -> str:
    k = f["kpis"]
    t = f["top_titles_by_hours"]
    lines = [
        f"- **Active subscribers:** {k['active_subscribers']:,} · **watch-hours (30 d):** {k['watch_hours_30d']:,.0f} "
        f"· **hours per viewer:** {k['hours_per_viewer_30d']:.1f}",
        f"- **Monthly-plan churn per renewal:** {100 * k['monthly_plan_churn_rate']:.1f}%",
        "- **Most watched:** " + ", ".join(f"{x['title']} ({x['hours']:,} h)" for x in t[:3]),
        "- **Bringing in new subscribers:** " + ", ".join(f["top_acquisition_titles"]),
        f"- **Cross-border viewing:** Bangladesh viewers spend {f['bangladesh_viewers_bd_made_share_pct']}% of their "
        f"time on Bangladeshi titles; Kolkata viewers {f['kolkata_viewers_bd_made_share_pct']}%.",
    ]
    if "churn_model" in f:
        c = f["churn_model"]
        lines.append(f"- **Churn model:** ROC-AUC {c['roc_auc']}, {c['lift_at_10pct']}× churn in the riskiest 10%.")
    return "\n".join(lines)


def brief(f: dict, llm: LLM | None = None, language: str = "English") -> tuple[str, bool]:
    llm = llm or LLM()
    if not llm.enabled:
        return template_brief(f, language), False
    system = ("You write a weekly brief for the content and growth team of a Bengali streaming service. "
              "Use ONLY the numbers in the JSON facts; do not invent or compute new numbers. "
              f"Write 5-7 short bullet points in {language}, then one line 'Suggested next step:'.")
    try:
        return llm.chat([{"role": "user", "content": json.dumps(f, ensure_ascii=False)}], system=system), True
    except Exception as exc:
        print(f"[brief] LLM not used: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return template_brief(f, language), False
