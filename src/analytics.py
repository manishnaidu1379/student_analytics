"""Mathematical and statistical analytics engine for Student Performance Analytics.

Implements the Day 3 mathematical focus:
- Mean (cohort, subject-wise, student-wise, assessment-wise)
- Variance & Standard Deviation (population and sample)
- Pearson Correlation (Attendance vs Marks, and Subject-to-Subject matrix)
- Simple Linear Trend via Ordinary Least Squares (y = m*x + b, R^2)
- At-Risk Indicator scoring & classification
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LinearTrendResult:
    """Parameters of a simple linear trend y = slope * x + intercept."""

    slope: float
    intercept: float
    r_squared: float
    n_points: int

    def predict(self, x: np.ndarray | float) -> np.ndarray | float:
        return self.slope * x + self.intercept


def compute_linear_trend(x_values: np.ndarray | pd.Series, y_values: np.ndarray | pd.Series) -> LinearTrendResult:
    """Fit a simple linear regression y = m*x + b using closed-form OLS.

    Formulas:
        m = sum((x_i - x_bar) * (y_i - y_bar)) / sum((x_i - x_bar)^2)
        b = y_bar - m * x_bar
        R^2 = 1 - SS_res / SS_tot
    """
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]

    n = len(x)
    if n < 2 or np.allclose(x, x[0]):
        mean_y = float(np.mean(y)) if n > 0 else 0.0
        return LinearTrendResult(slope=0.0, intercept=mean_y, r_squared=0.0, n_points=n)

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean

    ss_xx = float(np.sum(dx * dx))
    if ss_xx == 0.0:
        return LinearTrendResult(slope=0.0, intercept=y_mean, r_squared=0.0, n_points=n)

    slope = float(np.sum(dx * dy) / ss_xx)
    intercept = float(y_mean - slope * x_mean)

    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return LinearTrendResult(
        slope=round(slope, 4),
        intercept=round(intercept, 4),
        r_squared=round(max(0.0, min(1.0, r_squared)), 4),
        n_points=n,
    )


def compute_pearson_correlation(x_values: np.ndarray | pd.Series, y_values: np.ndarray | pd.Series) -> float:
    """Compute Pearson correlation coefficient r in [-1, 1]."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return 0.0

    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom == 0.0:
        return 0.0
    return round(float(np.sum(dx * dy) / denom), 4)


def interpret_correlation(r: float) -> str:
    """Human-readable label for Pearson correlation strength."""
    abs_r = abs(r)
    direction = "positive" if r >= 0 else "negative"
    if abs_r >= 0.7:
        return f"Strong {direction}"
    if abs_r >= 0.4:
        return f"Moderate {direction}"
    if abs_r >= 0.2:
        return f"Weak {direction}"
    return "Negligible"


def compute_cohort_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute overall cohort statistics across the active DataFrame."""
    marks = df["marks"].to_numpy(dtype=float)
    att = df["attendance_pct"].to_numpy(dtype=float)

    by_order = df.groupby("assessment_order", as_index=False)["marks"].mean()
    cohort_trend = compute_linear_trend(by_order["assessment_order"], by_order["marks"])
    att_mark_corr = compute_pearson_correlation(att, marks)

    return {
        "total_students": int(df["student_id"].nunique()),
        "total_records": int(len(df)),
        "mean_marks": round(float(np.mean(marks)), 2),
        "var_marks_sample": round(float(np.var(marks, ddof=1)) if len(marks) > 1 else 0.0, 2),
        "var_marks_pop": round(float(np.var(marks, ddof=0)), 2),
        "std_marks": round(float(np.std(marks, ddof=1)) if len(marks) > 1 else 0.0, 2),
        "mean_attendance": round(float(np.mean(att)), 2),
        "var_attendance": round(float(np.var(att, ddof=1)) if len(att) > 1 else 0.0, 2),
        "attendance_marks_corr": att_mark_corr,
        "cohort_trend_slope": cohort_trend.slope,
        "cohort_trend_intercept": cohort_trend.intercept,
        "cohort_trend_r2": cohort_trend.r_squared,
        "pass_rate_pct": round(float(np.mean(marks >= 50.0) * 100.0), 1),
    }


def compute_subject_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute subject-wise mean, variance, std dev, attendance correlation, and linear trend."""
    records: list[dict[str, object]] = []
    for subject, grp in df.groupby("subject", sort=False):
        trend = compute_linear_trend(grp["assessment_order"], grp["marks"])
        corr = compute_pearson_correlation(grp["attendance_pct"], grp["marks"])
        marks = grp["marks"]
        att = grp["attendance_pct"]

        records.append(
            {
                "subject": subject,
                "mean_marks": round(float(marks.mean()), 2),
                "variance_marks": round(float(marks.var(ddof=1)) if len(marks) > 1 else 0.0, 2),
                "std_marks": round(float(marks.std(ddof=1)) if len(marks) > 1 else 0.0, 2),
                "min_marks": round(float(marks.min()), 1),
                "max_marks": round(float(marks.max()), 1),
                "mean_attendance": round(float(att.mean()), 2),
                "att_marks_corr": corr,
                "trend_slope": trend.slope,
                "trend_r2": trend.r_squared,
                "pass_rate_pct": round(float((marks >= 50.0).mean() * 100.0), 1),
            }
        )

    return pd.DataFrame(records).sort_values("mean_marks", ascending=False).reset_index(drop=True)


def compute_assessment_trend_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and variance per assessment order for trend visualization."""
    grouped = (
        df.groupby(["assessment_order", "assessment"], as_index=False)
        .agg(
            mean_marks=("marks", "mean"),
            variance_marks=("marks", "var"),
            std_marks=("marks", "std"),
            mean_attendance=("attendance_pct", "mean"),
        )
        .sort_values("assessment_order")
    )
    trend = compute_linear_trend(grouped["assessment_order"], grouped["mean_marks"])
    grouped["linear_trend_marks"] = grouped["assessment_order"].apply(
        lambda x: round(float(trend.predict(x)), 2)
    )
    for col in ("mean_marks", "variance_marks", "std_marks", "mean_attendance"):
        grouped[col] = grouped[col].round(2)
    return grouped


def compute_subject_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute student-level subject-to-subject Pearson correlation matrix."""
    pivot = df.pivot_table(
        index="student_id",
        columns="subject",
        values="marks",
        aggfunc="mean",
    )
    return pivot.corr(method="pearson").round(3)


def compute_student_risk_table(
    df: pd.DataFrame,
    marks_threshold: float = 55.0,
    attendance_threshold: float = 75.0,
    slope_threshold: float = -2.0,
    std_threshold: float = 14.0,
) -> pd.DataFrame:
    """Compute per-student mean, variance, linear trend, and At-Risk Indicators."""
    rows: list[dict[str, object]] = []

    for (student_id, student_name), grp in df.groupby(["student_id", "student_name"]):
        mean_marks = float(grp["marks"].mean())
        var_marks = float(grp["marks"].var(ddof=1)) if len(grp) > 1 else 0.0
        std_marks = float(grp["marks"].std(ddof=1)) if len(grp) > 1 else 0.0
        mean_att = float(grp["attendance_pct"].mean())

        # Average marks at each assessment order for a clean student trend
        by_order = grp.groupby("assessment_order", as_index=False)["marks"].mean()
        trend = compute_linear_trend(by_order["assessment_order"], by_order["marks"])

        flags: list[str] = []
        risk_points = 0

        if mean_marks < marks_threshold:
            flags.append(f"Low Mean Marks (<{marks_threshold:.0f})")
            risk_points += 2 if mean_marks < (marks_threshold - 8) else 1
        if mean_att < attendance_threshold:
            flags.append(f"Low Attendance (<{attendance_threshold:.0f}%)")
            risk_points += 2 if mean_att < (attendance_threshold - 10) else 1
        if trend.slope <= slope_threshold:
            flags.append(f"Declining Trend ({trend.slope:+.2f}/exam)")
            risk_points += 1
        if std_marks >= std_threshold:
            flags.append(f"High Volatility (std {std_marks:.1f})")
            risk_points += 1

        if risk_points >= 3 or (mean_marks < marks_threshold and mean_att < attendance_threshold):
            risk_level = "High Risk"
        elif risk_points >= 1:
            risk_level = "Moderate Risk"
        else:
            risk_level = "On Track"

        weakest_subj = grp.groupby("subject")["marks"].mean().idxmin()
        strongest_subj = grp.groupby("subject")["marks"].mean().idxmax()

        rows.append(
            {
                "student_id": student_id,
                "student_name": student_name,
                "mean_marks": round(mean_marks, 2),
                "variance_marks": round(var_marks, 2),
                "std_marks": round(std_marks, 2),
                "mean_attendance": round(mean_att, 2),
                "trend_slope": trend.slope,
                "trend_r2": trend.r_squared,
                "risk_level": risk_level,
                "risk_score": risk_points,
                "risk_flags": "; ".join(flags) if flags else "None",
                "weakest_subject": weakest_subj,
                "strongest_subject": strongest_subj,
            }
        )

    risk_df = pd.DataFrame(rows)
    order_map = {"High Risk": 0, "Moderate Risk": 1, "On Track": 2}
    risk_df["_sort"] = risk_df["risk_level"].map(order_map)
    risk_df = (
        risk_df.sort_values(["_sort", "mean_marks", "mean_attendance"], ascending=[True, True, True])
        .drop(columns=["_sort"])
        .reset_index(drop=True)
    )
    return risk_df


def extract_remark_keywords(df: pd.DataFrame) -> pd.DataFrame:
    """Optional text processing: keyword frequency across faculty remarks."""
    keywords = {
        "attendance": ["attendance", "missed"],
        "improvement": ["improvement", "improving", "steady"],
        "conceptual / practice": ["conceptual", "problem-solving", "practice", "revision"],
        "workload / check-in": ["dropped", "workload", "check-in"],
        "remedial / mentoring": ["remedial", "mentoring", "doubt-clearing"],
        "consistent / strong": ["consistent", "strong", "timely"],
    }
    text_series = df["remarks"].fillna("").astype(str).str.lower()
    rows = []
    for theme, terms in keywords.items():
        count = int(text_series.apply(lambda txt: any(term in txt for term in terms)).sum())
        rows.append({"theme": theme.title(), "mention_count": count})
    return pd.DataFrame(rows).sort_values("mention_count", ascending=False).reset_index(drop=True)
