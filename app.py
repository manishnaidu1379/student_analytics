"""PS2: AI-Powered Student Performance Analytics — Interactive Python Web App."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ai_summary import generate_cohort_ai_summary, generate_student_narrative
from src.analytics import (
    compute_assessment_trend_table,
    compute_cohort_kpis,
    compute_student_risk_table,
    compute_subject_correlation_matrix,
    compute_subject_stats,
    extract_remark_keywords,
    interpret_correlation,
)
from src.charts import (
    plot_attendance_vs_marks,
    plot_cohort_linear_trend,
    plot_risk_distribution,
    plot_risk_quadrant,
    plot_student_trajectory,
    plot_subject_correlation_heatmap,
    plot_subject_distributions,
    plot_subject_mean_variance,
    plot_subject_trends,
)
from src.data_generator import generate_synthetic_dataset, validate_uploaded_dataframe

st.set_page_config(
    page_title="AI-Powered Student Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .banner-box {
        background-color: rgba(37, 99, 235, 0.12);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-left: 5px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
        color: inherit;
    }
    .summary-card {
        background-color: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        color: inherit;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_risk_level(val: str) -> str:
    if val == "High Risk":
        return "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
    if val == "Moderate Risk":
        return "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
    return "background-color: #D1FAE5; color: #065F46; font-weight: 600;"


def main() -> None:
    st.title("📊 AI-Powered Student Performance Analytics (PS2)")
    st.markdown(
        """
        <div class="banner-box">
            <strong>Workshop Pipeline:</strong> Synthetic Marks & Attendance DataFrame (<code>pandas</code>)
            &rarr; Statistical Analysis (<b>Mean, Variance, Correlation, Simple Linear Trend</b>)
            &rarr; Interactive Visualizations (<code>Plotly</code>)
            &rarr; At-Risk Indicators &amp; Structured AI Performance Summaries.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Dataset & Controls")

        data_source = st.radio(
            "Dataset Source",
            ["Synthetic Dataset", "Upload Custom CSV"],
            help="Use the built-in synthetic generator or upload your own CSV matching the schema.",
        )

        uploaded_df: pd.DataFrame | None = None
        if data_source == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
            if uploaded_file is not None:
                raw_csv = pd.read_csv(uploaded_file)
                ok, msg, parsed_df = validate_uploaded_dataframe(raw_csv)
                if ok:
                    st.success(msg)
                    uploaded_df = parsed_df
                else:
                    st.error(msg)

        num_students = st.slider("Synthetic Cohort Size (Students)", 15, 60, 30, step=5)
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

        base_df = (
            uploaded_df
            if uploaded_df is not None
            else generate_synthetic_dataset(num_students=int(num_students), seed=int(seed))
        )

        st.download_button(
            label="⬇️ Download Dataset CSV",
            data=base_df.to_csv(index=False).encode("utf-8"),
            file_name="student_performance_synthetic.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()
        st.subheader("🚨 At-Risk Thresholds")
        marks_cutoff = st.slider("Min Mean Marks Cutoff", 35, 75, 55)
        att_cutoff = st.slider("Min Attendance (%) Cutoff", 50, 90, 75)
        slope_cutoff = st.slider("Declining Trend Cutoff (pts/exam)", -6.0, 0.0, -2.0, step=0.5)

        st.divider()
        st.subheader("🤖 AI Summary Engine")
        ai_provider = st.selectbox(
            "Summary Provider",
            ["Built-in Structured Engine", "Gemini API", "OpenAI API"],
        )
        api_key = ""
        if ai_provider != "Built-in Structured Engine":
            api_key = st.text_input(
                f"{ai_provider} Key",
                type="password",
                placeholder="Paste API key (optional — falls back cleanly)",
            )

        st.divider()
        st.subheader("🔍 Filter Subjects")
        all_subjects = sorted(base_df["subject"].unique().tolist())
        selected_subjects = st.multiselect("Subjects Included", all_subjects, default=all_subjects)

    if not selected_subjects:
        st.warning("Select at least one subject from the sidebar to display analytics.")
        return

    df = base_df[base_df["subject"].isin(selected_subjects)].copy()

    # ── Core Mathematical Computations ────────────────────────────────────────
    kpis = compute_cohort_kpis(df)
    subject_stats = compute_subject_stats(df)
    trend_table = compute_assessment_trend_table(df)
    corr_matrix = compute_subject_correlation_matrix(df)
    risk_df = compute_student_risk_table(
        df,
        marks_threshold=float(marks_cutoff),
        attendance_threshold=float(att_cutoff),
        slope_threshold=float(slope_cutoff),
    )

    high_risk_count = int((risk_df["risk_level"] == "High Risk").sum())
    mod_risk_count = int((risk_df["risk_level"] == "Moderate Risk").sum())

    # ── KPI Row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Students", f"{kpis['total_students']}")
    c2.metric("Mean (μ)", f"{kpis['mean_marks']:.1f}", f"Pass {kpis['pass_rate_pct']:.1f}%")
    c3.metric("Variance (s²)", f"{kpis['var_marks_sample']:.1f}", f"σ = {kpis['std_marks']:.1f}")
    c4.metric("Attendance", f"{kpis['mean_attendance']:.1f}%")
    c5.metric(
        "Corr (r)",
        f"{kpis['attendance_marks_corr']:.3f}",
        interpret_correlation(float(kpis["attendance_marks_corr"])),
    )
    c6.metric(
        "High-Risk",
        f"{high_risk_count}",
        f"+{mod_risk_count} moderate",
        delta_color="inverse",
    )

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📚 Subject-Wise & Correlation",
            "📈 Linear Trend Analysis",
            "🚨 At-Risk Indicators",
            "🤖 AI-Generated Summaries",
            "🧮 DataFrame & Day 3 Math",
        ]
    )

    # Tab 1: Subject-Wise & Correlation
    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_subject_mean_variance(subject_stats), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_subject_distributions(df), use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(plot_attendance_vs_marks(df), use_container_width=True)
        with col_d:
            if len(selected_subjects) >= 2:
                st.plotly_chart(plot_subject_correlation_heatmap(corr_matrix), use_container_width=True)
            else:
                st.info("Select at least 2 subjects to compute a subject-to-subject correlation matrix.")

        st.subheader("Subject-Wise Mathematical Summary")
        st.dataframe(subject_stats, use_container_width=True, hide_index=True)

    # Tab 2: Linear Trend Analysis
    with tab2:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.plotly_chart(plot_cohort_linear_trend(trend_table), use_container_width=True)
        with col_t2:
            st.plotly_chart(plot_subject_trends(df), use_container_width=True)

        st.subheader("Cohort Assessment Breakdown & Linear Trend Values")
        st.dataframe(trend_table, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("🔎 Individual Student Linear Trend Inspector")
        student_names = sorted(df["student_name"].unique().tolist())
        chosen_student = st.selectbox("Choose a Student", student_names)
        stu_row = risk_df[risk_df["student_name"] == chosen_student].iloc[0]

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Student Mean", f"{stu_row['mean_marks']:.1f}")
        sc2.metric("Score Variance (s²)", f"{stu_row['variance_marks']:.1f}")
        sc3.metric("Slope (pts/exam)", f"{stu_row['trend_slope']:+.2f}")
        sc4.metric("Risk Status", stu_row["risk_level"])

        st.plotly_chart(plot_student_trajectory(df, chosen_student), use_container_width=True)

    # Tab 3: At-Risk Indicators
    with tab3:
        col_r1, col_r2 = st.columns([1.4, 1])
        with col_r1:
            st.plotly_chart(
                plot_risk_quadrant(risk_df, float(marks_cutoff), float(att_cutoff)),
                use_container_width=True,
            )
        with col_r2:
            st.plotly_chart(plot_risk_distribution(risk_df), use_container_width=True)

        st.subheader("Student At-Risk Indicator Register")
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ["High Risk", "Moderate Risk", "On Track"],
            default=["High Risk", "Moderate Risk", "On Track"],
        )
        filtered_risk = risk_df[risk_df["risk_level"].isin(tier_filter)]

        styled_risk = filtered_risk.style.map(_style_risk_level, subset=["risk_level"])
        st.dataframe(styled_risk, use_container_width=True, hide_index=True)

        st.download_button(
            label="⬇️ Download At-Risk Report CSV",
            data=filtered_risk.to_csv(index=False).encode("utf-8"),
            file_name="at_risk_students_report.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("📝 Optional Text Processing: Instructor Remark Theme Frequency")
        themes_df = extract_remark_keywords(df)
        st.dataframe(themes_df, use_container_width=True, hide_index=True)

    # Tab 4: AI-Generated Summaries
    with tab4:
        st.subheader("Cohort AI Performance Summary & Structured Insights")
        ai_result, warn_msg = generate_cohort_ai_summary(
            kpis=kpis,
            subject_stats=subject_stats,
            risk_df=risk_df,
            provider=ai_provider,
            api_key=api_key,
        )
        if warn_msg:
            st.info(warn_msg)

        st.caption(f"Generated via: **{ai_result.get('mode', ai_provider)}**")

        st.markdown(
            f"""
            <div class="summary-card">
                <h4>📌 Executive Summary</h4>
                <p>{ai_result.get("executive_summary", "")}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_col, s_col = st.columns(2)
        with m_col:
            math_interp = ai_result.get("mathematical_interpretation", {})
            st.markdown("#### 📐 Mathematical Insights")
            st.write(f"**Mean & Variance:** {math_interp.get('mean_and_variance', '')}")
            st.write(f"**Attendance Correlation:** {math_interp.get('attendance_correlation', '')}")
            st.write(f"**Simple Linear Trend:** {math_interp.get('linear_trend', '')}")

        with s_col:
            subj_ins = ai_result.get("subject_insights", {})
            st.markdown("#### 📚 Subject Insights")
            st.write(f"**Top Performing:** {subj_ins.get('top_performing_subject', '')}")
            st.write(f"**Bottleneck Subject:** {subj_ins.get('bottleneck_subject', '')}")
            st.write(f"**Highest Variance:** {subj_ins.get('highest_variance_subject', '')}")

        traj = ai_result.get("notable_student_trajectories", {})
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("#### 🚀 Fastest Improving Students")
            for item in traj.get("fastest_improving", []):
                st.write(f"- {item}")
        with t_col2:
            st.markdown("#### 📉 Steepest Declining Students")
            for item in traj.get("steepest_decline", []):
                st.write(f"- {item}")

        st.markdown("#### ✅ Recommended Academic Interventions")
        for idx, rec in enumerate(ai_result.get("recommended_interventions", []), start=1):
            st.write(f"{idx}. {rec}")

        with st.expander("View Raw Structured JSON Output (LLM Pipeline Format)"):
            st.json(ai_result)

        st.divider()
        st.subheader("🎓 Per-Student AI Advisor Summary")
        target_student = st.selectbox(
            "Select Student for Individual AI Summary",
            risk_df["student_name"].tolist(),
            key="ai_student_select",
        )
        stu_summary_row = risk_df[risk_df["student_name"] == target_student].iloc[0]
        stu_records = df[df["student_name"] == target_student]
        narrative = generate_student_narrative(
            stu_summary_row, stu_records, provider=ai_provider, api_key=api_key
        )
        st.caption(f"Source: {narrative.get('source', '')}")
        st.info(narrative.get("summary", ""))
        st.write(f"**Strength:** {narrative.get('strengths', '')}")
        st.write(f"**Focus Area:** {narrative.get('focus_area', '')}")
        st.write("**Next Steps:**")
        for step in narrative.get("next_steps", []):
            st.write(f"- {step}")

    # Tab 5: DataFrame & Day 3 Math Guide
    with tab5:
        st.subheader("🧮 Day 3 Mathematical Formulation (Live Values)")
        st.markdown("These four statistical models power every chart and indicator in this app:")

        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**1. Arithmetic Mean ($\\mu$)**")
            st.latex(r"\mu = \frac{1}{n} \sum_{i=1}^{n} x_i")
            st.write(f"Live Cohort Mean Marks: **{kpis['mean_marks']}** | Mean Attendance: **{kpis['mean_attendance']}%**")

            st.markdown("**2. Sample Variance ($s^2$) & Standard Deviation ($s$)**")
            st.latex(r"s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \quad s = \sqrt{s^2}")
            st.write(f"Live Sample Variance: **{kpis['var_marks_sample']}** | Std Dev: **{kpis['std_marks']}**")

        with f2:
            st.markdown("**3. Pearson Correlation Coefficient ($r$)**")
            st.latex(
                r"r = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2 \sum_{i=1}^{n} (y_i - \bar{y})^2}}"
            )
            st.write(
                f"Live Attendance vs Marks Correlation: **$r = {kpis['attendance_marks_corr']}$** "
                f"({interpret_correlation(float(kpis['attendance_marks_corr']))})"
            )

            st.markdown("**4. Simple Linear Trend (Ordinary Least Squares)**")
            st.latex(
                r"\hat{y} = m t + b, \quad m = \frac{\sum (t_i - \bar{t})(y_i - \bar{y})}{\sum (t_i - \bar{t})^2}, \quad b = \bar{y} - m\bar{t}"
            )
            st.write(
                f"Live Cohort Trend Equation: **$\\hat{{y}} = {kpis['cohort_trend_slope']:+.3f}t + {kpis['cohort_trend_intercept']:.2f}$** "
                f"($R^2 = {kpis['cohort_trend_r2']:.3f}$)"
            )

        st.divider()
        st.subheader("📋 Active Synthetic Marks & Attendance DataFrame (`pandas`)")
        st.write(f"Shape: `{df.shape[0]} rows × {df.shape[1]} columns`")
        st.dataframe(df, use_container_width=True, height=380)


if __name__ == "__main__":
    main()
