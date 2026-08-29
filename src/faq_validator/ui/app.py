"""Streamlit Interactive Web Application for FAQ QA Validation and Auditing."""

import json
import os
from pathlib import Path
import sys
import pandas as pd
import streamlit as st

# Ensure 'src' directory is on Python path for Streamlit Cloud
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from faq_validator.core.schemas import QAPair, ValidationStatus
from faq_validator.evaluation.benchmark_runner import BenchmarkRunner
from faq_validator.models.ensemble import EnsembleValidator


@st.cache_resource
def load_ensemble_validator():
    """Loads and caches the EnsembleValidator singleton for Streamlit."""
    return EnsembleValidator()


def main():
    st.set_page_config(
        page_title="FAQ Question-Answer Pair Validator",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🔍 FAQ Question-Answer Pair Validation System")
    st.markdown(
        "Determine whether candidate FAQ answers genuinely address their corresponding questions "
        "using **TF-IDF**, **Bi-Encoder Embeddings**, **Cross-Encoder Rerankers**, and **NLI Entailment**."
    )

    validator = load_ensemble_validator()

    tab1, tab2, tab3 = st.tabs(["🧪 Single Pair Validation", "📁 Batch FAQ Audit", "📊 Model Benchmark & Analytics"])

    # ---------------------------------------------------------
    # TAB 1: Single Pair Validation
    # ---------------------------------------------------------
    with tab1:
        st.subheader("Interactive Pair Tester")
        col1, col2 = st.columns(2)

        with col1:
            sample_questions = [
                "How do I reset my password?",
                "Where can I download my invoice?",
                "How do I update my payment method?",
                "Custom Question..."
            ]
            selected_q = st.selectbox("Select or type a question:", sample_questions)
            if selected_q == "Custom Question...":
                question_input = st.text_input("Enter Question:", "How do I reset my password?")
            else:
                question_input = selected_q

        with col2:
            default_answers = {
                "How do I reset my password?": "Go to account settings and select Reset Password.",
                "Where can I download my invoice?": "Navigate to the Billing tab in your dashboard and click on Download PDF Invoice.",
                "How do I update my payment method?": "Our servers are located in North America and Western Europe.",
            }
            default_a = default_answers.get(question_input, "Go to account settings and select Reset Password.")
            answer_input = st.text_area("Candidate Answer:", default_a, height=100)

        if st.button("🚀 Validate QA Pair", type="primary"):
            if not question_input.strip() or not answer_input.strip():
                st.warning("Please provide both a question and an answer.")
            else:
                with st.spinner("Analyzing semantic relevance across models..."):
                    pair = QAPair(question=question_input, answer=answer_input)
                    result = validator.validate(pair)

                st.divider()

                # Status Banner
                if result.status == ValidationStatus.RELEVANT:
                    st.success(f"✅ **Result: {result.status.value}** (Confidence: {result.confidence_score * 100:.1f}%)")
                elif result.status == ValidationStatus.IRRELEVANT:
                    st.error(f"❌ **Result: {result.status.value}** (Confidence: {result.confidence_score * 100:.1f}%)")
                else:
                    st.warning(f"⚠️ **Result: {result.status.value}** (Confidence: {result.confidence_score * 100:.1f}%)")

                st.info(f"💡 **Reasoning:** {result.reasoning}")

                # Model Score Breakdown
                st.markdown("#### 🔬 Detailed Model Breakdown")
                score_data = []
                for m_name, s_obj in result.model_scores.items():
                    score_data.append({
                        "Model": m_name.replace("_", " ").title(),
                        "Normalized Score": f"{s_obj.normalized_score:.3f}",
                        "Threshold": f"{s_obj.threshold:.2f}",
                        "Decision": "✅ Relevant" if s_obj.is_relevant else "❌ Irrelevant",
                        "Latency (ms)": f"{s_obj.latency_ms:.1f}",
                    })
                st.table(pd.DataFrame(score_data))

    # ---------------------------------------------------------
    # TAB 2: Batch FAQ Audit
    # ---------------------------------------------------------
    with tab2:
        st.subheader("Batch Knowledge Base Quality Audit")
        st.markdown("Upload a CSV or JSON file containing `question` and `answer` columns/keys to audit.")

        uploaded_file = st.file_uploader("Upload FAQ Knowledge Base", type=["json", "csv"])

        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith(".json"):
                    data = json.load(uploaded_file)
                    df = pd.DataFrame(data)
                else:
                    df = pd.read_csv(uploaded_file)

                if "question" not in df.columns or "answer" not in df.columns:
                    st.error("Uploaded file must contain 'question' and 'answer' columns.")
                else:
                    st.write(f"Loaded **{len(df)}** pairs. Ready to audit.")
                    if st.button("⚡ Run Full Knowledge Base Audit", type="primary"):
                        progress_bar = st.progress(0.0)
                        results = []

                        for idx, row in df.iterrows():
                            pair = QAPair(question=str(row["question"]), answer=str(row["answer"]))
                            res = validator.validate(pair)
                            results.append({
                                "Question": row["question"],
                                "Answer": row["answer"],
                                "Status": res.status.value,
                                "Confidence": f"{res.confidence_score:.3f}",
                                "Reasoning": res.reasoning,
                            })
                            progress_bar.progress((idx + 1) / len(df))

                        res_df = pd.DataFrame(results)
                        st.subheader("Audit Results")

                        col_a, col_b, col_c = st.columns(3)
                        rel_n = sum(res_df["Status"] == "Relevant")
                        irrel_n = sum(res_df["Status"] == "Irrelevant")
                        uncert_n = sum(res_df["Status"] == "Uncertain / Review Required")

                        col_a.metric("✅ Relevant Pairs", rel_n)
                        col_b.metric("❌ Irrelevant Pairs", irrel_n)
                        col_c.metric("⚠️ Needs Human Review", uncert_n)

                        st.dataframe(res_df, use_container_width=True)

                        # CSV Export
                        csv = res_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Audit Report (CSV)",
                            data=csv,
                            file_name="faq_audit_results.csv",
                            mime="text/csv",
                        )
            except Exception as e:
                st.error(f"Error processing uploaded file: {e}")

    # ---------------------------------------------------------
    # TAB 3: Model Benchmark & Analytics
    # ---------------------------------------------------------
    with tab3:
        st.subheader("Automated Model Benchmarking & Quality Metrics")
        st.markdown("Execute the standardized validation test suite to compare precision, recall, F1, and latency.")

        if st.button("📊 Run Benchmark Suite"):
            with st.spinner("Running benchmark suite..."):
                runner = BenchmarkRunner()
                summary = runner.run_benchmark(validator)

            st.success("Benchmark completed successfully!")

            st.markdown("### 🏆 Ensemble Performance")
            ens_perf = summary["ensemble_performance"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{ens_perf['accuracy'] * 100:.1f}%")
            c2.metric("Precision", f"{ens_perf['precision'] * 100:.1f}%")
            c3.metric("Recall", f"{ens_perf['recall'] * 100:.1f}%")
            c4.metric("F1 Score", f"{ens_perf['f1_score'] * 100:.1f}%")

            st.markdown("### 🔬 Model-by-Model Comparison")
            comp_rows = []
            for m_name, m_perf in summary["individual_model_performance"].items():
                comp_rows.append({
                    "Model Architecture": m_name.replace("_", " ").title(),
                    "Accuracy": f"{m_perf['accuracy'] * 100:.1f}%",
                    "Precision": f"{m_perf['precision'] * 100:.1f}%",
                    "Recall": f"{m_perf['recall'] * 100:.1f}%",
                    "F1 Score": f"{m_perf['f1_score'] * 100:.1f}%",
                    "Avg Latency (ms)": f"{m_perf['avg_latency_ms']:.1f}",
                })
            st.table(pd.DataFrame(comp_rows))


if __name__ == "__main__":
    main()
