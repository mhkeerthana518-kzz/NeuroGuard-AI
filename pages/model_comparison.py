import streamlit as st
import numpy as np
import pandas as pd
import config

from utils.helpers import load_metrics
from utils.visualization import (
    plot_model_comparison_bar,
    plot_far_comparison_bar,
    plot_confusion_matrix,
    plot_feature_importance
)
from backend.multimodal_model import MultimodalModel
from backend.trainer import train_and_evaluate_models


def render():
    st.title("Model Comparison")
    st.caption("EEG-only baseline vs EEG + ECG multimodal model")

    metrics = st.session_state.get("metrics") or load_metrics()

    if metrics is None:
        st.info("No evaluation results available. Train the models to begin.")

        if st.button("Train and Compare Models", type="primary"):
            with st.spinner("Training models..."):
                st.session_state["metrics"] = train_and_evaluate_models(
                    force_retrain=True
                )
            st.rerun()

        return

    eeg = metrics.get("eeg_only", {})
    multi = metrics.get("multimodal", {})
    comp = metrics.get("comparison", {})

    if metrics.get("is_simulated", False):
        st.warning(
            "These results use synthetic demonstration data. "
            "They are not clinical results."
        )

    # Performance comparison
    st.subheader("Performance Comparison")

    rows = [
        ("Sensitivity", "sensitivity", True),
        ("Specificity", "specificity", True),
        ("Precision", "precision", True),
        ("F1-score", "f1_score", True),
        ("False alarms per hour", "far_per_hour", False),
        ("ROC-AUC", "roc_auc", True),
    ]

    table = []

    for label, key, percentage in rows:
        a = eeg.get(key)
        b = multi.get(key)

        if a is None or b is None:
            old, new, difference = "N/A", "N/A", "N/A"

        elif percentage:
            old = f"{a * 100:.2f}%"
            new = f"{b * 100:.2f}%"
            difference = f"{(b - a) * 100:+.2f}%"

        else:
            old = f"{a:.2f} / hr"
            new = f"{b:.2f} / hr"
            difference = f"{b - a:+.2f} / hr"

        table.append({
            "Metric": label,
            "EEG Only": old,
            "EEG + ECG": new,
            "Difference": difference
        })

    st.dataframe(
        pd.DataFrame(table),
        use_container_width=True,
        hide_index=True
    )

    # Comparison charts
    st.subheader("Comparison Charts")

    col1, col2 = st.columns(2)

    with col1:
        st.pyplot(plot_model_comparison_bar(eeg, multi))

    with col2:
        st.pyplot(
            plot_far_comparison_bar(
                eeg.get("far_per_hour", 0),
                multi.get("far_per_hour", 0)
            )
        )

    # Confusion matrices
    st.subheader("Confusion Matrices")

    col1, col2 = st.columns(2)

    with col1:
        st.caption("EEG-only model")

        cm_eeg = np.array(
            eeg.get("confusion_matrix", [[0, 0], [0, 0]])
        )

        st.pyplot(
            plot_confusion_matrix(
                cm_eeg,
                title="EEG-only Confusion Matrix"
            )
        )

    with col2:
        st.caption("EEG + ECG model")

        cm_multi = np.array(
            multi.get("confusion_matrix", [[0, 0], [0, 0]])
        )

        st.pyplot(
            plot_confusion_matrix(
                cm_multi,
                title="EEG + ECG Confusion Matrix"
            )
        )

    # Feature importance
    st.subheader("Feature Importance")

    try:
        if config.MULTIMODAL_MODEL_PATH.exists():
            model = MultimodalModel.load()
            importance = model.get_feature_importances()

            if importance is not None:
                fig = plot_feature_importance(
                    model.feature_names,
                    importance,
                    top_n=12,
                    title="Most Important Model Features"
                )
                st.pyplot(fig)
            else:
                st.info("Feature importance is not available.")

        else:
            st.info(
                "Train the multimodal model to view feature importance."
            )

    except Exception as error:
        st.warning(f"Could not load feature importance: {error}")

    # Summary
    if comp.get("conclusion"):
        with st.expander("Comparison Summary"):
            st.write(comp["conclusion"])

    st.caption(
        "This is an academic prototype. Model scores do not establish "
        "clinical accuracy or prove that the multimodal model is better."
    )

    st.divider()

    # Retraining
    if st.button("Retrain and Recalculate"):
        with st.spinner("Retraining both models..."):
            st.session_state["metrics"] = train_and_evaluate_models(
                force_retrain=True
            )

        st.rerun()


if __name__ == "__main__":
    render()