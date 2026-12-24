import streamlit as st
import config
from utils.theme import inject_custom_theme


def render():
    inject_custom_theme()

    st.title("About NeuroGuard AI")
    st.subheader("Early Prediction of Epileptic Seizures Using EEG and ECG")

    st.caption(
        f"Academic Mini-Project Prototype | Version {config.VERSION}"
    )

    st.warning(
        f"Academic Disclaimer: {config.ACADEMIC_DISCLAIMER}"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Problem",
        "Objectives",
        "Methodology",
        "Technology",
        "Limitations"
    ])

    # 1. Problem Statement
    with tab1:
        st.subheader("The Problem")

        st.markdown("""
        Epileptic seizures can occur unexpectedly, making it difficult
        for individuals and caregivers to prepare in advance.

        **Limitations of EEG-only approaches**
        - Some systems focus on detecting seizures after they begin.
        - EEG recordings can contain noise and muscle-related artifacts.
        - False alarms can reduce confidence in alert systems.

        **Why combine EEG and ECG?**

        - EEG records the electrical activity of the brain.
        - ECG records the electrical activity of the heart.
        - Changes in cardiac activity may provide additional information
          alongside brain signals.

        NeuroGuard AI investigates whether combining both signals can
        improve seizure prediction compared with using EEG alone.
        """)

    # 2. Objectives
    with tab2:
        st.subheader("Project Objectives")

        objectives = [
            "Develop an EEG-only machine learning baseline model.",
            "Develop a multimodal model using EEG and ECG features.",
            "Preprocess and analyse the recorded signals.",
            "Compare both models using evaluation metrics.",
            "Study whether combining signals can help reduce false alarms."
        ]

        for i, objective in enumerate(objectives, 1):
            st.markdown(f"**{i}.** {objective}")

        st.info(
            "The project compares model performance; it does not assume "
            "that the multimodal model will always perform better."
        )

    # 3. Methodology
    with tab3:
        st.subheader("System Methodology")

        steps = [
            ("1. Data Collection", "Load EEG and ECG recordings from supported files."),
            ("2. Preprocessing", "Filter signals and prepare them for analysis."),
            ("3. Synchronization", "Align EEG and ECG signals for combined analysis."),
            ("4. Segmentation", "Divide recordings into smaller time windows."),
            ("5. Feature Extraction", "Extract statistical, frequency and cardiac features."),
            ("6. Model Training", "Train EEG-only and EEG + ECG classifiers."),
            ("7. Evaluation", "Compare sensitivity, specificity, F1-score and false alarms.")
        ]

        for heading, description in steps:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(description)

    # 4. Technology Stack
    with tab4:
        st.subheader("Technologies Used")

        technologies = [
            ("Python", "Main programming language."),
            ("Streamlit", "Web dashboard and user interface."),
            ("NumPy", "Numerical operations and array processing."),
            ("Pandas", "Data handling and analysis."),
            ("SciPy", "Digital signal processing and filtering."),
            ("MNE-Python", "EEG and EDF signal handling."),
            ("Scikit-learn", "Machine learning models and evaluation."),
            ("Matplotlib", "Signal plots and comparison charts."),
            ("Plotly", "Interactive visualizations."),
            ("Joblib", "Saving and loading trained models."),
            ("VS Code", "Development environment.")
        ]

        for name, description in technologies:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(description)

    # 5. Limitations and Future Work
    with tab5:
        st.subheader("Current Limitations")

        limitations = [
            "The prototype requires reliable EEG and ECG recordings.",
            "Signal quality and noise can affect model performance.",
            "Differences between individuals can affect prediction results.",
            "Synthetic demonstration data cannot establish real-world accuracy.",
            "The system has not been clinically validated."
        ]

        for item in limitations:
            st.markdown(f"- {item}")

        st.divider()
        st.subheader("Future Enhancements")

        future_work = [
            "Explore deep learning models such as CNN-LSTM.",
            "Improve patient-specific model performance.",
            "Evaluate using larger real-world datasets.",
            "Explore wearable devices for continuous monitoring.",
            "Improve prediction reliability and reduce false alarms."
        ]

        for item in future_work:
            st.markdown(f"- {item}")

        st.info(
            "NeuroGuard AI is an academic research prototype, "
            "not a medical diagnosis or treatment system."
        )


if __name__ == "__main__":
    render()