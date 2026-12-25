"""Dashboard: streamlit run app/dashboard.py"""
import pandas as pd
import streamlit as st

from pm.features import RAW_FEATURES, ROOT
from pm.predict import predict

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️")
st.title("⚙️ Machine Failure Predictor")
single, batch, report = st.tabs(["Single machine", "Batch CSV", "Model report"])

with single:
    reading = {
        "type": st.selectbox("Product quality", ["L", "M", "H"]),
        "air_temp_k": st.slider("Air temperature (K)", 295.0, 305.0, 300.0, 0.1),
        "process_temp_k": st.slider("Process temperature (K)", 305.0, 314.0, 310.0, 0.1),
        "speed_rpm": st.slider("Rotational speed (rpm)", 1150, 2900, 1500),
        "torque_nm": st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.1),
        "tool_wear_min": st.slider("Tool wear (min)", 0, 255, 100),
    }
    result = predict(pd.DataFrame([reading])).iloc[0]
    st.metric("Failure risk score", f"{result.failure_probability:.1%}")
    if result.alert:
        st.error("Maintenance recommended")
    else:
        st.success("Operating normally")

with batch:
    st.caption("Required columns: " + ", ".join(RAW_FEATURES))
    file = st.file_uploader("Upload readings", type="csv")
    if file:
        try:
            data = pd.read_csv(file)
            out = data.join(predict(data)).sort_values("failure_probability", ascending=False)
            st.dataframe(out)
            st.download_button("Download results", out.to_csv(index=False), "predictions.csv")
        except ValueError as err:
            st.error(str(err))

with report:
    for name in ["confusion_matrix", "precision_recall", "feature_importance"]:
        st.image(str(ROOT / "reports" / f"{name}.png"))
