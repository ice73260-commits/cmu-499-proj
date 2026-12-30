import datetime
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.optimize import minimize
import streamlit as st

st.set_page_config(page_title="CMU PVD Plan 12 Optimizer", layout="wide")
st.title("ระบบจัดพอร์ตกองทุนสำรองเลี้ยงชีพ (แผน 12 DIY)")

# --- 1. ดึงข้อมูลจาก Google Sheets หลังบ้าน ---
SHEET_ID = "1qXgzMrWIuRxqF9PUmUvKfs3nwjv4dNWdp_KeyIcEh9U"
SHEET_NAME = "Returns"
CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet={SHEET_NAME}"

@st.cache_data(ttl=60)
def load_data():
    df = pd.read_csv(CSV_URL)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")

try:
    df = load_data()
except Exception:
    st.error("ไม่สามารถดึงข้อมูลจาก Google Sheets ได้ กรุณาตรวจสอบ SHEET_ID และสิทธิ์การแชร์")
    st.stop()

fund_cols = [
    "PVDKTSS",
    "PVDKTFIX_1Y3Y",
    "KT_BOND",
    "KT_GEQ_A",
    "KT_GOLD",
    "KT_PIF_A",
    "R_FOF",
]

# --- 2. รับข้อมูลจากผู้ใช้ (หน้าบ้าน) ---
st.sidebar.header("กรอกข้อมูลเพื่อคำนวณพอร์ต")
selected_date = st.sidebar.date_input("วันที่ / ไตรมาสปัจจุบัน", datetime.date.today())
target_sd_pct = st.sidebar.slider(
    "ความเสี่ยงที่รับได้ (% SD ต่อไตรมาส)",
    min_value=0.1,
    max_value=6.0,
    value=1.5,
    step=0.1,
)
target_sd = target_sd_pct / 100.0

if st.sidebar.button("อัปเดตข้อมูลล่าสุดจากชีต"):
    st.cache_data.clear()
    st.rerun()

df_filtered = df[df["Date"].dt.date <= selected_date]
if len(df_filtered) < 4:
    st.warning("ข้อมูลย้อนหลังก่อนวันที่เลือกมีน้อยเกินไป (ควรมีอย่างน้อย 4 ไตรมาส)")
    st.stop()

mu = df_filtered[fund_cols].mean().values
Sigma = df_filtered[fund_cols].cov().values
Sigma = (Sigma + Sigma.T) / 2
n = len(fund_cols)

# --- 3. แก้สมการ Optimization (เงื่อนไขแผน 12 DIY) ---
constraints = [
    {"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
    {"type": "ineq", "fun": lambda x: 0.2 - (x[4] + x[5])},
    {"type": "ineq", "fun": lambda x: target_sd - np.sqrt(max(x @ Sigma @ x, 0.0))},
]
bounds = [(0, 1), (0, 1), (0, 1), (0, 1), (0, 0.1), (0, 0.2), (0, 1)]
x0 = np.array([1 / n] * n)

res = minimize(
    lambda x: -(mu @ x),
    x0,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
)

# --- 4. แสดงผลลัพธ์ ---
st.subheader(
    f"ผลลัพธ์พอร์ตการลงทุน (ข้อมูลอัปเดตถึง: {df_filtered['Date'].max().strftime('%d/%m/%Y')})"
)

if res.success:
    w_opt = res.x
    exp_ret = (mu @ w_opt) * 100
    port_sd = np.sqrt(max(w_opt @ Sigma @ w_opt, 0.0)) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("ผลตอบแทนคาดหวัง (% ต่อไตรมาส)", f"{exp_ret:.4f}%")
    col2.metric("ความเสี่ยงพอร์ต (% SD ต่อไตรมาส)", f"{port_sd:.4f}%")
    col3.metric("จำนวนไตรมาสที่ใช้คำนวณ", f"{len(df_filtered)} ไตรมาส")

    res_df = pd.DataFrame({"กองทุน": fund_cols, "สัดส่วน (%)": w_opt * 100})
    res_df = res_df[res_df["สัดส่วน (%)"] > 0.01].sort_values("สัดส่วน (%)", ascending=False)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(res_df.style.format({"สัดส่วน (%)": "{:.2f}%"}), use_container_width=True)
    with c2:
        fig = px.pie(
            res_df,
            values="สัดส่วน (%)",
            names="กองทุน",
            title="สัดส่วนการจัดพอร์ตที่แนะนำ",
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.warning(
        "ความเสี่ยงที่กรอกต่ำกว่าความเสี่ยงต่ำสุด (MVP) ของข้อมูลช่วงนี้ กรุณาเพิ่มค่าความเสี่ยงที่รับได้"
    )
