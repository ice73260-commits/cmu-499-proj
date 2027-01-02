import datetime
import urllib.parse
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.optimize import minimize
import streamlit as st

st.set_page_config(page_title="CMU PVD Plan 12 Optimizer", layout="wide")
st.title("ระบบจัดพอร์ตกองทุนสำรองเลี้ยงชีพ (แผน 12 DIY)")

# --- 1. ดึงข้อมูลจาก Google Sheets หลังบ้าน (อ่านจากแท็บ 'ชีต1' โดยตรง) ---
SHEET_ID = "1qXgzMrWIuRxqF9PUmUvKfs3nwjv4dNWdp_KeyIcEh9U"
SHEET_NAME = "ชีต1"
ENCODED_SHEET = urllib.parse.quote(SHEET_NAME)
CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet={ENCODED_SHEET}"

fund_cols = [
    "R_PVDKTSS",
    "R_PVDKTFIX-1Y3Y",
    "R_KT-BOND",
    "R_KT-GEQ-A",
    "R_KT-GOLD",
    "R_KT-PIF-A",
    "R_FOF",
]

# ชื่อกองทุนสำหรับแสดงผลในตาราง (เรียงลำดับ 1-7 ตามแบบ)
display_names = [
    "PVDKTSS",
    "PVDKTFIX-1Y3Y",
    "KT-BOND",
    "KT-GEQ-A",
    "KT-GOLD",
    "KT-PIF-A",
    "FOF-Thai EQ",
]


def parse_thai_date(val):
  s = str(val).strip()
  parts = s.split("/")
  if len(parts) == 3:
    d, m, y = int(parts[0]), int(parts[1]), int(parts[2])
    if y > 2400:  # แปลง พ.ศ. เป็น ค.ศ.
      y -= 543
    return pd.Timestamp(year=y, month=m, day=d)
  return pd.to_datetime(s, errors="coerce")


@st.cache_data(ttl=60)
def load_data():
  df = pd.read_csv(CSV_URL)
  df = df.rename(columns={df.columns[0]: "Date"})
  df["Date"] = df["Date"].apply(parse_thai_date)
  df = df.dropna(subset=["Date"])

  for col in fund_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0

  return df.sort_values("Date")


try:
  df = load_data()
except Exception as e:
  st.error(f"ไม่สามารถดึงข้อมูลจาก Google Sheets ได้: {e}")
  st.stop()

# --- 2. รับข้อมูลจากผู้ใช้ (หน้าบ้าน) ---
st.sidebar.header("กรอกข้อมูลเพื่อคำนวณพอร์ต")
selected_date = st.sidebar.date_input(
    "วันที่ / ไตรมาสปัจจุบัน", datetime.date.today()
)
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
  st.warning(
      "ข้อมูลย้อนหลังก่อนวันที่เลือกมีน้อยเกินไป (ควรมีอย่างน้อย 4 ไตรมาส)"
  )
  st.stop()

mu = df_filtered[fund_cols].mean().values
Sigma = df_filtered[fund_cols].cov().values
Sigma = (Sigma + Sigma.T) / 2
n = len(fund_cols)

# --- 3. แก้สมการ Optimization (เงื่อนไขแผน 12 DIY) ---
constraints = [
    {"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
    {"type": "ineq", "fun": lambda x: 0.2 - (x[4] + x[5])},
    {
        "type": "ineq",
        "fun": lambda x: target_sd - np.sqrt(max(x @ Sigma @ x, 0.0)),
    },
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
latest_dt = df_filtered["Date"].max()
latest_th = f"{latest_dt.day:02d}/{latest_dt.month:02d}/{latest_dt.year + 543}"
st.subheader(f"ผลลัพธ์พอร์ตการลงทุน (ข้อมูลอัปเดตถึง: {latest_th})")

if res.success:
  w_opt = res.x
  exp_ret = (mu @ w_opt) * 100
  port_sd = np.sqrt(max(w_opt @ Sigma @ w_opt, 0.0)) * 100

  col1, col2, col3 = st.columns(3)
  col1.metric("ผลตอบแทนคาดหวัง (% ต่อไตรมาส)", f"{exp_ret:.4f}%")
  col2.metric("ความเสี่ยงพอร์ต (% SD ต่อไตรมาส)", f"{port_sd:.4f}%")
  col3.metric("จำนวนไตรมาสที่ใช้คำนวณ", f"{len(df_filtered)} ไตรมาส")

  st.markdown("#### สัดส่วนการจัดพอร์ตที่แนะนำ")

  # ตารางแสดงครบทั้ง 7 กองทุน เรียงลำดับ 1-7
  res_all_df = pd.DataFrame({
      "ลำดับ": range(1, 8),
      "กองทุน": display_names,
      "สัดส่วน (%)": w_opt * 100,
  })
  st.dataframe(
      res_all_df.style.format({"สัดส่วน (%)": "{:.2f}%"}),
      use_container_width=True,
      hide_index=True,
  )

  # กราฟโดนัทวางไว้ด้านล่าง (แสดงเฉพาะกองทุนที่มีน้ำหนัก > 0.01%)
  chart_df = res_all_df[res_all_df["สัดส่วน (%)"] > 0.01].copy()
  fig = px.pie(
      chart_df,
      values="สัดส่วน (%)",
      names="กองทุน",
      hole=0.45,
  )
  fig.update_layout(
      legend=dict(
          orientation="v",
          yanchor="middle",
          y=0.5,
          xanchor="left",
          x=1.02,
      ),
      margin=dict(t=20, b=20, l=20, r=20),
  )
  st.plotly_chart(fig, use_container_width=True)
else:
  st.warning(
      "ความเสี่ยงที่กรอกต่ำกว่าความเสี่ยงต่ำสุด (MVP) ของข้อมูลช่วงนี้"
      " กรุณาเพิ่มค่าความเสี่ยงที่รับได้"
  )
