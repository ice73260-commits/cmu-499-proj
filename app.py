import datetime
import urllib.parse
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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

display_names = [
    "PVDKTSS",
    "PVDKTFIX-1Y3Y",
    "KT-BOND",
    "KT-GEQ-A",
    "KT-GOLD",
    "KT-PIF-A",
    "FOF-Thai EQ",
]

# น้ำหนักมาตรฐานแผน 1-10 (ลำดับตรงกับ fund_cols: PVDKTSS, PVDKTFIX-1Y3Y, KT-BOND, KT-GEQ-A, KT-GOLD, KT-PIF-A, R_FOF)
STANDARD_PLANS = {
    "แผนที่ 1": [1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "แผนที่ 2": [0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    "แผนที่ 3": [0.00, 0.90, 0.10, 0.00, 0.00, 0.00, 0.00],
    "แผนที่ 4": [0.00, 0.75, 0.25, 0.00, 0.00, 0.00, 0.00],
    "แผนที่ 5": [0.00, 0.75, 0.15, 0.10, 0.00, 0.00, 0.00],
    "แผนที่ 6": [0.00, 0.70, 0.15, 0.15, 0.00, 0.00, 0.00],
    "แผนที่ 7": [0.00, 0.50, 0.25, 0.25, 0.00, 0.00, 0.00],
    "แผนที่ 8": [0.00, 0.30, 0.30, 0.40, 0.00, 0.00, 0.00],
    "แผนที่ 9": [0.00, 0.10, 0.30, 0.60, 0.00, 0.00, 0.00],
    "แผนที่ 10": [0.00, 0.00, 0.20, 0.80, 0.00, 0.00, 0.00],
}


def parse_thai_date(val):
  s = str(val).strip()
  parts = s.split("/")
  if len(parts) == 3:
    d, m, y = int(parts[0]), int(parts[1]), int(parts[2])
    if y > 2400:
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

  return df.sort_values("Date").reset_index(drop=True)


try:
  df = load_data()
except Exception as e:
  st.error(f"ไม่สามารถดึงข้อมูลจาก Google Sheets ได้: {e}")
  st.stop()

# --- 2. รับข้อมูลจากผู้ใช้ (หน้าบ้าน) ---
st.sidebar.header("กรอกข้อมูลเพื่อคำนวณพอร์ต")
selected_date = st.sidebar.date_input(
    "วันที่ / ไตรมาสปัจจุบัน (ค.ศ.)", datetime.date.today()
)
target_sd_pct = st.sidebar.slider(
    "ความเสี่ยงที่รับได้ (% SD ต่อไตรมาส)",
    min_value=0.1,
    max_value=6.0,
    value=1.5,
    step=0.1,
)
rf_q_pct = st.sidebar.number_input(
    "Risk-free rate (% ต่อไตรมาส สำหรับ Sharpe)",
    min_value=0.0,
    max_value=5.0,
    value=0.25,
    step=0.05,
)
target_sd = target_sd_pct / 100.0
rf_q = rf_q_pct / 100.0

if st.sidebar.button("อัปเดตข้อมูลล่าสุดจากชีต"):
  st.cache_data.clear()
  st.rerun()

df_filtered = df[df["Date"].dt.date <= selected_date].copy()
if len(df_filtered) < 4:
  st.warning(
      "ข้อมูลย้อนหลังก่อนวันที่เลือกมีน้อยเกินไป (ควรมีอย่างน้อย 4 ไตรมาส)"
  )
  st.stop()

mu = df_filtered[fund_cols].mean().values
Sigma = df_filtered[fund_cols].cov().values
Sigma = (Sigma + Sigma.T) / 2
n = len(fund_cols)

bounds = [(0, 1), (0, 1), (0, 1), (0, 1), (0, 0.1), (0, 0.2), (0, 1)]
base_constraints = [
    {"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
    {"type": "ineq", "fun": lambda x: 0.2 - (x[4] + x[5])},
]
x0 = np.array([1 / n] * n)


def port_sd_val(x):
  return float(np.sqrt(max(x @ Sigma @ x, 0.0)))


# พอร์ตตามความเสี่ยงที่ผู้ใช้เลือก
cons_target = base_constraints + [
    {"type": "ineq", "fun": lambda x: target_sd - port_sd_val(x)}
]
res_target = minimize(
    lambda x: -(mu @ x),
    x0,
    method="SLSQP",
    bounds=bounds,
    constraints=cons_target,
)

# Min Variance Portfolio (MVP)
res_mvp = minimize(
    lambda x: port_sd_val(x),
    x0,
    method="SLSQP",
    bounds=bounds,
    constraints=base_constraints,
)

# Max Sharpe Ratio Portfolio
res_sharpe = minimize(
    lambda x: -((mu @ x) - rf_q) / max(port_sd_val(x), 1e-8),
    x0,
    method="SLSQP",
    bounds=bounds,
    constraints=base_constraints,
)

# เส้น Efficient Frontier
mvp_sd = port_sd_val(res_mvp.x) if res_mvp.success else 0.0
max_mu = float(np.max(mu))
sd_grid = np.linspace(max(mvp_sd, 1e-4), max(target_sd * 1.6, mvp_sd + 0.03), 35)
ef_points = []
for s_lim in sd_grid:
  cons_ef = base_constraints + [
      {"type": "ineq", "fun": lambda x, lim=s_lim: lim - port_sd_val(x)}
  ]
  r_ef = minimize(
      lambda x: -(mu @ x),
      x0,
      method="SLSQP",
      bounds=bounds,
      constraints=cons_ef,
  )
  if r_ef.success:
    ef_points.append((port_sd_val(r_ef.x) * 100, float(mu @ r_ef.x) * 100))

# --- 3. แสดงผลลัพธ์หลัก ---
latest_dt = df_filtered["Date"].max()
latest_th = f"{latest_dt.day:02d}/{latest_dt.month:02d}/{latest_dt.year + 543}"
st.subheader(f"ผลลัพธ์พอร์ตการลงทุน (ข้อมูลอัปเดตถึง: {latest_th})")

if res_target.success:
  w_opt = res_target.x
  exp_ret = float(mu @ w_opt) * 100
  port_sd = port_sd_val(w_opt) * 100

  col1, col2, col3 = st.columns(3)
  col1.metric("ผลตอบแทนคาดหวัง (% ต่อไตรมาส)", f"{exp_ret:.4f}%")
  col2.metric("ความเสี่ยงพอร์ต (% SD ต่อไตรมาส)", f"{port_sd:.4f}%")
  col3.metric("จำนวนไตรมาสที่ใช้คำนวณ", f"{len(df_filtered)} ไตรมาส")

  tab1, tab2, tab3 = st.tabs([
      "แผน 12 DIY (พอร์ตแนะนำ)",
      "Efficient Frontier",
      "เทียบกับแผน 1–10",
  ])

  # --- แท็บ 1: ตารางบน + กราฟโดนัทล่าง ---
  with tab1:
    st.markdown("#### สัดส่วนการจัดพอร์ตที่แนะนำ")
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

    chart_df = res_all_df[res_all_df["สัดส่วน (%)"] > 0.01].copy()
    fig_pie = px.pie(chart_df, values="สัดส่วน (%)", names="กองทุน", hole=0.45)
    fig_pie.update_layout(
        legend=dict(
            orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02
        ),
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

  # --- แท็บ 2: กราฟ Efficient Frontier ---
  with tab2:
    fig_ef = go.Figure()
    if ef_points:
      ef_df = pd.DataFrame(ef_points, columns=["SD", "Return"]).drop_duplicates(
          subset=["SD"]
      )
      fig_ef.add_trace(
          go.Scatter(
              x=ef_df["SD"],
              y=ef_df["Return"],
              mode="lines",
              name="Efficient Frontier (แผน 12 DIY)",
          )
      )

    fig_ef.add_trace(
        go.Scatter(
            x=[port_sd],
            y=[exp_ret],
            mode="markers",
            marker=dict(size=13, symbol="circle"),
            name="พอร์ตที่เลือก",
        )
    )
    if res_mvp.success:
      fig_ef.add_trace(
          go.Scatter(
              x=[port_sd_val(res_mvp.x) * 100],
              y=[float(mu @ res_mvp.x) * 100],
              mode="markers",
              marker=dict(size=12, symbol="diamond"),
              name="Min Variance (MVP)",
          )
      )
    if res_sharpe.success:
      fig_ef.add_trace(
          go.Scatter(
              x=[port_sd_val(res_sharpe.x) * 100],
              y=[float(mu @ res_sharpe.x) * 100],
              mode="markers",
              marker=dict(size=13, symbol="star"),
              name="Max Sharpe",
          )
      )

    fig_ef.update_layout(
        xaxis_title="ความเสี่ยง (% SD ต่อไตรมาส)",
        yaxis_title="ผลตอบแทนคาดหวัง (% ต่อไตรมาส)",
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig_ef, use_container_width=True)

  # --- แท็บ 3: เปรียบเทียบกับแผน 1-10 ---
  with tab3:
    rows = []
    for plan_name, w_plan in STANDARD_PLANS.items():
      w_arr = np.array(w_plan, dtype=float)
      p_mu = float(mu @ w_arr) * 100
      p_sd = port_sd_val(w_arr) * 100
      p_sr = (p_mu - rf_q_pct) / max(p_sd, 1e-8)
      rows.append({
          "แผน": plan_name,
          "ผลตอบแทนคาดหวัง (%)": p_mu,
          "ความเสี่ยง (% SD)": p_sd,
          "Sharpe (รายไตรมาส)": p_sr,
      })
    rows.append({
        "แผน": "แผน 12 DIY (ที่เลือก)",
        "ผลตอบแทนคาดหวัง (%)": exp_ret,
        "ความเสี่ยง (% SD)": port_sd,
        "Sharpe (รายไตรมาส)": (exp_ret - rf_q_pct) / max(port_sd, 1e-8),
    })
    comp_df = pd.DataFrame(rows)

    st.dataframe(
        comp_df.style.format({
            "ผลตอบแทนคาดหวัง (%)": "{:.4f}%",
            "ความเสี่ยง (% SD)": "{:.4f}%",
            "Sharpe (รายไตรมาส)": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig_comp = px.scatter(
        comp_df,
        x="ความเสี่ยง (% SD)",
        y="ผลตอบแทนคาดหวัง (%)",
        text="แผน",
        size=[14 if "12 DIY" in p else 8 for p in comp_df["แผน"]],
    )
    fig_comp.update_traces(textposition="top center")
    st.plotly_chart(fig_comp, use_container_width=True)

    # สรุปเปรียบเทียบอัตโนมัติกับแผนที่มีความเสี่ยงใกล้เคียงที่สุด
    std_only = comp_df[comp_df["แผน"] != "แผน 12 DIY (ที่เลือก)"].copy()
    std_only["diff_sd"] = (std_only["ความเสี่ยง (% SD)"] - port_sd).abs()
    nearest = std_only.sort_values("diff_sd").iloc[0]
    diff_ret = exp_ret - nearest["ผลตอบแทนคาดหวัง (%)"]
    st.info(
        f"เทียบกับ **{nearest['แผน']}** (SD ใกล้เคียงที่สุดที่"
        f" {nearest['ความเสี่ยง (% SD)']:.2f}%) แผน 12 DIY ที่เลือกมีผลตอบแทนคาดหวัง"
        f" {'สูงกว่า' if diff_ret >= 0 else 'ต่ำกว่า'} **{abs(diff_ret):.4f}%**"
        " ต่อไตรมาส"
    )
else:
  st.warning(
      "ความเสี่ยงที่กรอกต่ำกว่าความเสี่ยงต่ำสุด (MVP) ของข้อมูลช่วงนี้"
      " กรุณาเพิ่มค่าความเสี่ยงที่รับได้"
  )

# --- 4. ส่วนเสริมด้านล่าง: ข้อมูลย้อนหลัง & ข้อจำกัด ---
with st.expander("ดูข้อมูลผลตอบแทนย้อนหลังและค่าเฉลี่ย/SD รายกองทุน"):
  stats_df = pd.DataFrame({
      "กองทุน": display_names,
      "ค่าเฉลี่ย μ (% ต่อไตรมาส)": mu * 100,
      "ความเสี่ยง σ (% SD ต่อไตรมาส)": np.sqrt(np.diag(Sigma)) * 100,
  })
  st.markdown("**สถิติรายกองทุน (ตามช่วงเวลาที่เลือก)**")
  st.dataframe(
      stats_df.style.format({
          "ค่าเฉลี่ย μ (% ต่อไตรมาส)": "{:.4f}%",
          "ความเสี่ยง σ (% SD ต่อไตรมาส)": "{:.4f}%",
      }),
      use_container_width=True,
      hide_index=True,
  )

  show_hist = df_filtered.copy()
  show_hist["วันที่ (พ.ศ.)"] = show_hist["Date"].apply(
      lambda d: f"{d.day:02d}/{d.month:02d}/{d.year + 543}"
  )
  cols_order = ["วันที่ (พ.ศ.)"] + fund_cols
  st.markdown("**ข้อมูลผลตอบแทนย้อนหลัง**")
  st.dataframe(show_hist[cols_order], use_container_width=True, hide_index=True)

  csv_bytes = show_hist[cols_order].to_csv(index=False).encode("utf-8-sig")
  st.download_button(
      label="ดาวน์โหลดข้อมูลย้อนหลัง (CSV)",
      data=csv_bytes,
      file_name=f"cmu_pvd_returns_{latest_th.replace('/', '-')}.csv",
      mime="text/csv",
  )

with st.expander("เงื่อนไขการลงทุนและข้อจำกัดของโมเดล"):
  st.markdown("""
    * **ข้อจำกัดแผน 12 DIY:** $\\sum x_i = 1$, $x_i \\ge 0$, `KT-GOLD` $\\le 10\\%$, `KT-PIF-A` $\\le 20\\%$, และ `KT-GOLD + KT-PIF-A` $\\le 20\\%$
    * **แหล่งข้อมูล:** ดึงจาก Google Sheets (`ชีต1`) แบบรายไตรมาส แปลงวันที่ พ.ศ. เป็น ค.ศ. และแปลงค่า `%` เป็นทศนิยมอัตโนมัติ
    * **ข้อจำกัด:** การคำนวณอิงข้อมูลย้อนหลังและ Mean-Variance Optimization ไม่ใช่การรับประกันผลตอบแทนในอนาคต และควรตรวจสอบความเหมาะสมกับระดับความเสี่ยงส่วนบุคคลก่อนปรับแผนจริง
    """)
