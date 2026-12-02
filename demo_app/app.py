"""Demo tương tác DDC trên Amazon-Book.

Chạy:  .venv/bin/streamlit run demo_app/app.py
(Cần chạy demo_app/precompute.py trước một lần.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CACHE = APP_DIR / "cache"
ART = ROOT / "artifacts" / "amazon-book"
TITLES_CSV = APP_DIR / "item_titles.csv"

BACKBONES = {"Matrix Factorization (MF)": "mf", "LightGCN (mạng nơ-ron đồ thị)": "lightgcn"}
BB_NAME = {"mf": "Matrix Factorization", "lightgcn": "LightGCN"}
PAPER_MRR = {"mf": (0.0557, 0.0660), "lightgcn": (0.0709, 0.0814)}
C_BASE, C_DDC, C_HIST = "#E4572E", "#2E86AB", "#7A7A7A"
# Nhóm độ phổ biến — theo thang màu của bài báo (Hình 1, 2): đỏ = Popular, xanh dương = Niche.
G_POP, G_MID, G_NICHE = "🔴 Phổ biến", "⚪ Trung bình", "🔵 Ngách"
POP_GROUPS = [G_NICHE, G_MID, G_POP]
POP_COLORS = {G_POP: "#D7263D", G_MID: "#CBC3D6", G_NICHE: "#2F4FC2"}

st.set_page_config(page_title="DDC Demo – Amazon-Book", page_icon="📚", layout="wide")

# ----------------------------------------------------------------------------- style (trình chiếu)
FONT = "Be Vietnam Pro, Segoe UI, Helvetica, Arial, sans-serif"
pio.templates["ddc"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=17, color="#1B2838"),
        title=dict(font=dict(size=21)),
        legend=dict(font=dict(size=16)),
        xaxis=dict(title=dict(font=dict(size=18)), tickfont=dict(size=15), automargin=True),
        yaxis=dict(title=dict(font=dict(size=18), standoff=12), tickfont=dict(size=15), automargin=True, ticksuffix="  "),
        hoverlabel=dict(font=dict(size=16)),
        margin=dict(t=70),
    )
)
pio.templates.default = "plotly_white+ddc"
px.defaults.template = "plotly_white+ddc"

st.markdown(
    """
<style>
.block-container { padding-top: 3.2rem; padding-left: 2rem !important; padding-right: 2rem !important; }
/* Banner tiêu đề */
.ddc-hero {
  background: linear-gradient(120deg, #1B4F72 0%, #2E86AB 60%, #48A9C5 100%);
  color: #fff; border-radius: 16px; padding: 1.3rem 1.8rem; margin-bottom: 1.2rem;
  box-shadow: 0 6px 18px rgba(27, 79, 114, .25);
}
.ddc-hero h1 { color: #fff !important; font-size: 1.85rem; line-height: 1.25; margin: 0; padding: 0; }
.ddc-hero p { color: #E3F1F8; font-size: 1.1rem; margin: .35rem 0 0 0; }
/* Tab to, dạng nút */
.stTabs [role="tablist"] { gap: .7rem; border-bottom: none !important; box-shadow: none !important; margin-bottom: .6rem; }
.stTabs [data-testid="stTab"] {
  height: auto; padding: .75rem 1.6rem; border-radius: 12px;
  background: #EEF3F8; border: 1px solid #D5DEE8; transition: background .15s;
}
.stTabs [data-testid="stTab"]:hover { background: #DCE9F3; }
.stTabs [data-testid="stTab"] p { font-size: 1.3rem !important; font-weight: 600; color: #1B2838; }
.stTabs [data-testid="stTab"][aria-selected="true"] {
  background: #2E86AB; border-color: #2E86AB; box-shadow: 0 4px 12px rgba(46, 134, 171, .35);
}
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #fff !important; }
.stTabs .react-aria-SelectionIndicator { display: none; }
/* Metric dạng thẻ */
[data-testid="stMetric"] {
  background: #F7FAFC; border: 1px solid #D5DEE8; border-left: 6px solid #2E86AB;
  border-radius: 12px; padding: .8rem 1.1rem;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  overflow: visible !important; text-overflow: clip !important; font-size: clamp(1.5rem, 2.4vw, 2.4rem) !important;
}
[data-testid="stMetricLabel"] p { font-size: 1rem !important; font-weight: 600; color: #4A5A6B; line-height: 1.3; }
/* Tiêu đề cột Lịch sử / Baseline / DDC */
h3 { border-bottom: 3px solid #E6EFF6; padding-bottom: .3rem; }
/* Caption dễ đọc hơn */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: 1rem !important; color: #3E4C5B !important; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; }
/* Chú giải ✅ Đã đọc */
.ddc-legend {
  background: #F2FBF5; border: 1px solid #BFE6CB; border-left: 6px solid #2E9E5B;
  border-radius: 12px; padding: .7rem 1.1rem; margin: .4rem 0 1rem 0; font-size: 1.05rem; line-height: 1.55;
}
.ddc-hitchip {
  background: #DDF4E4; border: 1px solid #9ED8B0; border-radius: 8px; padding: .1rem .55rem;
  font-weight: 700; white-space: nowrap;
}
/* Nút */
.stButton button { font-weight: 600; padding: .5rem 1rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Đang nạp dữ liệu Amazon-Book ...")
def load_common():
    id_map = json.loads((ART / "id_map.json").read_text(encoding="utf-8"))
    pop = np.load(ART / "train_item_counts.npy").astype(np.int64)
    split = np.load(ART / "split_pairs.npz")
    n_users = len(id_map["user_id"])

    def to_lists(pairs):
        order = np.argsort(pairs[:, 0], kind="stable")
        sp = pairs[order]
        bounds = np.searchsorted(sp[:, 0], np.arange(n_users + 1))
        return sp[:, 1], bounds

    lists = {name: to_lists(split[name]) for name in ("train", "valid", "test")}
    users = dict(np.load(CACHE / "amazon-book-users.npz"))
    summary = json.loads((CACHE / "summary.json").read_text(encoding="utf-8"))

    real = pop[1:]
    q95, q50 = np.percentile(real, 99), np.percentile(real, 90)
    titles = {}
    if TITLES_CSV.exists():
        df = pd.read_csv(TITLES_CSV, dtype=str).dropna()
        titles = dict(zip(df["item_id"], df["title"]))
    return id_map, pop, lists, users, summary, (q50, q95), titles


@st.cache_resource(show_spinner="Đang nạp embedding mô hình ...")
def load_model(backbone: str):
    z = np.load(CACHE / f"amazon-book-{backbone}.npz")
    return {k: z[k] for k in z.files}


id_map, POP, LISTS, USERS, SUMMARY, (Q50, Q95), TITLES = load_common()
ITEM_IDS = id_map["item_id"]


def items_of(split: str, u: int) -> np.ndarray:
    arr, bounds = LISTS[split]
    return arr[bounds[u] : bounds[u + 1]]


def pop_tag(p: int) -> str:
    if p >= Q95:
        return G_POP
    if p >= Q50:
        return G_MID
    return G_NICHE


def item_label(i: int) -> str:
    asin = ITEM_IDS[i]
    return TITLES.get(asin, asin)


LINK_TEXT = r"https://www\.amazon\.com/dp/(.*)"


def item_link(i: int) -> str:
    return f"https://www.amazon.com/dp/{ITEM_IDS[i]}"


def recommend(M, user_vec: np.ndarray, u: int, k: int) -> np.ndarray:
    scores = M["items"] @ user_vec
    scores[0] = -np.inf
    scores[items_of("train", u)] = -np.inf
    scores[items_of("valid", u)] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def with_titles(df: pd.DataFrame, items: np.ndarray) -> pd.DataFrame:
    if TITLES:
        df.insert(df.columns.get_loc("Sách"), "Tên sách", [item_label(i) for i in items])
    return df


HIT_COL, HIT_MARK = "Đã đọc?", "✅"
HIT_HELP = "✅ Đã đọc = người dùng THẬT SỰ đã đọc cuốn này sau đó (tập test), tức là mô hình gợi ý đúng. Mô hình chưa từng được thấy thông tin này."
HIT_BG = "#DDF4E4"


def hit_legend():
    st.markdown(
        f"""<div class="ddc-legend">
  <span class="ddc-hitchip">✅ Đã đọc</span>
  = người dùng <b>thật sự đã đọc</b> cuốn sách được gợi ý này sau đó → <b>gợi ý đúng</b>.
  (Dữ liệu này bị giấu khi huấn luyện, mô hình chưa từng thấy.) <b>Càng nhiều dòng xanh = gợi ý càng đúng.</b>
</div>""",
        unsafe_allow_html=True,
    )


def rec_table(top: np.ndarray, test: set, k: int) -> pd.DataFrame:
    return with_titles(pd.DataFrame(
        {
            HIT_COL: [HIT_MARK if i in test else "" for i in top],
            "Sách": [item_link(i) for i in top],
            "Nhóm": [pop_tag(POP[i]) for i in top],
            "Lượt đọc": [int(POP[i]) for i in top],
        }
    ), top)


# Độ rộng cố định (px) để 4 cột vừa trong 1/3 màn hình, không phải cuộn ngang — cột "Nhóm" luôn thấy ngay.
W_HIT, W_BOOK, W_GROUP, W_POP = 76, 127, 119, 88


def table_columns(max_pop: int) -> dict:
    return {
        HIT_COL: st.column_config.TextColumn("Đã đọc?", width=W_HIT, help=HIT_HELP),
        "Sách": st.column_config.LinkColumn("Sách (ASIN ↗)", display_text=LINK_TEXT, width=W_BOOK),
        "Nhóm": st.column_config.TextColumn("Nhóm", width=W_GROUP),
        "Lượt đọc": st.column_config.ProgressColumn("Lượt đọc", format="%d", min_value=0, max_value=max_pop, width=W_POP),
    }


def show_rec_table(df: pd.DataFrame, max_pop: int):
    hit_rows = df[HIT_COL] == HIT_MARK
    styled = df.style.apply(
        lambda row: [f"background-color: {HIT_BG}" if hit_rows[row.name] else ""] * len(row), axis=1
    )
    st.dataframe(
        styled,
        hide_index=True,
        width="stretch",
        column_config=table_columns(max_pop),
    )


def user_vectors(M, u: int):
    return M["u_base"][u], M["e_pop"], M["e_pref"][u], float(M["alpha"][u]), float(M["beta"][u])


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📚 DDC Demo")
st.sidebar.caption("Amazon-Book · 139K người dùng · 113K sách (item) · 3,3M tương tác")
bb_label = st.sidebar.radio("Mô hình nền (backbone)", list(BACKBONES))
BB = BACKBONES[bb_label]
M = load_model(BB)
K = st.sidebar.slider("Số sách gợi ý (Top-K)", 5, 20, 10)


@st.cache_data
def preset_users(backbone: str):
    m = load_model(backbone)
    hl, mp, tl = USERS["hist_len"], USERS["hist_median_pop"], USERS["test_len"]
    hb, hd = m["hits_base"].astype(int), m["hits_ddc"].astype(int)
    ab, ad = m["avgpop_base"], m["avgpop_ddc"]
    idx = np.arange(len(hl))
    ok = (idx > 0) & (hl >= 8) & (hl <= 40) & (tl >= 1)
    out = {}
    s = idx[ok & (hd > hb)]
    out["DDC gợi ý đúng, Baseline sai"] = s[np.lexsort((-(ab[s] - ad[s]), -(hd[s] - hb[s])))][:40]
    s = idx[ok & (mp <= np.percentile(mp[1:], 10)) & (hd >= 1)]
    out["Người đọc sách ngách"] = s[np.argsort(-(ab[s] - ad[s]))][:40]
    s = idx[ok & (hd >= hb) & (hd >= 1)]
    out["DDC giảm mạnh độ phổ biến"] = s[np.argsort(-(ab[s] - ad[s]))][:40]
    s = idx[ok & (hb > hd)]
    out["Trường hợp DDC kém hơn (trung thực)"] = s[np.argsort(-(hb[s] - hd[s]))][:40]
    return out


PRESETS = preset_users(BB)
st.sidebar.markdown("### 👤 Chọn người dùng")
mode = st.sidebar.selectbox("Cách chọn", list(PRESETS) + ["Ngẫu nhiên", "Nhập số thứ tự người dùng"])
if mode == "Nhập số thứ tự người dùng":
    U = int(st.sidebar.number_input("Số thứ tự người dùng", 1, len(USERS["hist_len"]) - 1, 100))
elif mode == "Ngẫu nhiên":
    if st.sidebar.button("🎲 Đổi người dùng") or "rand_user" not in st.session_state:
        st.session_state.rand_user = int(np.random.default_rng().integers(1, len(USERS["hist_len"])))
    U = st.session_state.rand_user
else:
    cands = PRESETS[mode]
    U = int(
        st.sidebar.selectbox(
            "Người dùng",
            cands,
            format_func=lambda u: f"#{u} · Baseline đúng {M['hits_base'][u]} · DDC đúng {M['hits_ddc'][u]} · {USERS['hist_len'][u]} sách",
        )
    )

hist = items_of("train", U)
test = set(items_of("test", U).tolist())
u_orig, e_pop, e_pref, A_STAR, B_STAR = user_vectors(M, U)
st.sidebar.markdown(
    f"- **Người dùng #{U}**\n"
    f"- Đã đọc (train): **{len(hist)}** sách\n"
    f"- Độ phổ biến trung vị lịch sử: **{int(np.median(POP[hist]))}**\n"
    f"- Sách cần đoán (test): **{len(test)}**\n"
    f"- α\\*ᵤ = **{A_STAR:+.3f}** · β\\*ᵤ = **{B_STAR:+.3f}**"
)
if not TITLES:
    st.sidebar.info("Mẹo: thêm `demo_app/item_titles.csv` (item_id,title) để hiện tên sách thay cho mã ASIN.")

# ----------------------------------------------------------------------------- tabs
st.markdown(
    f"""<div class="ddc-hero">
  <h1>📚 DDC — Giảm thiên lệch độ phổ biến trong gợi ý sách</h1>
  <p>Amazon-Book · {BB_NAME[BB]} · Người dùng #{U} · Top-{K}</p>
</div>""",
    unsafe_allow_html=True,
)
t2, t3 = st.tabs(["① Baseline vs DDC", "② Tự tay chỉnh α, β"])

# ---- Tab 2: compare
with t2:
    st.header(f"Người dùng #{U}: mô hình gốc (Baseline) vs DDC — {BB_NAME[BB]}")
    top_b = recommend(M, u_orig, U, K)
    top_d = recommend(M, u_orig + A_STAR * e_pop + B_STAR * e_pref, U, K)
    max_pop = int(max(POP[top_b].max(), POP[top_d].max(), POP[hist].max()))

    hb, hd = sum(i in test for i in top_b), sum(i in test for i in top_d)
    c = st.columns(5)
    c[0].metric("Baseline gợi ý đúng", f"{hb}/{K}")
    c[1].metric("DDC gợi ý đúng", f"{hd}/{K}", delta=hd - hb)
    c[2].metric("Độ phổ biến TB · Baseline", f"{POP[top_b].mean():.0f}")
    c[3].metric("Độ phổ biến TB · DDC", f"{POP[top_d].mean():.0f}",
                delta=f"{(POP[top_d].mean() / POP[top_b].mean() - 1):+.0%}", delta_color="inverse")
    c[4].metric("Trùng nhau", f"{len(set(top_b) & set(top_d))}/{K}")

    hit_legend()
    # Baseline và DDC mỗi bảng nửa màn hình để đủ 4 cột (kể cả "Nhóm") mà không phải cuộn ngang.
    col_b, col_d = st.columns(2)
    with col_b:
        st.subheader("🟥 Baseline")
        show_rec_table(rec_table(top_b, test, K), max_pop)
    with col_d:
        st.subheader("🟦 DDC")
        show_rec_table(rec_table(top_d, test, K), max_pop)

    hist_tags = [pop_tag(p) for p in POP[hist]]
    hist_mix = " · ".join(f"{hist_tags.count(g)} {g}" for g in (G_POP, G_MID, G_NICHE))
    with st.expander(f"📖 Lịch sử đọc của người dùng: {len(hist)} sách ({hist_mix})"):
        hdf = pd.DataFrame({"Sách": [item_link(i) for i in hist], "Nhóm": hist_tags, "Lượt đọc": POP[hist]})
        hdf = with_titles(hdf, hist)
        st.dataframe(hdf.sort_values("Lượt đọc"), hide_index=True, width="stretch", height=388,
                     column_config=table_columns(max_pop))

    rows = []
    for name, arr in (("Lịch sử", hist), ("Baseline", top_b), ("DDC", top_d)):
        tags = [pop_tag(POP[i]) for i in arr]
        for g in POP_GROUPS:
            rows.append({"Danh sách": name, "Nhóm": g, "Tỉ lệ": tags.count(g) / len(tags)})
    fig = px.bar(pd.DataFrame(rows), x="Tỉ lệ", y="Danh sách", color="Nhóm", orientation="h",
                 color_discrete_map=POP_COLORS, category_orders={"Nhóm": POP_GROUPS},
                 title="Cơ cấu độ phổ biến: lịch sử của người dùng so với hai danh sách gợi ý")
    fig.update_traces(marker_line=dict(color="white", width=1.5))
    fig.update_layout(height=340, xaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.3, title=None))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(f"Độ phổ biến TB = Average Popularity@K: số lượt đọc trung bình của các sách được gợi ý. "
               f"Màu theo bài báo (Hình 1, 2): đỏ = Popular, xanh dương = Niche. "
               f"{G_POP} = top 1% sách (≥{Q95:.0f} lượt đọc) · {G_MID} = top 1–10% · "
               f"{G_NICHE} = 90% sách còn lại (<{Q50:.0f} lượt).")

# ---- Tab 3: manual alpha/beta
with t3:
    st.header("Tự tay hiệu chỉnh: e_u = e_orig + α·e_pop + β·e_pref")
    st.markdown("Kéo thanh trượt để thấy **từng hướng** ảnh hưởng thế nào. (α, β) = (0, 0) chính là Baseline; (α\\*, β\\*) chính là DDC đã học.")

    A_CLIP = float(np.clip(round(A_STAR, 2), -4.0, 4.0))
    B_CLIP = float(np.clip(round(B_STAR, 2), -2.0, 6.0))
    if "ab_user" not in st.session_state or st.session_state.ab_user != (BB, U):
        st.session_state.ab_user = (BB, U)
        st.session_state.alpha = A_CLIP
        st.session_state.beta = B_CLIP

    bcols = st.columns(4)
    if bcols[0].button("↺ Baseline (0, 0)"):
        st.session_state.alpha, st.session_state.beta = 0.0, 0.0
    if bcols[1].button("★ DDC đã học (α*, β*)"):
        st.session_state.alpha, st.session_state.beta = A_CLIP, B_CLIP
    if bcols[2].button("Chỉ α* (bỏ β)"):
        st.session_state.alpha, st.session_state.beta = A_CLIP, 0.0
    if bcols[3].button("Chỉ β* (bỏ α)"):
        st.session_state.alpha, st.session_state.beta = 0.0, B_CLIP

    s1, s2 = st.columns(2)
    alpha = s1.slider("α — dịch theo hướng độ phổ biến e_pop (âm = tránh item phổ biến)", -4.0, 4.0, key="alpha", step=0.05)
    beta = s2.slider("β — dịch theo hướng sở thích cá nhân e_pref", -2.0, 6.0, key="beta", step=0.05)

    vec = u_orig + alpha * e_pop + beta * e_pref
    top_m = recommend(M, vec, U, K)
    top_b = recommend(M, u_orig, U, K)
    hm = sum(i in test for i in top_m)
    c = st.columns(4)
    c[0].metric("Gợi ý đúng", f"{hm}/{K}", delta=hm - sum(i in test for i in top_b))
    c[1].metric("Độ phổ biến TB", f"{POP[top_m].mean():.0f}",
                delta=f"{POP[top_m].mean() / POP[top_b].mean() - 1:+.0%} so với Baseline", delta_color="inverse")
    c[2].metric("Số sách 🔵 ngách",f"{sum(POP[i] < Q50 for i in top_m)}/{K}")
    c[3].metric("Số sách khác Baseline", f"{K - len(set(top_m) & set(top_b))}/{K}")

    hit_legend()
    left, right = st.columns([1.2, 1])
    with left:
        show_rec_table(rec_table(top_m, test, K), int(max(POP[top_m].max(), 1)))
    with right:
        # Quét α (giữ β) để thấy xu hướng
        grid = np.round(np.linspace(-4, 4, 33), 2)
        sweep = []
        for a in grid:
            t = recommend(M, u_orig + a * e_pop + beta * e_pref, U, K)
            sweep.append({"α": a, "Độ phổ biến TB": POP[t].mean(), "Đúng": sum(i in test for i in t)})
        sw = pd.DataFrame(sweep)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sw["α"], y=sw["Độ phổ biến TB"], name="Độ phổ biến TB", line=dict(color=C_BASE, width=3)))
        fig.add_trace(go.Bar(x=sw["α"], y=sw["Đúng"], name="Số sách gợi ý đúng", yaxis="y2",
                             marker_color=C_DDC, opacity=0.35))
        fig.add_vline(x=alpha, line_dash="dash", annotation_text="α hiện tại")
        fig.add_vline(x=A_STAR, line_dash="dot", line_color="green", annotation_text="α*", annotation_position="bottom")
        fig.update_layout(title=f"Quét α (giữ β = {beta:.2f})", xaxis_title="α",
                          yaxis=dict(title="Độ phổ biến TB của Top-K"),
                          yaxis2=dict(title="Số gợi ý đúng", overlaying="y", side="right", rangemode="tozero", dtick=1),
                          legend=dict(orientation="h", y=-0.25), height=420)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("α càng âm → vector người dùng bị đẩy khỏi hướng độ phổ biến → Top-K chuyển dần sang item ngách.")
