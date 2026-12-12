import base64, html, re
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st

# ===== EDIT IDENTITAS DI SINI =====
DEVELOPER = "Nama Pengembang (NIM)"
TEAM = ["Anggota 1 (NIM)", "Anggota 2 (NIM)", "Anggota 3 (NIM)"]
CAMPUS = "Program Studi, Universitas"
# ==================================
NAVY, ORANGE, GREEN, RED = "#0F2142", "#FF8A1F", "#2FD18B", "#FF5A4E"
COLORS = {"Ham": GREEN, "Spam": ORANGE}
PAGES = ["🏠 Home", "🔍 Spam Detector", "📊 Dataset Analytics", "🧠 Model Insights", "🛡️ About"]
st.set_page_config("MAILGUARD", "🛡️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;800&family=Manrope:wght@400;600&display=swap');
.stApp{background:radial-gradient(1000px 500px at 90% -5%,#1b3566,#08142B 65%);font-family:Manrope,sans-serif}
h1,h2,h3{font-family:Sora,sans-serif!important;letter-spacing:-.02em}
[data-testid=stSidebar]{border-right:1px solid #ffffff14}
.card{background:linear-gradient(145deg,#132a55,#0d1d3d);border:1px solid #ffffff17;border-radius:18px;padding:22px;box-shadow:0 12px 30px #0005;margin-bottom:14px;height:100%}
.card b{font:800 1.7rem Sora,sans-serif;display:block}
.hero{font:800 clamp(2.2rem,4.5vw,3.9rem)/1.1 Sora,sans-serif;margin:30px 0 18px}
.stButton button{border-radius:12px;padding:.6rem 1.4rem;font-weight:600}
.verdict{border-radius:20px;padding:28px;border:2px solid var(--c);background:color-mix(in srgb,var(--c) 14%,#0d1d3d)}
.verdict b{font:800 2.4rem Sora,sans-serif;color:var(--c)}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load(Path(__file__).parent / "mailguard.joblib")
try:
    A = load()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}. Letakkan mailguard.joblib di folder app.py dan samakan versi library dengan Colab.")
    st.stop()
model, vocab, info, eda = A["model"], A["vocab"], A["info"], A["eda"]

def card(col, title, body):
    col.markdown(f"<div class='card'><b>{title}</b>{body}</div>", unsafe_allow_html=True)

def chart(fig, note=""):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=50, l=10, r=10, b=10))
    st.plotly_chart(fig)
    if note: st.caption("💡 " + note)

def go(page):
    st.session_state.page = page

def clear():
    st.session_state.mail = ""

def home():
    left, right = st.columns([1.3, 1], vertical_alignment="center")
    left.markdown("<div class='hero'>Protect Your Inbox with Intelligent AI</div>", unsafe_allow_html=True)
    left.write("MAILGUARD memeriksa isi email berbahasa Inggris dengan Machine Learning dan memberi tahu apakah polanya mirip spam, lengkap dengan alasannya.")
    left.button("✉️ Start Scanning", type="primary", on_click=go, args=(PAGES[1],))
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 320'>
<g fill='none' stroke='#3d5c99' stroke-dasharray='4 8'><circle cx='200' cy='160' r='150'/><circle cx='200' cy='160' r='115'/></g>
<rect x='70' y='95' width='230' height='150' rx='18' fill='#fff'/><path d='M76 105l109 85 109-85' fill='none' stroke='{NAVY}' stroke-width='7'/>
<path d='M290 150l62 22v45c0 42-30 65-62 77-32-12-62-35-62-77v-45z' fill='{ORANGE}'/><path d='M262 220l20 20 37-42' fill='none' stroke='#fff' stroke-width='12'/>
<path d='M90 30l45 78H45z' fill='{RED}'/><path d='M90 55v25m0 11v6' stroke='#fff' stroke-width='8'/></svg>"""
    right.markdown(f"<img width='100%' alt='Email dengan perisai dan tanda peringatan' src='data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}'>", unsafe_allow_html=True)
    spam = (eda.Kelas == "Spam").mean()
    for col, (v, t) in zip(st.columns(4), [(f"{info['raw']:,}", "email dalam dataset"), (f"{info['clean']:,}", "email unik dipakai"),
            (f"{spam:.1%}", "di antaranya spam"), (f"{A['results'][A['best']]['F1-score']:.1%}", "F1 spam pada data uji")]):
        card(col, v, t)
    st.subheader("Fitur utama")
    for col, (t, d) in zip(st.columns(3), [("🛡️ Deteksi instan", "Tempel email, dapatkan status dan probabilitas."),
            ("🔎 Alasan prediksi", "Lihat kata yang mendorong hasil ke spam atau ham."), ("📈 Transparan", "Data dan performa model bisa diperiksa.")]):
        card(col, t, d)
    st.info("Penyaringan spam membantu mengurangi gangguan, penipuan, dan risiko mengklik tautan berbahaya.")

def detector():
    st.title("Spam Detector")
    st.text_area("Isi email (bahasa Inggris)", key="mail", height=240,
                 placeholder="Subject: Congratulations!\nYou have won a free prize. Click here to claim your money now.")
    a, b, _ = st.columns([1, 1, 3])
    run = a.button("🛡️ Analyze Email", type="primary")
    b.button("Clear", on_click=clear)
    if not run: return
    text = st.session_state.mail.lower().strip()
    tokens = re.findall(r"[a-z]{3,}", text)
    if not tokens:
        st.warning("Isi email dalam huruf Latin terlebih dahulu (minimal satu kata 3 huruf)."); return
    # Sama dengan dataset: hitung kemunculan setiap kosakata sebagai potongan huruf
    x = np.array([[text.count(w) for w in vocab]])
    p = model.predict_proba(x)[0, 1]
    spam = p >= .5
    color, icon, label = (RED, "⚠️", "SPAM") if spam else (GREEN, "🛡️", "HAM")
    msg = "Polanya mirip email spam. Jangan klik tautan atau membalas sebelum memverifikasi pengirim." if spam else "Polanya mirip email biasa. Tetap periksa pengirim dan tautan."
    st.markdown(f"<div class='verdict' style='--c:{color}'><b>{icon} {label}</b><p>{msg}</p>Probabilitas {label}: <strong>{p if spam else 1-p:.1%}</strong></div>", unsafe_allow_html=True)
    st.progress(float(p), text=f"Skor spam {p:.1%}")
    known = set(vocab)
    if len(tokens) < 5 or np.mean([t in known for t in tokens]) < .3:
        st.warning("Teks sangat pendek atau banyak kata di luar kosakata model (misalnya bukan bahasa Inggris). Hasil kurang dapat diandalkan.")
    clf = model.named_steps["clf"]
    weight = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    c = pd.Series(model.named_steps["tfidf"].transform(x).toarray()[0] * weight, index=vocab)
    c = c[[w for w in set(tokens) if w in known]]
    c = c.reindex(c.abs().sort_values(ascending=False).index).head(10)
    if len(c):
        d = pd.DataFrame({"Kata": c.index, "Pengaruh": c.values, "Arah": np.where(c > 0, "Spam", "Ham")})
        chart(px.bar(d, x="Pengaruh", y="Kata", color="Arah", color_discrete_map=COLORS, orientation="h", title="Kata paling berpengaruh"),
              "Ke kanan mendorong ke spam, ke kiri ke ham. Potongan huruf lain juga ikut memengaruhi skor.")
    st.caption("Hasil ini prediksi model, bukan jaminan keamanan email.")

def analytics():
    st.title("Dataset Analytics")
    n = eda.Kelas.value_counts()
    for col, k in zip(st.columns(3), ["Total", "Spam", "Ham"]):
        v = len(eda) if k == "Total" else n[k]
        card(col, f"{v:,}", f"{k} ({v/len(eda):.1%})")
    st.caption(f"Setelah membuang {info['raw']-info['clean']} duplikat; missing values: {info['missing']}.")
    chart(px.pie(eda, names="Kelas", color="Kelas", color_discrete_map=COLORS, hole=.65, title="Distribusi kelas"),
          "Ham lebih banyak, jadi accuracy saja bisa menyesatkan.")
    for field, title in [("Jumlah huruf", "Panjang email"), ("Kosakata terdeteksi", "Jumlah kosakata per email")]:
        med = eda.groupby("Kelas")[field].median()
        chart(px.histogram(eda, x=field, color="Kelas", color_discrete_map=COLORS, nbins=80, log_y=True, barmode="overlay", title=title),
              f"Median spam {med['Spam']:.0f}, ham {med['Ham']:.0f}. Sumbu tegak berskala log.")
    chart(px.box(eda, x="Kelas", y="Jumlah huruf", color="Kelas", color_discrete_map=COLORS, log_y=True, title="Sebaran dan pencilan panjang"),
          "Titik di luar kotak adalah email yang jauh lebih panjang dari biasanya.")
    for col, k in zip(st.columns(2), ["Spam", "Ham"]):
        with col:
            s = A["top"][k]
            chart(px.bar(x=s.head(10).values, y=s.head(10).index, orientation="h", title=f"Top 10 kata {k}",
                         color_discrete_sequence=[COLORS[k]]).update_yaxes(autorange="reversed", title="").update_xaxes(title="Frekuensi"),
                  f"'{s.index[0]}' paling sering pada {k.lower()} (dihitung sebagai potongan huruf).")
            cloud = " ".join(f"<span style='font-size:{13+30*(v/s.max())**.6:.0f}px;margin:6px;color:{COLORS[k]}'>{html.escape(w)}</span>" for w, v in s.sample(frac=1, random_state=1).items())
            st.markdown(f"<div class='card' style='text-align:center'>{cloud}</div>", unsafe_allow_html=True)
    st.caption("💡 Word cloud: makin besar kata, makin sering muncul. Kata khas Enron menunjukkan data ham berasal dari satu perusahaan.")

def insights():
    st.title("Model Insights")
    R, best = A["results"], A["best"]
    m = R[best]
    st.success(f"Model terbaik: **{best}**, dipilih karena F1 spam rata-rata 5-fold cross-validation tertinggi ({m['CV F1']:.2%}). F1 menyeimbangkan email sah yang salah diblokir (precision) dan spam yang lolos (recall).")
    keys = ["Accuracy", "Precision", "Recall", "F1-score"]
    for col, k in zip(st.columns(4), keys): card(col, f"{m[k]:.2%}", k)
    d = pd.DataFrame([{"Model": n, "Metrik": k, "Skor": r[k]} for n, r in R.items() for k in keys])
    chart(px.bar(d, x="Metrik", y="Skor", color="Model", barmode="group", range_y=[0, 1], color_discrete_sequence=["#5B8CFF", ORANGE]),
          f"Diukur pada {info['test']:,} email uji yang tidak dipakai melatih (latih: {info['train']:,}).")
    for col, (n, r) in zip(st.columns(2), R.items()):
        with col:
            st.subheader(n)
            cm = r["cm"]
            chart(px.imshow(cm, x=["Ham", "Spam"], y=["Ham", "Spam"], text_auto=True, color_continuous_scale=["#0F2142", ORANGE],
                            labels=dict(x="Prediksi", y="Aktual")), f"{cm[0][1]} ham salah ditandai spam; {cm[1][0]} spam lolos.")
            st.dataframe(pd.DataFrame(r["report"]).T.round(4))
            st.caption(f"Parameter terpilih: {r['params']}")

def about():
    st.title("🛡️ MAILGUARD")
    st.subheader("AI-Powered Email Spam Detection System")
    st.write("Kami membangun MAILGUARD agar pengguna bisa menilai email mencurigakan dengan cepat dan memahami alasannya.")
    a, b = st.columns(2)
    card(a, "Masalah", "Spam membuang waktu, menenggelamkan pesan penting, dan sering membawa penipuan.")
    card(b, "Tujuan", "Klasifikasi spam/ham yang cepat, terukur, dan transparan.")
    card(a, "Teknologi", "Python, scikit-learn, pandas, Plotly, Streamlit, Google Colab.")
    card(b, "Algoritma", "TF-IDF dengan Multinomial Naive Bayes dan Logistic Regression.")
    st.markdown("**Dataset:** [Email Spam Classification Dataset CSV (Kaggle, balaka18)](https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv)")
    st.caption("Keterbatasan: hanya bahasa Inggris, data lama bercorak Enron, tidak memeriksa pengirim, tautan, atau lampiran.")
    st.subheader("Tim")
    for col, (name, role) in zip(st.columns(len(TEAM) + 1), [(DEVELOPER, "Pengembang")] + [(t, "Anggota") for t in TEAM]):
        card(col, "👤", f"<strong>{html.escape(name)}</strong><br>{role}")
    st.caption(CAMPUS)

st.sidebar.markdown("## 🛡️ MAILGUARD")
page = st.sidebar.radio("Navigasi", PAGES, key="page", label_visibility="collapsed")
st.sidebar.caption("AI-Powered Email Spam Detection System")
dict(zip(PAGES, [home, detector, analytics, insights, about]))[page]()
