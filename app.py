import os
import json
from functools import wraps

import pandas as pd
import plotly.graph_objects as go
from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash)
from werkzeug.security import generate_password_hash, check_password_hash

from cleaning import (ACTIVE_PATH, RAW_PATH, REQUIRED_COLUMNS,
                      build_active_dataset, clean_data, validate_columns)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "ganti-dengan-kunci-rahasia-anda")
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024  # maks. 60 MB

# ---------------------------------------------------------------- akun login
# Ganti lewat environment variable ADMIN_USER / ADMIN_PASS bila perlu.
USERS = {
    os.environ.get("ADMIN_USER", "admin"):
        generate_password_hash(os.environ.get("ADMIN_PASS", "admin123"))
}

BULAN_PANJANG = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
                 "Agustus", "September", "Oktober", "November", "Desember"]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
         "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.template_filter("angka")
def angka(n, desimal=0):
    """Format angka ala Indonesia: 92.887 / 21,05"""
    s = f"{n:,.{desimal}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# -------------------------------------------------------------------- data
_cache = {"mtime": None, "df": None}


def load_data():
    """Baca data aktif (di-cache; otomatis dimuat ulang setelah upload)."""
    if not os.path.exists(ACTIVE_PATH):
        if os.path.exists(RAW_PATH):
            build_active_dataset()
        else:
            return None
    mtime = os.path.getmtime(ACTIVE_PATH)
    if _cache["mtime"] != mtime:
        df = pd.read_csv(ACTIVE_PATH, parse_dates=["tgl"])
        df["keterangan"] = pd.Categorical(
            df["keterangan"], categories=["Kecil", "Sedang", "Kuat"], ordered=True)
        _cache.update(mtime=mtime, df=df)
    return _cache["df"]


def filtered_data():
    """Terapkan filter tahun dari query string (?dari=2010&sampai=2020)."""
    df = load_data()
    if df is None or df.empty:
        return None, None
    tahun = df["tgl"].dt.year
    y_min, y_max = int(tahun.min()), int(tahun.max())
    dari = request.args.get("dari", type=int, default=y_min)
    sampai = request.args.get("sampai", type=int, default=y_max)
    if dari > sampai:
        dari, sampai = sampai, dari
    out = df[(tahun >= dari) & (tahun <= sampai)]
    filt = {"years": list(range(y_min, y_max + 1)), "dari": dari, "sampai": sampai}
    return out, filt


# ------------------------------------------------------------------ grafik
WARNA = dict(ink="#0F2330", teal="#23A6B5", red="#F0502F", sand="#F6B33D",
             grid="#E8EEF1")


def to_dict(fig, height=340, left=48):
    fig.update_layout(
        height=height, margin=dict(l=left, r=16, t=10, b=44),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Instrument Sans, sans-serif", color=WARNA["ink"]),
        showlegend=False, bargap=0.15,
    )
    fig.update_xaxes(gridcolor=WARNA["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=WARNA["grid"], zeroline=False)
    return json.loads(fig.to_json())


def chart_per_year(df):
    s = df.groupby(df["tgl"].dt.year).size()
    fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=WARNA["teal"],
                           hovertemplate="%{x}: %{y:,} gempa<extra></extra>"))
    fig.update_xaxes(dtick=1, title="Tahun")
    fig.update_yaxes(title="Jumlah gempa")
    return to_dict(fig)


def chart_map(df, n=6000):
    d = df.sample(min(n, len(df)), random_state=1).sort_values("mag")
    fig = go.Figure(go.Scattergeo(
        lon=d["lon"], lat=d["lat"], mode="markers",
        text=d["remark"] + "<br>M " + d["mag"].astype(str)
             + " · " + d["depth"].astype(str) + " km",
        hoverinfo="text",
        marker=dict(
            size=d["mag"] ** 1.45 * 0.9, color=d["mag"], cmin=1, cmax=8,
            colorscale=[[0, "#3DD6D0"], [0.35, "#F6D55C"],
                        [0.6, "#F6933D"], [1, "#F0502F"]],
            opacity=0.78, line=dict(width=0),
            colorbar=dict(title=dict(text="Mag", font=dict(color="#C5D8DF")),
                          tickfont=dict(color="#C5D8DF"), thickness=10, len=0.7,
                          outlinewidth=0)),
    ))
    fig.update_geos(
        lataxis_range=[-12, 8], lonaxis_range=[94, 142],
        showcountries=True, countrycolor="#3C7A92",
        showland=True, landcolor="#1D4A60",
        showocean=True, oceancolor="#0E2C3E",
        coastlinecolor="#3C7A92", showframe=False,
        projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    fig = to_dict(fig, height=460)
    fig["layout"]["margin"] = dict(l=0, r=0, t=0, b=0)
    return fig


def chart_hist(series, title_x, nbins, color):
    fig = go.Figure(go.Histogram(x=series, nbinsx=nbins, marker_color=color))
    fig.update_xaxes(title=title_x)
    fig.update_yaxes(title="Jumlah gempa")
    return to_dict(fig)


def chart_kategori(df):
    c = df["keterangan"].value_counts().reindex(["Kecil", "Sedang", "Kuat"])
    fig = go.Figure(go.Bar(
        x=c.index.astype(str), y=c.values,
        marker_color=[WARNA["sand"], WARNA["teal"], WARNA["red"]],
        text=[f"{v:,}".replace(",", ".") for v in c.values], textposition="outside"))
    fig.update_yaxes(title="Jumlah gempa")
    return to_dict(fig)


def chart_top_wilayah(df, n=10):
    c = df["remark"].value_counts().head(n)[::-1]
    fig = go.Figure(go.Bar(
        x=c.values, y=c.index, orientation="h", marker_color=WARNA["teal"],
        text=[f"{v:,}".replace(",", ".") for v in c.values], textposition="outside"))
    fig.update_xaxes(title="Jumlah gempa")
    fig = to_dict(fig, height=400, left=230)
    return fig


def chart_depth_mag(df, n=5000):
    d = df.sample(min(n, len(df)), random_state=2)
    fig = go.Figure(go.Scattergl(
        x=d["depth"], y=d["mag"], mode="markers",
        marker=dict(size=4, color=WARNA["red"], opacity=0.35)))
    fig.update_xaxes(title="Kedalaman (km)")
    fig.update_yaxes(title="Magnitudo")
    return to_dict(fig)


def chart_bulan(df):
    s = df.groupby(df["tgl"].dt.month).size().reindex(range(1, 13), fill_value=0)
    fig = go.Figure(go.Bar(x=BULAN, y=s.values, marker_color=WARNA["sand"]))
    fig.update_yaxes(title="Jumlah gempa")
    return to_dict(fig)


def chart_kuat_per_year(df, batas=5.0):
    d = df[df["mag"] >= batas]
    s = d.groupby(d["tgl"].dt.year).size()
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines+markers",
                               line=dict(color=WARNA["red"], width=2.5)))
    fig.update_xaxes(dtick=1, title="Tahun")
    fig.update_yaxes(title=f"Gempa M ≥ {batas:g}")
    return to_dict(fig)


# ------------------------------------------------------------------- login
@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user"):
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        user = request.form.get("username", "").strip()
        pw = request.form.get("password", "")
        if user in USERS and check_password_hash(USERS[user], pw):
            session["user"] = user
            return redirect(url_for("dashboard"))
        flash("Username atau password salah.", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Anda sudah keluar.", "ok")
    return redirect(url_for("login"))


@app.route("/")
def index():
    return redirect(url_for("dashboard"))


# --------------------------------------------------------------- dashboard
@app.route("/dashboard")
@login_required
def dashboard():
    df, filt = filtered_data()
    if df is None or df.empty:
        return render_template("dashboard.html", has_data=False)

    per_hari = df.groupby(df["tgl"].dt.date).size().mean()
    terkuat = df.loc[df["mag"].idxmax()]
    kpi = dict(
        total=len(df), per_hari=per_hari, mag_max=terkuat["mag"],
        mag_max_wilayah=terkuat["remark"], depth_avg=df["depth"].mean(),
    )
    top10 = (df.nlargest(10, "mag")[["tgl", "mag", "depth", "remark"]]
               .assign(tgl=lambda x: x["tgl"].dt.strftime("%d-%m-%Y"))
               .to_dict("records"))
    charts = {"peta": chart_map(df), "tahun": chart_per_year(df)}
    return render_template("dashboard.html", has_data=True, kpi=kpi,
                           top10=top10, charts=charts, filt=filt)


# --------------------------------------------------------------------- EDA
@app.route("/eda")
@login_required
def eda():
    df, filt = filtered_data()
    if df is None or df.empty:
        return render_template("eda.html", has_data=False)

    desc = df[["lat", "lon", "depth", "mag"]].describe().T
    desc_rows = [dict(kolom=k, **{c: float(v) for c, v in r.items()})
                 for k, r in desc.iterrows()]
    missing = [dict(kolom=c, jumlah=int(df[c].isna().sum())) for c in df.columns]
    charts = {
        "hist_mag": chart_hist(df["mag"], "Magnitudo", 40, WARNA["teal"]),
        "hist_depth": chart_hist(df["depth"], "Kedalaman (km)", 50, WARNA["sand"]),
        "kategori": chart_kategori(df),
        "wilayah": chart_top_wilayah(df),
        "depth_mag": chart_depth_mag(df),
        "bulan": chart_bulan(df),
    }
    return render_template("eda.html", has_data=True, filt=filt, charts=charts,
                           desc=desc_rows, missing=missing, n_rows=len(df),
                           n_cols=len(df.columns))


# ----------------------------------------------------------------- insight
@app.route("/insight")
@login_required
def insight():
    df, filt = filtered_data()
    if df is None or df.empty:
        return render_template("insight.html", has_data=False)

    total = len(df)
    t = df.loc[df["mag"].idxmax()]
    per_hari = df.groupby(df["tgl"].dt.date).size().mean()
    wilayah = df["remark"].value_counts()
    tahun = df.groupby(df["tgl"].dt.year).size()
    kat = df["keterangan"].value_counts(normalize=True) * 100
    dangkal = (df["depth"] < 60).mean() * 100
    dalam = (df["depth"] > 300).mean() * 100
    m5 = int((df["mag"] >= 5).sum())

    items = [
        dict(judul="Gempa terkuat",
             isi=f"Magnitudo {t['mag']:.1f} pada {t['tgl'].day} "
                 f"{BULAN_PANJANG[t['tgl'].month - 1]} {t['tgl'].year} di "
                 f"{t['remark']}, kedalaman {int(t['depth'])} km."),
        dict(judul="Frekuensi harian",
             isi=f"Rata-rata tercatat {angka(per_hari, 1)} gempa per hari "
                 f"({angka(total)} kejadian pada periode terpilih)."),
        dict(judul="Wilayah paling aktif",
             isi=f"{wilayah.index[0]} mencatat {angka(wilayah.iloc[0])} gempa "
                 f"({angka(wilayah.iloc[0] / total * 100, 1)}% dari total). "
                 f"Disusul {wilayah.index[1]} ({angka(wilayah.iloc[1])})."),
        dict(judul="Tahun tersibuk",
             isi=f"{int(tahun.idxmax())} dengan {angka(tahun.max())} gempa tercatat."),
        dict(judul="Komposisi kekuatan",
             isi=f"Kecil (<3,0) {angka(kat.get('Kecil', 0), 1)}%, "
                 f"Sedang (3,0–3,9) {angka(kat.get('Sedang', 0), 1)}%, "
                 f"Kuat (≥4,0) {angka(kat.get('Kuat', 0), 1)}%."),
        dict(judul="Kedalaman",
             isi=f"{angka(dangkal, 1)}% gempa berkedalaman dangkal (<60 km), "
                 f"yang paling berpotensi dirasakan di permukaan. "
                 f"Gempa dalam (>300 km) hanya {angka(dalam, 1)}%."),
        dict(judul="Gempa M ≥ 5",
             isi=f"Tercatat {angka(m5)} kejadian, rata-rata "
                 f"{angka(m5 / max(tahun.size, 1), 0)} per tahun."),
    ]
    catatan = ("Jumlah gempa per tahun dipengaruhi jumlah stasiun pencatat dan "
               "tahun pertama/terakhir yang belum penuh, sehingga kenaikan "
               "jumlah belum tentu berarti aktivitas bumi meningkat.")
    return render_template("insight.html", has_data=True, filt=filt, items=items,
                           catatan=catatan,
                           charts={"kuat": chart_kuat_per_year(df)})


# ------------------------------------------------------------------ upload
@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        f = request.files.get("file")
        if not f or f.filename == "":
            flash("Pilih file CSV terlebih dahulu.", "error")
        elif not f.filename.lower().endswith(".csv"):
            flash("Format file harus .csv", "error")
        else:
            try:
                raw = pd.read_csv(f)
                hilang = validate_columns(raw)
                if hilang:
                    flash("Kolom wajib belum ada: " + ", ".join(hilang), "error")
                else:
                    clean = clean_data(raw)
                    if clean.empty:
                        flash("Semua baris tidak valid setelah dibersihkan.", "error")
                    else:
                        clean.to_csv(ACTIVE_PATH, index=False)
                        flash(f"Data berhasil diunggah: {len(clean)} baris "
                              f"({len(raw) - len(clean)} baris dibuang).", "ok")
                        return redirect(url_for("dashboard"))
            except Exception as e:  # file rusak / bukan csv valid
                flash(f"File tidak bisa dibaca: {e}", "error")

    df = load_data()
    info = None
    if df is not None:
        info = dict(baris=len(df), dari=df["tgl"].min(), sampai=df["tgl"].max())
    return render_template("upload.html", info=info, kolom=REQUIRED_COLUMNS)


@app.route("/about")
@login_required
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)