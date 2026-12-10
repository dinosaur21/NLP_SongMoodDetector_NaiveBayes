import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mood_engine import (MOODS, explain, load_metrics, load_test_songs, mood_progression, predict)

st.set_page_config(page_title="Lyrics Mood Detector", page_icon=None, layout="wide")

MOOD_COLORS = {"happy": "#F7D794", "sad": "#9DB8E8", "angry": "#F2A6A6",
               "romantic": "#F4B6D2", "unclear": "#CBD5E1"}
INK, MUTED, CARD, LINE = "#24456E", "#6B84A6", "#FFFFFF", "#D3E3FA"

_SVG = {
    "happy": '<circle cx="12" cy="12" r="3.8"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/>',
    "sad": '<path d="M7 15.5a4 4 0 1 1 .9-7.9A5 5 0 0 1 17.4 9.5 3.2 3.2 0 0 1 17 15.5H7z"/><path d="M9 18.5l-.6 1.6M13 18.5l-.6 1.6M17 18.5l-.6 1.6"/>',
    "angry": '<path d="M12 3c.9 3.4 5 4.9 5 9.8a5 5 0 0 1-10 0c0-2 1-3.4 2.1-4.4.1 2 .9 3 2 3 0-3-1-4.900.9-8.400z"/>',
    "romantic": '<path d="M12 20s-7-4.400-7-10a4 4 0 0 1 7-2.500A4 4 0 0 1 19 10c0 5.600-7 10-7 10z"/>',
    "unclear": '<circle cx="12" cy="12" r="8"/><path d="M9.800 9.500a2.300 2.300 0 0 1 4.400.8c0 1.500-2.200 1.800-2.200 3.200M12 16.600v.1"/>',
    "note": '<path d="M9 18V6.500l10-2V16"/><circle cx="6.500" cy="18" r="2.500"/><circle cx="16.500" cy="16" r="2.500"/>',
    "sparkle": '<path d="M12 3l1.900 5.100L19 10l-5.100 1.900L12 17l-1.900-5.100L5 10l5.100-1.900z"/><path d="M19 15.500l.7 1.800 1.800.7-1.800.7-.7 1.800-.7-1.800-1.800-.7 1.800-.7z"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (f'<svg class="ico" xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{INK}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            f'{_SVG.get(name, _SVG["unclear"])}</svg>')


st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg, #F3F8FF 0%, #E6F0FE 100%); }}
.block-container {{ padding-top: 2.2rem; max-width: 1150px; }}
h1, h2, h3, h4, p, label, span, div {{ color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.hero {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 26px; padding: 26px 30px;
        box-shadow: 0 6px 24px rgba(111,168,240,.14); margin-bottom: 18px; }}
.hero h1 {{ margin: 0 0 4px 0; font-size: 2rem; letter-spacing: -.3px; }}
.hero p {{ margin: 0; color: {MUTED}; }}
.pill {{ display: inline-block; background: #E4EFFE; color: {INK}; border-radius: 999px;
        padding: 4px 13px; font-size: .78rem; margin: 12px 8px 0 0; border: 1px solid {LINE}; }}

.card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 22px; padding: 20px 22px;
        box-shadow: 0 4px 18px rgba(111,168,240,.10); margin-bottom: 14px; }}
.card h4 {{ margin: 0 0 10px 0; font-size: 1rem; }}
.muted {{ color: {MUTED}; font-size: .88rem; }}

.mood-badge {{ display: inline-block; border-radius: 18px; padding: 12px 26px; font-size: 1.6rem;
              font-weight: 700; letter-spacing: .3px; }}
.bar-row {{ display: flex; align-items: center; margin: 9px 0; gap: 12px; }}
.bar-label {{ width: 82px; font-size: .9rem; }}
.bar-track {{ flex: 1; background: #EAF2FD; border-radius: 999px; height: 16px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ width: 46px; text-align: right; font-size: .88rem; }}
.chip {{ display: inline-block; border-radius: 999px; padding: 4px 12px; margin: 3px 6px 3px 0;
        font-size: .83rem; }}

.stat {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 20px; padding: 16px 18px;
        box-shadow: 0 4px 16px rgba(111,168,240,.10); text-align: center; }}
.stat .num {{ font-size: 1.7rem; font-weight: 700; }}
.stat .lbl {{ color: {MUTED}; font-size: .82rem; margin-top: 2px; }}

/* inputs */
.stTextArea textarea {{ border-radius: 18px !important; border: 1px solid {LINE} !important;
                       background: #FAFCFF !important; color: {INK} !important; }}
div[data-baseweb="select"] > div {{ border-radius: 16px !important; background: #FAFCFF !important;
                                   border: 1px solid {LINE} !important; }}
.stButton > button {{ border-radius: 16px; border: 0; background: #7FB2F0; color: white;
                     padding: .55rem 1.4rem; font-weight: 600; }}
.stButton > button:hover {{ background: #6AA2E6; color: white; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
.stTabs [data-baseweb="tab"] {{ background: #E4EFFE; border-radius: 999px; padding: 8px 20px; height: auto; }}
.stTabs [aria-selected="true"] {{ background: #7FB2F0 !important; }}
.stTabs [aria-selected="true"] p {{ color: white !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

.stDataFrame {{ border-radius: 16px; overflow: hidden; }}
img {{ border-radius: 16px; }}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
.stApp { background-color: #EAF3FF;
  background-image:
    radial-gradient(circle at 12% 18%, rgba(185,211,245,.55) 0, rgba(185,211,245,0) 22%),
    radial-gradient(circle at 88% 12%, rgba(244,182,210,.35) 0, rgba(244,182,210,0) 20%),
    radial-gradient(circle at 78% 82%, rgba(200,184,240,.35) 0, rgba(200,184,240,0) 24%),
    radial-gradient(circle at 8% 86%, rgba(168,220,209,.30) 0, rgba(168,220,209,0) 20%),
    linear-gradient(180deg, #F3F8FF 0%, #E6F0FE 100%);
  background-attachment: fixed; animation: drift 22s ease-in-out infinite alternate; background-size: 120% 120%; }
@keyframes drift { from { background-position: 0% 0%; } to { background-position: 100% 100%; } }

.ico { vertical-align: -4px; flex: none; }
.hero-top { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
.hero-top h1 { margin: 0 !important; }
.logo { width: 52px; height: 52px; border-radius: 18px; display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #D6E6FD, #F4DCEA); box-shadow: 0 4px 14px rgba(111,168,240,.25);
        animation: bob 3.2s ease-in-out infinite; }
@keyframes bob { 0%,100% { transform: translateY(0) rotate(-4deg); } 50% { transform: translateY(-4px) rotate(4deg); } }

.hero, .card, .stat { transition: transform .22s ease, box-shadow .22s ease; }
.hero:hover, .card:hover, .stat:hover { transform: translateY(-3px); box-shadow: 0 12px 30px rgba(111,168,240,.24); }
.pill { transition: transform .18s ease, background .18s ease; }
.pill:hover { transform: scale(1.07); background: #D6E6FD; }
.chip { transition: transform .18s ease; cursor: default; }
.chip:hover { transform: translateY(-2px) scale(1.06); }
.stButton > button { transition: transform .15s ease, box-shadow .15s ease; box-shadow: 0 4px 12px rgba(111,168,240,.35); }
.stButton > button:hover { transform: translateY(-2px) scale(1.03); }
.stButton > button:active { transform: scale(.97); }
.stTabs [data-baseweb="tab"] { transition: transform .15s ease; }
.stTabs [data-baseweb="tab"]:hover { transform: translateY(-2px); }

.mood-badge { display: inline-flex !important; align-items: center; gap: 10px; animation: pop .45s cubic-bezier(.2,1.4,.4,1); }
@keyframes pop { from { transform: scale(.7); opacity: 0; } to { transform: scale(1); opacity: 1; } }
.bar-fill { animation: grow .9s cubic-bezier(.2,.9,.3,1); }
@keyframes grow { from { width: 0; } }
.bar-label { width: 108px !important; display: flex; align-items: center; gap: 6px; }
.empty { display: flex; align-items: center; gap: 12px; }
</style>
""", unsafe_allow_html=True)

_trail_html = ("<script>" + """(function () {
  var P, d;
  try { P = window.parent; d = P.document; } catch (e) { return; }
  if (P.matchMedia && P.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  if (P.__moodTrailCleanup) { try { P.__moodTrailCleanup(); } catch (e) {} }

  var c = d.createElement("canvas");
  c.id = "mood-trail";
  c.style.cssText = "position:fixed;left:0;top:0;width:100vw;height:100vh;pointer-events:none;z-index:99999;";
  d.body.appendChild(c);
  var ctx = c.getContext("2d");
  var dpr = P.devicePixelRatio || 1;
  var parts = [], raf = null, lx = -99, ly = -99;
  var colors = ["#9DB8E8", "#B9D3F5", "#F4B6D2", "#F7D794", "#C8B8F0", "#A8DCD1"];

  function resize() {
    c.width = P.innerWidth * dpr; c.height = P.innerHeight * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();

  function spawn(x, y, burst) {
    var n = burst ? 12 : 1;
    for (var i = 0; i < n; i++) {
      var a = Math.random() * Math.PI * 2, sp = burst ? 1 + Math.random() * 2.4 : 0.3 + Math.random() * 0.6;
      parts.push({
        x: x + (Math.random() - 0.5) * 6, y: y + (Math.random() - 0.5) * 6,
        vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - (burst ? 0.5 : 0.35),
        life: 0, max: burst ? 55 : 38 + Math.random() * 14,
        size: burst ? 5 + Math.random() * 5 : 3.5 + Math.random() * 4.5,
        color: colors[(Math.random() * colors.length) | 0],
        shape: (Math.random() * 3) | 0, rot: Math.random() * 6, vr: (Math.random() - 0.5) * 0.12
      });
    }
    if (!raf) raf = P.requestAnimationFrame(tick);
  }

  function heart(s) {
    ctx.beginPath();
    ctx.moveTo(0, s * 0.35);
    ctx.bezierCurveTo(-s, -s * 0.2, -s * 0.5, -s, 0, -s * 0.4);
    ctx.bezierCurveTo(s * 0.5, -s, s, -s * 0.2, 0, s * 0.35);
    ctx.fill();
  }
  function sparkle(s) {
    ctx.beginPath();
    ctx.moveTo(0, -s);
    ctx.quadraticCurveTo(0, 0, s, 0);
    ctx.quadraticCurveTo(0, 0, 0, s);
    ctx.quadraticCurveTo(0, 0, -s, 0);
    ctx.quadraticCurveTo(0, 0, 0, -s);
    ctx.fill();
  }

  function tick() {
    ctx.clearRect(0, 0, P.innerWidth, P.innerHeight);
    for (var i = parts.length - 1; i >= 0; i--) {
      var p = parts[i];
      p.life++; p.x += p.vx; p.y += p.vy; p.vy += 0.012; p.rot += p.vr;
      var t = p.life / p.max;
      if (t >= 1) { parts.splice(i, 1); continue; }
      ctx.save();
      ctx.translate(p.x, p.y); ctx.rotate(p.rot);
      ctx.globalAlpha = (1 - t) * 0.9;
      ctx.fillStyle = p.color;
      var s = p.size * (1 - t * 0.4);
      if (p.shape === 0) { ctx.beginPath(); ctx.arc(0, 0, s * 0.6, 0, 6.2832); ctx.fill(); }
      else if (p.shape === 1) sparkle(s);
      else heart(s * 0.8);
      ctx.restore();
    }
    raf = parts.length ? P.requestAnimationFrame(tick) : null;
    if (!raf) ctx.clearRect(0, 0, P.innerWidth, P.innerHeight);
  }

  function onMove(e) {
    var dx = e.clientX - lx, dy = e.clientY - ly;
    if (dx * dx + dy * dy > 150) { lx = e.clientX; ly = e.clientY; spawn(e.clientX, e.clientY, false); }
  }
  function onClick(e) { spawn(e.clientX, e.clientY, true); }

  P.addEventListener("mousemove", onMove);
  P.addEventListener("click", onClick);
  P.addEventListener("resize", resize);
  P.__moodTrailCleanup = function () {
    P.removeEventListener("mousemove", onMove);
    P.removeEventListener("click", onClick);
    P.removeEventListener("resize", resize);
    if (raf) P.cancelAnimationFrame(raf);
    if (c.parentNode) c.parentNode.removeChild(c);
  };
})();
""" + "</script>")
try:                                   # newer Streamlit
    st.iframe(_trail_html, height=1)
except Exception:                      # older Streamlit
    components.html(_trail_html, height=0)

mt = load_metrics()
test_songs = load_test_songs()

st.markdown(f"""
<div class="hero">
  <div class="hero-top"><div class="logo">{icon("note", 28)}</div><h1>Lyrics Mood Detector</h1></div>
  <p>Paste song lyrics and see which mood the model hears.</p>
  <span class="pill">Naive Bayes</span><span class="pill">TF-IDF</span>
  <span class="pill">{mt['n_total']:,} songs</span><span class="pill">{len(MOODS)} moods</span>
</div>
""", unsafe_allow_html=True)

tab_predict, tab_perf, tab_about = st.tabs(["Detect mood", "Model performance", "About"])

# ---------------------------------------------------------------- detect
with tab_predict:
    options = ["Write or paste my own"] + [f"{r.song_name}  -  {r.artist}" for r in test_songs.itertuples()]

    def load_song():
        choice = st.session_state["song_choice"]
        if choice != options[0]:
            st.session_state["lyrics"] = test_songs.iloc[options.index(choice) - 1]["lyrics"]

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="card"><h4>Your lyrics</h4>', unsafe_allow_html=True)
        st.selectbox("Pick a test song", options, key="song_choice", on_change=load_song,
                     label_visibility="collapsed")
        st.text_area("Lyrics", key="lyrics", height=300, label_visibility="collapsed",
                     placeholder="Paste a song's lyrics here...")
        st.button("Detect mood")
        st.markdown("</div>", unsafe_allow_html=True)

    lyrics = st.session_state.get("lyrics", "")
    with right:
        if not lyrics.strip():
            st.markdown('<div class="card"><h4>Result</h4><div class="empty">' + icon("sparkle", 30) + '<p class="muted" style="margin:0">Paste lyrics or pick a test song '
                        'to see the prediction.</p></div></div>', unsafe_allow_html=True)
        else:
            mood, probs, known = predict(lyrics)
            true_mood = None
            if st.session_state["song_choice"] != options[0]:
                true_mood = test_songs.iloc[options.index(st.session_state["song_choice"]) - 1]["mood"]
            bars = "".join(
                f'<div class="bar-row"><div class="bar-label">{icon(m, 16)}{m.title()}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{probs[m]*100:.0f}%;'
                f'background:{MOOD_COLORS[m]}"></div></div><div class="bar-val">{probs[m]:.0%}</div></div>'
                for m in sorted(MOODS, key=lambda k: -probs[k]))
            extra = f'<p class="muted" style="margin-top:12px">Dataset label for this song: {true_mood}</p>' if true_mood else ""
            note = ('<p class="muted">The model did not recognise any words in this text.</p>'
                    if mood == "unclear" else f'<p class="muted">Recognised {known} distinct words.</p>')
            st.markdown(f"""
            <div class="card"><h4>Predicted mood</h4>
              <div class="mood-badge" style="background:{MOOD_COLORS[mood]}">{icon(mood, 30)}{mood.title()}</div>
              {note}{bars}{extra}</div>""", unsafe_allow_html=True)

            words = explain(lyrics).get(mood, []) if mood != "unclear" else []
            if words:
                chips = "".join(f'<span class="chip" style="background:{MOOD_COLORS[mood]}">{w}</span>' for w in words)
                st.markdown(f'<div class="card"><h4>Words that pushed it towards {mood}</h4>{chips}</div>',
                            unsafe_allow_html=True)

    # ---- part-by-part journey
    if lyrics.strip():
        st.markdown('<div class="card"><h4>Emotional journey, part by part</h4>'
                    '<p class="muted" style="margin:0">The song is cut into small parts, each part gets its own '
                    'prediction, and the curve is smoothed so you can see how the mood moves.</p></div>',
                    unsafe_allow_html=True)
        lpc = st.select_slider("Lines per part", options=[1, 2, 3, 4], value=2)
        prog = mood_progression(lyrics, lpc)
        if len(prog) < 2:
            st.info("This text is too short to split into parts. Try more lines.")
        else:
            fig, ax = plt.subplots(figsize=(10, 3.4))
            ax.stackplot(prog["part"], *[prog[m + "_s"] * 100 for m in MOODS],
                         labels=[m.title() for m in MOODS], colors=[MOOD_COLORS[m] for m in MOODS])
            ax.set_xlim(prog["part"].min(), prog["part"].max())
            ax.set_ylim(0, 100)
            ax.set_xlabel("Song part (start to end)", color=INK)
            ax.set_ylabel("Mood share (%)", color=INK)
            ax.tick_params(colors=INK)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4, frameon=False)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
            plt.close(fig)
            st.image(buf)

            steps = [(1, prog.loc[0, "dominant"])]
            for _, r in prog.iloc[1:].iterrows():
                if r["dominant"] != steps[-1][1]:
                    steps.append((int(r["part"]), r["dominant"]))
            chips = " &rarr; ".join(
                f'<span class="chip" style="background:{MOOD_COLORS[m]}">{m.title()} (part {p})</span>'
                for p, m in steps)
            st.markdown(f'<div class="card"><h4>Journey</h4>{chips}</div>', unsafe_allow_html=True)

            with st.expander("See each part"):
                show = prog[["part", "text", "dominant"]].rename(columns={"dominant": "mood"})
                show["mood"] = show["mood"].str.title()
                st.dataframe(show, hide_index=True)


# ---------------------------------------------------------------- performance
with tab_perf:
    c = st.columns(4)
    stats = [(f"{mt['cv_accuracy']:.1%}", "Cross-validated accuracy"),
             (f"{mt['cv_balanced_accuracy']:.1%}", "Balanced accuracy"),
             (f"{mt['cv_macro_f1']:.2f}", "Macro F1"),
             (f"{mt['chance']:.0%}", "Chance level")]
    for col, (num, lbl) in zip(c, stats):
        col.markdown(f'<div class="stat"><div class="num">{num}</div><div class="lbl">{lbl}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        st.markdown('<div class="card"><h4>Confusion matrix</h4>', unsafe_allow_html=True)
        st.image("assets/confusion_matrix.png")
        st.markdown('<p class="muted">Rows are the real mood, columns are what the model guessed. '
                    'The diagonal shows correct answers.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><h4>Per-mood scores</h4>', unsafe_allow_html=True)
        tbl = pd.DataFrame(mt["per_mood"]).T.rename(columns={"f1-score": "f1"})
        tbl["support"] = tbl["support"].astype(int)
        st.dataframe(tbl.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}))
        st.markdown(f'<p class="muted">Hold-out accuracy on {mt["n_test"]} unseen songs: '
                    f'{mt["holdout_accuracy"]:.1%}. Cross-validation: {mt["cv_accuracy"]:.1%} '
                    f'(+/- {mt["cv_std"]:.1%}).</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><h4>Songs per mood</h4>', unsafe_allow_html=True)
        st.image("assets/mood_distribution.png")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><h4>Most mood-specific words learned</h4>', unsafe_allow_html=True)
    for m in MOODS:
        chips = "".join(f'<span class="chip" style="background:{MOOD_COLORS[m]}">{w}</span>'
                        for w in mt["top_words"][m][:10])
        st.markdown(f'<p style="margin:10px 0 2px"><b>{m.title()}</b></p>{chips}', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.image("assets/top_words.png")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
<div class="card"><h4>How it works</h4>
<p>1. Lyrics are lowercased and cleaned, and common filler words are removed.<br>
2. TF-IDF scores every word by how distinctive it is for a song.<br>
3. Naive Bayes compares those scores with what it learned about each mood and picks the most likely one.</p></div>

<div class="card"><h4>About the data</h4>
<p>The model was trained on <b>{mt['n_total']:,} songs</b> ({mt['n_total']//len(MOODS)} per mood, see the
<code>source</code> column in <code>data/lyrics_mood_data.csv</code>). These are human-labelled lyrics.
</p></div>
""", unsafe_allow_html=True)
