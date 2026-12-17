"""Local Streamlit interface for Basira-AI."""

from html import escape

import streamlit as st

from src.application import load_application


st.set_page_config(page_title="Basira AI", layout="wide")

st.html("""
<style>
    .stMainBlockContainer { max-width: 1240px; padding-top: 3rem; }
    .basira-hero {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        padding: clamp(1.75rem, 5vw, 3rem);
        margin-bottom: 0.65rem;
        border-radius: 1.6rem;
        color: #f5f8ef;
        background: linear-gradient(112deg, #113b31 10%, #1c5544 68%, #306953 100%);
    }
    .basira-hero::after {
        content: "";
        position: absolute;
        width: 21rem;
        height: 21rem;
        right: -2.5rem;
        top: -6rem;
        z-index: -1;
        border-radius: 50%;
        background: repeating-radial-gradient(circle, #cfe6af38 0 1px, transparent 1px 27px);
        mask-image: linear-gradient(135deg, transparent 20%, #000 85%);
    }
    .basira-hero h1 {
        margin: 0 0 .45rem;
        padding: 0;
        color: inherit;
        font-size: clamp(2.65rem, 6vw, 4.8rem);
        font-weight: 750;
        letter-spacing: -.065em;
        line-height: 1;
    }
    .basira-hero p { margin: 0; color: #dae9d7; font-size: 1.08rem; }
    .st-key-voice_panel, .st-key-camera_panel, .st-key-reply_panel {
        border-radius: 1.15rem;
        background: #fcfdf9;
    }
    .basira-ready {
        display: inline-flex;
        align-items: center;
        gap: .5rem;
        color: #245740;
        font-size: .88rem;
        font-weight: 650;
    }
    .basira-ready::before {
        content: "";
        width: .55rem;
        height: .55rem;
        border-radius: 50%;
        background: #4e9763;
    }
    .st-key-voice_panel button[kind="primary"] {
        min-height: 3.35rem;
        border-radius: .8rem;
        font-weight: 650;
    }
    .basira-idle {
        position: relative;
        display: grid;
        place-items: center;
        padding: 1.5rem;
        min-height: 15rem;
        aspect-ratio: 4 / 3;
        overflow: hidden;
        border-radius: .9rem;
        background:
            linear-gradient(90deg, #d4e1c908 1px, transparent 1px) 0 0 / 32px 32px,
            linear-gradient(#d4e1c908 1px, transparent 1px) 0 0 / 32px 32px,
            radial-gradient(ellipse at center, #25483b, #122d26 74%);
        color: #e7efe3;
        text-align: center;
    }
    .basira-idle p {
        max-width: 22rem;
        margin: 0;
        background: #142e27;
        border: 1px solid #b1d3ad3d;
        border-radius: .75rem;
        padding: .8rem 1rem;
    }
    .basira-question { margin: 0 0 .5rem; color: #365a4c; font-size: .94rem; }
    .basira-reply { margin: 0; color: #172e27; font-size: 1.15rem; line-height: 1.55; }
    .st-key-camera_panel [data-testid="stImage"] img { border-radius: .75rem; }
    @media (max-width: 700px) {
        .stMainBlockContainer { padding-top: 2rem; }
        .basira-idle { aspect-ratio: 16 / 10; }
    }
</style>
<header class="basira-hero">
    <h1>Basira AI</h1>
    <p>Pose une question sur ce que voit ta RealSense.</p>
</header>
""")


@st.cache_resource(show_spinner=False)
def get_application():
    return load_application()


with st.spinner("Chargement de Whisper et des modules de Basira-AI…"):
    try:
        application = get_application()
    except Exception as exc:
        st.error(f"Impossible de démarrer Basira-AI. {exc}")
        st.stop()

control, camera = st.columns([1, 1.55], gap="large")
with control:
    with st.container(key="voice_panel", border=True):
        st.subheader("Demande vocale")
        st.html('<span class="basira-ready">Whisper prêt</span>')
        st.write("Clique sur le bouton puis parle dans le micro de cet ordinateur.")
        requested = st.button("Poser une question", type="primary", icon=":material/mic:", width="stretch")
        if requested:
            st.session_state.pop("last_result", None)
            progress = st.status("Écoute en cours. Tu peux parler.", expanded=False)
            try:
                result = application.ask(browser_audio=True)
                st.session_state.last_result = {
                    "raw_image": result["snapshot"].image,
                    "annotated_image": result.get("annotated_image"),
                    "question": result.get("question"),
                    "response": result["response"],
                    "audio": result.get("audio_wav"),
                    "errors": result["errors"],
                }
                progress.update(label="Demande terminée", state="complete")
            except Exception as exc:
                progress.update(label="Demande interrompue", state="error")
                if "device or resource busy" in str(exc).lower():
                    st.error("La RealSense est occupée. Coupe le flux dans RealSense Viewer puis réessaie.")
                else:
                    st.error(str(exc))

    latest = st.session_state.get("last_result")
    if latest:
        with st.container(key="reply_panel", border=True):
            st.subheader("Réponse")
            if latest["question"]:
                st.html(f'<p class="basira-question">{escape(latest["question"])}</p>')
            st.html(f'<p class="basira-reply">{escape(latest["response"])}</p>')
            if latest["audio"]:
                st.audio(latest["audio"], format="audio/wav", autoplay=requested)
            if latest["errors"]:
                with st.expander("Détails de la demande"):
                    for error in latest["errors"]:
                        st.text(error)

with camera:
    with st.container(key="camera_panel", border=True):
        st.subheader("Vue RealSense")
        if latest is None:
            st.html('<div class="basira-idle"><p>L’image s’affichera après ta première demande.</p></div>')
        else:
            if latest["annotated_image"] is None:
                image = latest["raw_image"]
                caption = "Capture couleur"
            else:
                view = st.segmented_control(
                    "Vue de la capture", ["Annotée", "Brute"], default="Annotée",
                    label_visibility="collapsed",
                )
                image = latest["raw_image"] if view == "Brute" else latest["annotated_image"]
                caption = "Capture couleur" if view == "Brute" else "Objets détectés et distances mesurées"
            st.image(image, channels="BGR", caption=caption, width="stretch")
