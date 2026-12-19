import streamlit as st
from huggingface_hub import InferenceClient

st.set_page_config(page_title="MVP AI Video Studio", page_icon="🎬", layout="wide")
st.title("🎬 MVP AI Video Studio")
st.caption("Create short videos from text prompts or images.")
st.info("Video generation requires a compatible Hugging Face Inference Provider, model access, and available quota or credits. Free generation is not guaranteed.")

with st.sidebar:
    st.header("Hugging Face access")
    token = st.text_input("Access token (hf_...)", type="password")
    st.caption("Create a token at huggingface.co/settings/tokens. Never share it.")

def generate(task, prompt, model, image=None):
    if not token:
        st.error("Enter your Hugging Face access token in the sidebar.")
        return
    if not prompt.strip():
        st.error("Enter a prompt first.")
        return
    try:
        client = InferenceClient(token=token.strip())
        with st.spinner("Generating video..."):
            if task == "image":
                result = client.image_to_video(image=image, prompt=prompt.strip(), model=model.strip())
            else:
                result = client.text_to_video(prompt=prompt.strip(), model=model.strip())
        if isinstance(result, (bytes, bytearray)):
            video_bytes = bytes(result)
        elif hasattr(result, "read"):
            video_bytes = result.read()
        else:
            st.error("Provider returned an unsupported video response.")
            return
        st.success("Video generated!")
        st.video(video_bytes)
        st.download_button("⬇️ Download MP4", video_bytes, "mvp-ai-video.mp4", "video/mp4")
    except Exception as e:
        st.error("Video generation failed.")
        st.code(str(e)[:1500])
        st.caption("Check model support, provider access, and your account quota or credits.")

tab1, tab2 = st.tabs(["🖼️ Image to Video", "✍️ Text to Video"])
with tab1:
    st.subheader("Turn an image into a video")
    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"])
    if uploaded:
        st.image(uploaded, use_container_width=True)
    p1 = st.text_area("Describe the movement", placeholder="A luxury sports car slowly drives forward, cinematic camera movement.")
    m1 = st.text_input("Model ID", "Lightricks/LTX-Video", key="image_model")
    if st.button("Generate Image Video", type="primary"):
        if uploaded is None:
            st.error("Upload an image first.")
        else:
            generate("image", p1, m1, uploaded.getvalue())
with tab2:
    st.subheader("Create a video from text")
    p2 = st.text_area("Describe your video", placeholder="A photorealistic luxury SUV driving on a mountain road at golden hour.")
    m2 = st.text_input("Model ID", "Lightricks/LTX-Video", key="text_model")
    if st.button("Generate Text Video", type="primary"):
        generate("text", p2, m2)

st.divider()
st.caption("MVP AI Video Studio · Provider availability and usage limits can change.")
