import gradio as gr
from huggingface_hub import InferenceClient
import tempfile
import os

TITLE = "MVP AI Video Studio"

def make_client(token):
    token = (token or "").strip()
    if not token:
        raise gr.Error("Add your Hugging Face access token first. It is used only for this request.")
    return InferenceClient(model=None, token=token)

def generate_image_video(image, prompt, token, model):
    if image is None:
        raise gr.Error("Upload an image first.")
    if not (prompt or "").strip():
        raise gr.Error("Describe the motion you want.")
    try:
        client = InferenceClient(token=(token or "").strip())
        result = client.image_to_video(
            image=image,
            prompt=prompt.strip(),
            model=(model or "").strip() or "Lightricks/LTX-Video",
        )
        path = tempfile.mktemp(suffix=".mp4")
        if isinstance(result, (bytes, bytearray)):
            with open(path, "wb") as f:
                f.write(result)
        else:
            result.save(path)
        return path, "Video generated. Download the MP4 below."
    except Exception as e:
        raise gr.Error("Generation failed: " + str(e)[:700])

def generate_text_video(prompt, token, model):
    if not (prompt or "").strip():
        raise gr.Error("Write a video prompt first.")
    try:
        client = InferenceClient(token=(token or "").strip())
        result = client.text_to_video(
            prompt=prompt.strip(),
            model=(model or "").strip() or "Lightricks/LTX-Video",
        )
        path = tempfile.mktemp(suffix=".mp4")
        if isinstance(result, (bytes, bytearray)):
            with open(path, "wb") as f:
                f.write(result)
        else:
            result.save(path)
        return path, "Video generated. Download the MP4 below."
    except Exception as e:
        raise gr.Error("Generation failed: " + str(e)[:700])

with gr.Blocks(title=TITLE, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🎬 MVP AI Video Studio\n"
        "Create short AI videos from an image or a text prompt.\n\n"
        "**Important:** This Space uses Hugging Face Inference Providers. "
        "Your account/model access and provider credits or free quota determine whether generation works. "
        "This app does not run a video model on the Space's free CPU."
    )
    with gr.Accordion("Hugging Face access token", open=True):
        token = gr.Textbox(
            label="HF access token (starts with hf_)",
            placeholder="Paste a token with permission to call Inference Providers",
            type="password",
        )
        gr.Markdown("Create/manage a token at https://huggingface.co/settings/tokens. Never share it with anyone.")
    with gr.Tab("🖼️ Image to Video"):
        image = gr.Image(type="pil", label="Upload an image")
        image_prompt = gr.Textbox(
            label="Motion prompt",
            placeholder="Example: The camera slowly moves forward as the sports car drives through a cinematic city at night.",
            lines=3,
        )
        image_model = gr.Textbox(
            label="Model ID",
            value="Lightricks/LTX-Video",
            info="The selected model must be available through your Inference Provider.",
        )
        image_button = gr.Button("Generate Image Video", variant="primary")
        image_output = gr.Video(label="Generated MP4")
        image_status = gr.Textbox(label="Status", interactive=False)
        image_button.click(
            generate_image_video,
            inputs=[image, image_prompt, token, image_model],
            outputs=[image_output, image_status],
        )
    with gr.Tab("✍️ Text to Video"):
        text_prompt = gr.Textbox(
            label="Describe your video",
            placeholder="A photorealistic luxury SUV driving along a mountain road at golden hour, cinematic camera movement, realistic lighting.",
            lines=5,
        )
        text_model = gr.Textbox(
            label="Model ID",
            value="Lightricks/LTX-Video",
            info="The selected model must support text-to-video through your Inference Provider.",
        )
        text_button = gr.Button("Generate Text Video", variant="primary")
        text_output = gr.Video(label="Generated MP4")
        text_status = gr.Textbox(label="Status", interactive=False)
        text_button.click(
            generate_text_video,
            inputs=[text_prompt, token, text_model],
            outputs=[text_output, text_status],
        )
    gr.Markdown(
        "---\n"
        "### Privacy & limits\n"
        "The token is entered into this app session and is not written to a file by this code. "
        "Generation is performed by the selected Hugging Face Inference Provider, not by this Space's CPU. "
        "Provider availability, supported tasks, speed, and charges/free quotas can change."
    )

if __name__ == "__main__":
    demo.queue().launch()
