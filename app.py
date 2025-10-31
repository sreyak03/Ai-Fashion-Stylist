# ------------------ app.py ------------------
import streamlit as st
from diffusers import StableDiffusionPipeline
import torch
import os


st.set_page_config(page_title="AI Fashion Stylist", layout="wide")
st.title("👗 AI Fashion Stylist (Offline)")


st.write("Describe the outfit you want, and the AI will generate an image.")


prompt = st.text_input("Enter outfit description:", "casual summer outfit with denim jacket")
if st.button("Generate Outfit"):
if prompt.strip() == "":
st.warning("Please enter a description.")
else:
with st.spinner("Generating your outfit image..."):
# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
"runwayml/stable-diffusion-v1-5",
torch_dtype=torch.float16 if device=='cuda' else torch.float32
).to(device)


# Generate image
image = pipe(prompt).images[0]


# Display image
st.image(image, caption="Generated Outfit", use_column_width=True)


# Save image locally
output_dir = "assets"
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.join(output_dir, "outfit.png")
image.save(save_path)
st.success(f"Outfit saved to {save_path}")
