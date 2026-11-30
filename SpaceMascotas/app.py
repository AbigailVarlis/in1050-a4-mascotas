import os

import gradio as gr
import torch
import torch.nn.functional as F
from transformers import pipeline
import spaces

#device = 0 if torch.cuda.is_available() else -1
DISPOSITIVO = "cuda" if os.getenv("SPACES_ZERO_GPU") else "cpu"

clasificador = pipeline("image-classification", model="google/mobilenet_v2_1.0_224", 
device=DISPOSITIVO)

@spaces.GPU
def obtener_embedding(imagen):
    salida = feature_extractor(imagen)
    cls_vector = torch.tensor(salida[0][0], dtype=torch.float32)
    return F.normalize(cls_vector, dim=0)


def interpretar_semejanza(porcentaje):
    if porcentaje >= 80:
        return "Puede ser el mismo animal"
    if porcentaje >= 50:
        return "existe similutud pero te recomendamos comprobar con otra foto"
    return "Muy poca similitud, no creemos que sea el mismo"


def comparar_imagenes(imagen_1, imagen_2):
    if imagen_1 is None or imagen_2 is None:
        return "Sube ambas imágenes para calcular la semejanza."

    emb_1 = obtener_embedding(imagen_1)
    emb_2 = obtener_embedding(imagen_2)

    similitud_coseno = F.cosine_similarity(emb_1.unsqueeze(0), emb_2.unsqueeze(0)).item()
    porcentaje = round(max(0.0, similitud_coseno) * 100, 2)
    mensaje = interpretar_semejanza(porcentaje)
    return f"{porcentaje:.2f}% — {mensaje}"


demo = gr.Interface(
    fn=comparar_imagenes,
    inputs=[
        gr.Image(type="pil", label="Primera imagen de animal"),
        gr.Image(type="pil", label="Segunda imagen de animal"),
    ],
    outputs=gr.Textbox(label="Resultado de semejanza"),
    title="Comparador de semejanza animal",
    description="Compara dos imágenes de animales usando AvitoTech/DINO-v2-small-for-animal-identification.",
    cache_examples=False
    )

if __name__ == "__main__":
    demo.launch() 