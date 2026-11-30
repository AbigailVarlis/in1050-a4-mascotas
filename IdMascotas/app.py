import os
import time

import gradio as gr
import torch
import torch.nn.functional as F
from transformers import pipeline
import spaces

DISPOSITIVO = "cuda" if os.getenv("SPACES_ZERO_GPU") else "cpu"

feature_extractor = pipeline(
    "image-feature-extraction",
    model="AvitoTech/DINO-v2-small-for-animal-identification",
    device=DISPOSITIVO,
)


def obtener_embedding(imagen):
    salida = feature_extractor(imagen)
    cls_vector = torch.tensor(salida[0][0], dtype=torch.float32)
    return F.normalize(cls_vector, dim=0)


def interpretar_semejanza(porcentaje):
    if porcentaje >= 80:
        return "Puede ser el mismo animal"
    if porcentaje >= 50:
        return "Existe similitud, pero te recomendamos comprobar con otra foto"
    return "Muy poca similitud, no creemos que sea el mismo"


@spaces.GPU
def comparar_imagenes(imagen_1, imagen_2):
    if imagen_1 is None or imagen_2 is None:
        return "Sube ambas imágenes para calcular la semejanza."

    inicio = time.perf_counter()
    emb_1 = obtener_embedding(imagen_1)
    emb_2 = obtener_embedding(imagen_2)
    similitud = F.cosine_similarity(emb_1.unsqueeze(0), emb_2.unsqueeze(0)).item()
    duracion = time.perf_counter() - inicio

    porcentaje = round(max(0.0, similitud) * 100, 2)
    mensaje = interpretar_semejanza(porcentaje)
    return f"{porcentaje:.2f}% — {mensaje}\nTiempo: {duracion:.2f} s"


demo = gr.Interface(
    fn=comparar_imagenes,
    inputs=[
        gr.Image(type="pil", label="Mascota buscada"),
        gr.Image(type="pil", label="Mascota encontrada (la que vieron)"),
    ],
    outputs=gr.Textbox(label="Resultado de semejanza"),
    title="Comparador de semejanza animal",
    description=(
        "Esta aplicación utiliza el modelo "
        "[AvitoTech/DINO-v2-small-for-animal-identification]"
        "(https://huggingface.co/AvitoTech/DINO-v2-small-for-animal-identification) "
        "para comparar dos fotos y estimar si se trata del mismo animal. "
        "El resultado es solo una referencia, no una confirmación de identidad: "
        "verifica con una persona antes de entregar un animal. No se guardan las imágenes."
    ),
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch(share=True)
    