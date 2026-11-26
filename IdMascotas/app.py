import gradio as gr
import torch
import torch.nn.functional as F
from transformers import pipeline

device = 0 if torch.cuda.is_available() else -1

feature_extractor = pipeline(
    task="image-feature-extraction",
    model="AvitoTech/DINO-v2-small-for-animal-identification",
    device=device,
)


def obtener_embedding(imagen):
    salida = feature_extractor(imagen)
    cls_vector = torch.tensor(salida[0][0], dtype=torch.float32)
    return F.normalize(cls_vector, dim=0)


def interpretar_semejanza(porcentaje):
    if porcentaje > 90:
        return "Alta semejanza: probablemente sea el mismo animal."
    if porcentaje > 80:
        return "Semejanza intermedia: podría ser el mismo animal o una pose/iluminación distinta."
    return "Baja semejanza: probablemente sea otro animal."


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
)

if __name__ == "__main__":
    demo.launch()