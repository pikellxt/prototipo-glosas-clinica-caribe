import os
import json
import time
from dotenv import load_dotenv
from rapidocr_onnxruntime import RapidOCR
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Literal, Optional

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Ejecutar OCR sobre las 60 imágenes y guardar caché
OCR_CACHE_PATH = "data/ocr_cache.json"
if os.path.exists(OCR_CACHE_PATH):
    with open(OCR_CACHE_PATH, "r", encoding="utf-8") as f:
        ocr_cache = json.load(f)
else:
    ocr_cache = {}

ocr_engine = RapidOCR()
imagenes = sorted(os.listdir("data/imagenes"))
print(f"Imágenes detectadas para OCR: {len(imagenes)}")

for img_file in imagenes:
    hid = img_file.replace(".png", "")
    if hid not in ocr_cache:
        res, _ = ocr_engine(f"data/imagenes/{img_file}")
        texto_extraido = "\n".join([linea[1] for linea in res]) if res else ""
        ocr_cache[hid] = texto_extraido
        print(f"OCR completado para historia {hid} ({len(texto_extraido)} chars)")

with open(OCR_CACHE_PATH, "w", encoding="utf-8") as f:
    json.dump(ocr_cache, f, indent=2, ensure_ascii=False)

# 2. Esquema estructurado para que Gemini responda JSON válido siempre
class ResultadoAuditoria(BaseModel):
    riesgo: Literal["bajo", "revisar"]
    causa: Optional[Literal["cie10_no_coincide", "falta_soporte", "tarifa_contrato"]] = None
    confianza: float = Field(ge=0.0, le=1.0)
    justificacion_breve: str

with open("data/tarifas.json", "r", encoding="utf-8") as f:
    TARIFAS = json.load(f)["eps"]

def verificar_tarifa(historia: dict) -> bool:
    """Retorna True si hay error de tarifa respecto al contrato de la EPS."""
    eps = historia.get("eps")
    proc = str(historia.get("procedimiento"))
    valor = historia.get("valor_cop")
    if eps in TARIFAS and proc in TARIFAS[eps]:
        valor_contrato = TARIFAS[eps][proc]["valor_cop"]
        return valor != valor_contrato
    return True  # EPS o procedimiento no contratado

def analizar_con_gemini(historia: dict, texto_clinico: str, modelo_id: str):
    prompt = f"""Eres un auditor médico experto en glosas hospitalarias en Colombia.
Analiza esta historia clínica antes de facturar y determina si tiene riesgo de glosa ('revisar') o no ('bajo').

REGLAS ESTRICTAS DE AUDITORÍA:
1. 'cie10_no_coincide': El código CIE-10 facturado ({historia.get('cie10_facturado')}) NO corresponde al diagnóstico clínico, síntomas o hallazgos descritos en la historia.
2. 'falta_soporte': Se mencionan procedimientos, exámenes, imágenes diagnósticas, laboratorios o cirugías que NO tienen orden médica o resultado adjunto/documentado en la historia (o dice 'pendiente', 'sin soporte', 'no se adjunta', etc.).
3. 'tarifa_contrato': El procedimiento o valor facturado no corresponde al servicio prestado.
4. Si el CIE-10 coincide con el cuadro clínico, los soportes están completos y no hay inconsistencias, clasifica como 'bajo' (causa: null).

DATOS DE FACTURACIÓN:
- ID: {historia.get('id')} | Tipo: {historia.get('tipo')} | EPS: {historia.get('eps')}
- CIE-10 facturado: {historia.get('cie10_facturado')}
- Procedimiento: {historia.get('procedimiento')} | Valor: {historia.get('valor_cop')} COP

TEXTO DE LA HISTORIA CLÍNICA:
{texto_clinico[:25000]}
"""
    resp = client.models.generate_content(
        model=modelo_id,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ResultadoAuditoria,
            temperature=0.1,
        ),
    )
    data = json.loads(resp.text)
    tok_in = resp.usage_metadata.prompt_token_count or 0
    tok_out = resp.usage_metadata.candidates_token_count or 0
    return data, tok_in, tok_out

# Prueba rápida sobre las primeras 5 historias
print("\n--- Probando flujo en las primeras 5 historias ---")
for hid in [1, 2, 3, 4, 5]:
    with open(f"data/historias/{hid}.json", "r", encoding="utf-8") as f:
        h = json.load(f)
    texto = ocr_cache.get(str(hid), "") if h.get("escaneada") else (h.get("texto") or "")
    
    if verificar_tarifa(h):
        print(f"ID {hid}: [REGLA TARIFA] -> revisar | causa: tarifa_contrato")
    else:
        res, t_in, t_out = analizar_con_gemini(h, texto, "gemini-3.8-flash")
        print(f"ID {hid}: [GEMINI FLASH] -> {res['riesgo']} | causa: {res['causa']} | conf: {res['confianza']} | tokens: {t_in}/{t_out} | {res['justificacion_breve']}")
        time.sleep(1)