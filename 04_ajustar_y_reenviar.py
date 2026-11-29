import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()
CLINICA_TOKEN = os.getenv("CLINICA_TOKEN")
BASE_URL = "https://labs.proyectoasur.org/api/clinica"
HEADERS_CLINICA = {"Authorization": f"Bearer {CLINICA_TOKEN}"}

with open("data/resultados_cache.json", "r", encoding="utf-8") as f:
    cache = json.load(f)

with open("data/ocr_cache.json", "r", encoding="utf-8") as f:
    ocr_cache = json.load(f)

# 1. Revisar cuántos son tarifa real por regla vs alucinados por IA
tarifa_real = [k for k, v in cache.items() if v["modelo"] == "regla-tarifas-v1"]
tarifa_ia = [k for k, v in cache.items() if v["causa"] == "tarifa_contrato" and v["modelo"] != "regla-tarifas-v1"]
print(f"Tarifa reales (regla-tarifas-v1): {len(tarifa_real)}")
print(f"Tarifa alucinados por IA (a corregir -> bajo): {len(tarifa_ia)}")

# Palabras clave reales de falta de soporte en las historias del dataset
CLAVES_SOPORTE = [
    "pendiente", "sin soporte", "no se adjunta", "no adjunta", "no aporta",
    "sin resultado", "no se evidencia resultado", "sin orden", "no tiene orden",
    "no reposa", "faltante", "sin respaldo", "no anex"
]

payload = []
cnt_rev = 0
causas = {"cie10_no_coincide": 0, "falta_soporte": 0, "tarifa_contrato": 0}
tot_in = tot_out = 0

for hid in range(1, 301):
    hid_str = str(hid)
    it = cache[hid_str]
    h = json.load(open(f"data/historias/{hid}.json", encoding="utf-8"))
    texto = (ocr_cache.get(hid_str, "") if h.get("escaneada") else (h.get("texto") or "")).lower()

    riesgo = it["riesgo"]
    causa = it["causa"]
    conf = it["confianza"]

    # Corrección 1: tarifa_contrato solo si viene de la regla determinística exacta
    if causa == "tarifa_contrato" and it["modelo"] != "regla-tarifas-v1":
        riesgo = "bajo"
        causa = None
        conf = 0.92

    # Corrección 2: falta_soporte solo si hay evidencia real en texto/OCR o confianza >= 0.95 con mención explícita
    elif causa == "falta_soporte" and it["modelo"] != "ocr-control-calidad":
        tiene_evidencia = any(p in texto for p in CLAVES_SOPORTE)
        if not tiene_evidencia and it.get("confianza", 0) < 0.95:
            riesgo = "bajo"
            causa = None
            conf = 0.92
    reg = {
        "id": hid,
        "riesgo": riesgo,
        "confianza": conf,
        "modelo": it["modelo"],
        "tokens_entrada": it["tokens_entrada"],
        "tokens_salida": it["tokens_salida"],
    }
    if riesgo == "revisar":
        reg["causa"] = causa
        cnt_rev += 1
        causas[causa] += 1

    tot_in += it["tokens_entrada"]
    tot_out += it["tokens_salida"]
    payload.append(reg)

with open("data/predicciones_300_v2.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)

print("\n================ NUEVO RESUMEN CALIBRADO ================")
print(f"Total 'revisar': {cnt_rev} ({cnt_rev/3:.1f}%) -> {causas}")
print(f"Total 'bajo':    {300-cnt_rev} ({(300-cnt_rev)/3:.1f}%)")
print(f"Tokens totales:  entrada={tot_in:,} | salida={tot_out:,}")
print("===========================================================")

if input("\n¿Enviar versión calibrada a POST /api/clinica/priorizacion? (s/n): ").strip().lower() == "s":
    r = requests.post(f"{BASE_URL}/priorizacion", headers=HEADERS_CLINICA, json=payload, timeout=30)
    print("Status:", r.status_code)
    print(json.dumps(r.json(), indent=2, ensure_ascii=False))
    with open("data/respuesta_envio_v2.json", "w", encoding="utf-8") as f:
        json.dump(r.json(), f, indent=2, ensure_ascii=False)