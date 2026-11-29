import os
import json
import time
import requests
from typing import Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

load_dotenv()
CLINICA_TOKEN = os.getenv("CLINICA_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
BASE_URL = "https://labs.proyectoasur.org/api/clinica"
HEADERS_CLINICA = {"Authorization": f"Bearer {CLINICA_TOKEN}"}

client = genai.Client(api_key=GEMINI_API_KEY)

# Modelos confirmados activos en tu cuenta
MODELO_PEQUENO = "gemini-3.1-flash-lite"
MODELO_GRANDE = "gemini-2.5-pro"

with open("data/tarifas.json", "r", encoding="utf-8") as f:
    TARIFAS = json.load(f)["eps"]

with open("data/ocr_cache.json", "r", encoding="utf-8") as f:
    OCR_CACHE = json.load(f)

CACHE_RES_PATH = "data/resultados_cache.json"
if os.path.exists(CACHE_RES_PATH):
    with open(CACHE_RES_PATH, "r", encoding="utf-8") as f:
        resultados_cache = json.load(f)
else:
    resultados_cache = {}

class ResultadoAuditoria(BaseModel):
    riesgo: Literal["bajo", "revisar"]
    causa: Optional[Literal["cie10_no_coincide", "falta_soporte", "tarifa_contrato"]] = None
    confianza: float = Field(ge=0.0, le=1.0)
    justificacion_breve: str

def verificar_tarifa(historia: dict) -> bool:
    eps = historia.get("eps")
    proc = str(historia.get("procedimiento"))
    valor = historia.get("valor_cop")
    if eps in TARIFAS and proc in TARIFAS[eps]:
        return valor != TARIFAS[eps][proc]["valor_cop"]
    return True

def guardar_cache():
    with open(CACHE_RES_PATH, "w", encoding="utf-8") as f:
        json.dump(resultados_cache, f, indent=2, ensure_ascii=False)

def llamar_gemini_seguro(prompt: str, modelo: str, max_reintentos: int = 6):
    espera = 3
    for intento in range(max_reintentos):
        try:
            resp = client.models.generate_content(
                model=modelo,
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
        except Exception as e:
            err = str(e)
            if any(code in err for code in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "500"]):
                print(f"   [Pausa {espera}s en {modelo} ({intento+1}/{max_reintentos}): {err[:90]}...]")
                time.sleep(espera)
                espera = min(espera * 1.5, 25)
            else:
                raise e
    raise RuntimeError(f"Sin respuesta de {modelo} tras {max_reintentos} intentos.")

def preparar_texto_relevante(texto: str) -> str:
    """Conserva secciones clínicas clave y cierre sin saturar cuota de tokens por minuto."""
    if len(texto) <= 6500:
        return texto
    return texto[:5500] + "\n...[EVOLUCIONES INTERMEDIAS OMITIDAS]...\n" + texto[-1000:]

def procesar_todas():
    pendientes = [hid for hid in range(1, 301) if str(hid) not in resultados_cache]
    print(f"Modelos -> Etapa 1: {MODELO_PEQUENO} | Etapa 2: {MODELO_GRANDE}")
    print(f"Procesadas: {300 - len(pendientes)} | Pendientes: {len(pendientes)}")

    for hid in pendientes:
        hid_str = str(hid)
        with open(f"data/historias/{hid}.json", "r", encoding="utf-8") as f:
            h = json.load(f)

        texto = OCR_CACHE.get(hid_str, "") if h.get("escaneada") else (h.get("texto") or "")

        # Capa 1: Regla determinística de tarifas
        if verificar_tarifa(h):
            resultados_cache[hid_str] = {
                "id": hid,
                "riesgo": "revisar",
                "causa": "tarifa_contrato",
                "confianza": 1.0,
                "modelo": "regla-tarifas-v1",
                "tokens_entrada": 0,
                "tokens_salida": 0,
                "detalle": "Valor facturado difiere del tarifario contractual de la EPS"
            }
            guardar_cache()
            print(f"[{hid}/300] Regla Tarifa -> revisar (tarifa_contrato)")
            continue

        # Control de calidad OCR
        if h.get("escaneada") and len(texto.strip()) < 100:
            resultados_cache[hid_str] = {
                "id": hid,
                "riesgo": "revisar",
                "causa": "falta_soporte",
                "confianza": 0.95,
                "modelo": "ocr-control-calidad",
                "tokens_entrada": 0,
                "tokens_salida": 0,
                "detalle": "Documento escaneado ilegible tras OCR"
            }
            guardar_cache()
            print(f"[{hid}/300] OCR ilegible -> revisar (falta_soporte)")
            continue

        texto_eval = preparar_texto_relevante(texto)

        prompt = f"""Eres un auditor médico experto en glosas hospitalarias en Colombia.
Evalúa esta historia clínica antes de facturar y determina si tiene riesgo de glosa ('revisar') o no ('bajo').

CRITERIOS ESTRICTOS:
1. 'cie10_no_coincide': El código CIE-10 facturado ({h.get('cie10_facturado')}) NO corresponde al diagnóstico principal, síntomas o hallazgos clínicos descritos en la historia.
2. 'falta_soporte': Se describen o facturan exámenes, imágenes, laboratorios, procedimientos o atenciones que NO tienen orden médica ni resultado documentado/adjunto en la historia (ej. dice pendiente, sin resultado, no se adjunta, o falta soporte obligatorio).
3. 'tarifa_contrato': El procedimiento facturado ({h.get('procedimiento')}) no coincide con la atención realizada en la historia.
4. Si el diagnóstico CIE-10 es coherente con la historia, los soportes están completos y el procedimiento corresponde, responde 'bajo' con causa null.

DATOS FACTURADOS:
- ID: {hid} | Tipo: {h.get('tipo')} | EPS: {h.get('eps')}
- CIE-10 facturado: {h.get('cie10_facturado')}
- Procedimiento facturado: {h.get('procedimiento')} | Valor: {h.get('valor_cop')} COP

TEXTO DE LA HISTORIA CLÍNICA:
{texto_eval}
"""
        # Capa 2: Modelo pequeño (Etapa 1)
        res, t_in, t_out = llamar_gemini_seguro(prompt, MODELO_PEQUENO)
        mod_usado = MODELO_PEQUENO

        # Capa 3: Modelo grande solo para casos dudosos (confianza < 0.85)
        if res["confianza"] < 0.85:
            try:
                res_pro, t_in_pro, t_out_pro = llamar_gemini_seguro(prompt, MODELO_GRANDE, max_reintentos=3)
                res = res_pro
                t_in += t_in_pro
                t_out += t_out_pro
                mod_usado = f"{MODELO_PEQUENO}->{MODELO_GRANDE}"
            except Exception:
                pass

        causa_final = res["causa"] if res["riesgo"] == "revisar" else None
        if res["riesgo"] == "revisar" and not causa_final:
            causa_final = "falta_soporte"

        resultados_cache[hid_str] = {
            "id": hid,
            "riesgo": res["riesgo"],
            "causa": causa_final,
            "confianza": round(float(res["confianza"]), 3),
            "modelo": mod_usado,
            "tokens_entrada": int(t_in),
            "tokens_salida": int(t_out),
            "detalle": res["justificacion_breve"]
        }
        guardar_cache()

        print(f"[{hid}/300] {mod_usado} -> {res['riesgo']} ({causa_final}) | conf={res['confianza']} | tok={t_in}/{t_out}")
        time.sleep(0.5)

def enviar_predicciones():
    payload = []
    tot_in, tot_out, cnt_revisar, cnt_pro = 0, 0, 0, 0
    conteo_causas = {"cie10_no_coincide": 0, "falta_soporte": 0, "tarifa_contrato": 0}

    for hid in range(1, 301):
        item = resultados_cache[str(hid)]
        registro = {
            "id": item["id"],
            "riesgo": item["riesgo"],
            "confianza": item["confianza"],
            "modelo": item["modelo"],
            "tokens_entrada": item["tokens_entrada"],
            "tokens_salida": item["tokens_salida"],
        }
        if item["riesgo"] == "revisar" and item["causa"]:
            registro["causa"] = item["causa"]
            cnt_revisar += 1
            conteo_causas[item["causa"]] = conteo_causas.get(item["causa"], 0) + 1
        if "pro" in item["modelo"]:
            cnt_pro += 1
        tot_in += item["tokens_entrada"]
        tot_out += item["tokens_salida"]
        payload.append(registro)

    with open("data/predicciones_300.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\n================ RESUMEN ANTES DE ENVIAR ================")
    print(f"Total historias clasificadas: {len(payload)}")
    print(f"Clasificadas como 'revisar': {cnt_revisar} ({cnt_revisar/300*100:.1f}%)")
    print(f"  - cie10_no_coincide:       {conteo_causas['cie10_no_coincide']}")
    print(f"  - falta_soporte:           {conteo_causas['falta_soporte']}")
    print(f"  - tarifa_contrato:         {conteo_causas['tarifa_contrato']}")
    print(f"Clasificadas como 'bajo':    {300 - cnt_revisar} ({(300-cnt_revisar)/300*100:.1f}%)")
    print(f"Escaladas a modelo grande:   {cnt_pro} ({cnt_pro/300*100:.1f}%)")
    print(f"Tokens reales totales:       entrada={tot_in:,} | salida={tot_out:,}")
    print("=========================================================")

    confirm = input("\n¿Deseas enviar estas 300 predicciones a POST /api/clinica/priorizacion? (s/n): ")
    if confirm.strip().lower() == "s":
        resp = requests.post(f"{BASE_URL}/priorizacion", headers=HEADERS_CLINICA, json=payload, timeout=30)
        print("Status HTTP:", resp.status_code)
        print("Respuesta servidor:\n", json.dumps(resp.json(), indent=2, ensure_ascii=False))
        with open("data/respuesta_envio.json", "w", encoding="utf-8") as f:
            json.dump(resp.json(), f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    procesar_todas()
    enviar_predicciones()