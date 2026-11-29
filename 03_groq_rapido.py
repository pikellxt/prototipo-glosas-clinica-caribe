import os
import json
import time
import requests
from dotenv import load_dotenv
from openai import OpenAI
from google import genai
from google.genai import types

load_dotenv()
CLINICA_TOKEN = os.getenv("CLINICA_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

BASE_URL = "https://labs.proyectoasur.org/api/clinica"
HEADERS_CLINICA = {"Authorization": f"Bearer {CLINICA_TOKEN}"}

groq_client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Pool completo de modelos activos (rota automáticamente si uno agota cuota)
POOL_PEQUENO = ["qwen/qwen3.8-27b", "gemini-3.8-flash", "allam-2-7b", "gemini-2.5-pro"]
POOL_GRANDE = ["qwen/qwen3.8-27b", "gemini-2.5-pro", "gemini-3.8-flash"]
modelos_agotados = set()

with open("data/tarifas.json", "r", encoding="utf-8") as f:
    TARIFAS = json.load(f)["eps"]

with open("data/ocr_cache.json", "r", encoding="utf-8") as f:
    OCR_CACHE = json.load(f)

CACHE_RES_PATH = "data/resultados_cache.json"
resultados_cache = json.load(open(CACHE_RES_PATH, encoding="utf-8")) if os.path.exists(CACHE_RES_PATH) else {}

def verificar_tarifa(h: dict) -> bool:
    eps, proc, valor = h.get("eps"), str(h.get("procedimiento")), h.get("valor_cop")
    if eps in TARIFAS and proc in TARIFAS[eps]:
        return valor != TARIFAS[eps][proc]["valor_cop"]
    return True

def preparar_texto_compacto(texto: str) -> str:
    """Elimina evoluciones diarias repetitivas para ahorrar tokens sin perder datos clínicos."""
    lineas_utiles = []
    saltar = False
    for linea in texto.splitlines():
        l = linea.strip()
        if l.startswith("EVOLUCIÓN — DÍA"):
            saltar = True
            continue
        if l.startswith("RESPONSABLE DE LA ATENCIÓN"):
            saltar = False
        if not saltar and l:
            lineas_utiles.append(l)
    return "\n".join(lineas_utiles)[:2600]

def llamar_modelo_individual(prompt: str, modelo: str):
    if modelo.startswith("gemini"):
        if not gemini_client:
            raise RuntimeError("Sin GEMINI_API_KEY")
        resp = gemini_client.models.generate_content(
            model=modelo,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        data = json.loads(resp.text)
        t_in = resp.usage_metadata.prompt_token_count or 0
        t_out = resp.usage_metadata.candidates_token_count or 0
        return data, t_in, t_out
    else:
        resp = groq_client.chat.completions.create(
            model=modelo,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        data = json.loads(resp.choices[0].message.content)
        t_in = getattr(resp.usage, "prompt_tokens", 0) or 0
        t_out = getattr(resp.usage, "completion_tokens", 0) or 0
        return data, t_in, t_out

def consultar_con_rotacion(prompt: str, pool: list[str]):
    while True:
        for modelo in pool:
            if modelo in modelos_agotados:
                continue
            for intento in range(2):
                try:
                    data, t_in, t_out = llamar_modelo_individual(prompt, modelo)
                    return data, t_in, t_out, modelo
                except Exception as e:
                    err = str(e)
                    if "tokens per day" in err.lower() or "tpd" in err.lower() or "not_found" in err.lower():
                        print(f"   [Modelo {modelo} agotado por hoy]", flush=True)
                        modelos_agotados.add(modelo)
                        break
                    if "too large" in err.lower() or "413" in err:
                        break
                    time.sleep(3)
        print("   [Esperando 65s a que se renueve la ventana de 1 minuto...]", flush=True)
        time.sleep(65)

def guardar_cache():
    with open(CACHE_RES_PATH, "w", encoding="utf-8") as f:
        json.dump(resultados_cache, f, indent=2, ensure_ascii=False)

def procesar_todas():
    t0 = time.time()
    ya_hechas = len(resultados_cache)
    print(f"Continuando desde caché: {ya_hechas}/300 completadas | Faltan: {300 - ya_hechas}", flush=True)

    for hid in range(1, 301):
        hid_str = str(hid)
        if hid_str in resultados_cache:
            continue

        with open(f"data/historias/{hid}.json", "r", encoding="utf-8") as f:
            h = json.load(f)

        texto = OCR_CACHE.get(hid_str, "") if h.get("escaneada") else (h.get("texto") or "")

        if verificar_tarifa(h):
            resultados_cache[hid_str] = {
                "id": hid, "riesgo": "revisar", "causa": "tarifa_contrato",
                "confianza": 1.0, "modelo": "regla-tarifas-v1",
                "tokens_entrada": 0, "tokens_salida": 0, "detalle": "Tarifa difiere del contrato"
            }
            guardar_cache()
            print(f"[{hid}/300] Tarifa -> revisar (tarifa_contrato)", flush=True)
            continue

        if h.get("escaneada") and len(texto.strip()) < 100:
            resultados_cache[hid_str] = {
                "id": hid, "riesgo": "revisar", "causa": "falta_soporte",
                "confianza": 0.95, "modelo": "ocr-control-calidad",
                "tokens_entrada": 0, "tokens_salida": 0, "detalle": "OCR ilegible"
            }
            guardar_cache()
            print(f"[{hid}/300] OCR ilegible -> revisar", flush=True)
            continue

        prompt = f"""Eres auditor médico en Colombia. Analiza la historia y responde en formato json válido con estas claves exactas:
{{"riesgo": "bajo" o "revisar", "causa": "cie10_no_coincide" o "falta_soporte" o "tarifa_contrato" o null, "confianza": numero entre 0 y 1, "justificacion_breve": "texto"}}

Reglas:
- cie10_no_coincide: el código CIE-10 ({h.get('cie10_facturado')}) NO corresponde al diagnóstico o cuadro clínico.
- falta_soporte: faltan órdenes médicas o resultados de exámenes/imágenes mencionados o facturados (ej. pendiente, sin resultado, no se adjunta).
- tarifa_contrato: el procedimiento ({h.get('procedimiento')}) no corresponde a la atención.
- Si todo coincide y tiene soportes: riesgo="bajo", causa=null.

Datos: ID={hid}, Tipo={h.get('tipo')}, EPS={h.get('eps')}, CIE10={h.get('cie10_facturado')}, Proc={h.get('procedimiento')}, Valor={h.get('valor_cop')}
Historia:
{preparar_texto_compacto(texto)}"""

        res, t_in, t_out, mod_usado = consultar_con_rotacion(prompt, POOL_PEQUENO)

        conf = float(res.get("confianza", 0.9))
        if conf < 0.85:
            try:
                res_g, t_in_g, t_out_g, mod_g = consultar_con_rotacion(prompt, POOL_GRANDE)
                res = res_g
                t_in += t_in_g
                t_out += t_out_g
                mod_usado = f"{mod_usado}->{mod_g}"
                conf = float(res.get("confianza", conf))
            except Exception:
                pass

        riesgo = res.get("riesgo", "bajo")
        if riesgo not in ("bajo", "revisar"):
            riesgo = "revisar"
        causa = res.get("causa") if riesgo == "revisar" else None
        if riesgo == "revisar" and causa not in ("cie10_no_coincide", "falta_soporte", "tarifa_contrato"):
            causa = "falta_soporte"

        resultados_cache[hid_str] = {
            "id": hid, "riesgo": riesgo, "causa": causa,
            "confianza": round(conf, 3), "modelo": mod_usado,
            "tokens_entrada": int(t_in), "tokens_salida": int(t_out),
            "detalle": res.get("justificacion_breve", "")
        }
        guardar_cache()

        print(f"[{hid}/300] ({time.time()-t0:.1f}s) {mod_usado} -> {riesgo} ({causa}) conf={conf:.2f}", flush=True)

if __name__ == "__main__":
    procesar_todas()

    payload = []
    tot_in = tot_out = cnt_rev = cnt_grande = 0
    causas = {"cie10_no_coincide": 0, "falta_soporte": 0, "tarifa_contrato": 0}
    for hid in range(1, 301):
        it = resultados_cache[str(hid)]
        reg = {
            "id": it["id"], "riesgo": it["riesgo"], "confianza": it["confianza"],
            "modelo": it["modelo"], "tokens_entrada": it["tokens_entrada"], "tokens_salida": it["tokens_salida"]
        }
        if it["riesgo"] == "revisar":
            reg["causa"] = it["causa"]
            cnt_rev += 1
            causas[it["causa"]] += 1
        if "->" in it["modelo"]:
            cnt_grande += 1
        tot_in += it["tokens_entrada"]
        tot_out += it["tokens_salida"]
        payload.append(reg)

    with open("data/predicciones_300.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\n================ RESUMEN FINAL ================", flush=True)
    print(f"Revisar: {cnt_rev} ({cnt_rev/3:.1f}%) -> {causas}", flush=True)
    print(f"Bajo:    {300-cnt_rev} ({(300-cnt_rev)/3:.1f}%)", flush=True)
    print(f"Escaladas a modelo grande: {cnt_grande} ({cnt_grande/3:.1f}%)", flush=True)
    print(f"Tokens reales: entrada={tot_in:,} | salida={tot_out:,}", flush=True)

    if input("\n¿Enviar a POST /api/clinica/priorizacion ahora? (s/n): ").strip().lower() == "s":
        r = requests.post(f"{BASE_URL}/priorizacion", headers=HEADERS_CLINICA, json=payload, timeout=30)
        print("Status:", r.status_code)
        print(json.dumps(r.json(), indent=2, ensure_ascii=False))
        with open("data/respuesta_envio.json", "w", encoding="utf-8") as f:
            json.dump(r.json(), f, indent=2, ensure_ascii=False)