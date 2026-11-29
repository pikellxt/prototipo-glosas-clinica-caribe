import os
import json
import requests
from dotenv import load_dotenv

BASE_URL = "https://labs.proyectoasur.org/api/clinica"
os.makedirs("data/historias", exist_ok=True)
os.makedirs("data/imagenes", exist_ok=True)

# 1. Registrar equipo (SOLO SE HACE UNA VEZ)
if not os.path.exists(".env"):
    payload_equipo = {
        "nombre": "Arquitectos_CUC_Caribe",  # <-- Cambia el nombre si quieres
        "integrantes": ["Carlos Mario Ibarra Rebolledo"]  # <-- Agrega compañero si son 2
    }
    print("1. Registrando equipo en POST /api/clinica/equipos...")
    r_eq = requests.post(f"{BASE_URL}/equipos", json=payload_equipo, timeout=20)
    print("Status:", r_eq.status_code, "| Respuesta:", r_eq.text)
    if r_eq.status_code in (200, 201):
        eq_data = r_eq.json()
        token = eq_data.get("token") or eq_data.get("access_token")
        with open(".env", "w", encoding="utf-8") as f:
            f.write(f"CLINICA_TOKEN={token}\n")
        with open("data/equipo.json", "w", encoding="utf-8") as f:
            json.dump(eq_data, f, indent=2, ensure_ascii=False)
        print("Token guardado exitosamente en .env")
    else:
        print("Error registrando equipo. Revisa el mensaje.")
        exit(1)

load_dotenv()
TOKEN = os.getenv("CLINICA_TOKEN")
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

# 2. Descargar tarifas
print("\n2. Descargando tarifas...")
r_tar = requests.get(f"{BASE_URL}/tarifas", headers=HEADERS, timeout=20)
r_tar.raise_for_status()
with open("data/tarifas.json", "w", encoding="utf-8") as f:
    json.dump(r_tar.json(), f, indent=2, ensure_ascii=False)
print("Tarifas guardadas en data/tarifas.json")

# 3. Listar y descargar detalle + imágenes de las 300 historias
print("\n3. Descargando lista de historias...")
r_list = requests.get(f"{BASE_URL}/historias", headers=HEADERS, timeout=30)
r_list.raise_for_status()
lista = r_list.json()
items = lista if isinstance(lista, list) else lista.get("historias") or lista.get("items") or lista.get("data")
with open("data/lista_historias.json", "w", encoding="utf-8") as f:
    json.dump(items, f, indent=2, ensure_ascii=False)

print(f"Total historias: {len(items)}. Descargando detalles e imágenes...")
for idx, h in enumerate(items, 1):
    hid = h.get("id") or h.get("historia_id")
    det_path = f"data/historias/{hid}.json"
    if not os.path.exists(det_path):
        r_det = requests.get(f"{BASE_URL}/historias/{hid}", headers=HEADERS, timeout=20)
        det = r_det.json()
        with open(det_path, "w", encoding="utf-8") as f:
            json.dump(det, f, indent=2, ensure_ascii=False)
    else:
        with open(det_path, "r", encoding="utf-8") as f:
            det = json.load(f)

    # Intentar descargar imagen si el endpoint /imagen devuelve 200
    img_path = f"data/imagenes/{hid}.png"
    if not os.path.exists(img_path):
        r_img = requests.get(f"{BASE_URL}/historias/{hid}/imagen", headers=HEADERS, timeout=20)
        if r_img.status_code == 200 and len(r_img.content) > 100:
            with open(img_path, "wb") as f:
                f.write(r_img.content)

    if idx % 50 == 0 or idx == len(items):
        print(f"Progreso: {idx}/{len(items)}")

print("¡Descarga completa!")