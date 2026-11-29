import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("CLINICA_TOKEN")
BASE_URL = "https://labs.proyectoasur.org/api/clinica"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

todas_historias = []

# Descargar las 3 páginas de 100 historias (300 en total)
for pagina in [1, 2, 3]:
    print(f"Descargando página {pagina} (tam=100)...")
    r = requests.get(f"{BASE_URL}/historias", headers=HEADERS, params={"pagina": pagina, "tam": 100}, timeout=30)
    r.raise_for_status()
    data = r.json()
    items = data if isinstance(data, list) else data.get("historias") or data.get("items") or data.get("data")
    todas_historias.extend(items)

with open("data/lista_historias.json", "w", encoding="utf-8") as f:
    json.dump(todas_historias, f, indent=2, ensure_ascii=False)

print(f"Total en lista: {len(todas_historias)}. Descargando detalles e imágenes faltantes...")

for idx, h in enumerate(todas_historias, 1):
    hid = h["id"]
    det_path = f"data/historias/{hid}.json"
    if not os.path.exists(det_path):
        r_det = requests.get(f"{BASE_URL}/historias/{hid}", headers=HEADERS, timeout=20)
        det = r_det.json()
        with open(det_path, "w", encoding="utf-8") as f:
            json.dump(det, f, indent=2, ensure_ascii=False)
    else:
        with open(det_path, "r", encoding="utf-8") as f:
            det = json.load(f)

    if det.get("escaneada"):
        img_path = f"data/imagenes/{hid}.png"
        if not os.path.exists(img_path):
            r_img = requests.get(f"{BASE_URL}/historias/{hid}/imagen", headers=HEADERS, timeout=20)
            if r_img.status_code == 200:
                with open(img_path, "wb") as f:
                    f.write(r_img.content)

    if idx % 50 == 0 or idx == len(todas_historias):
        print(f"Progreso: {idx}/{len(todas_historias)}")

print(f"¡Listo! Historias JSON: {len(os.listdir('data/historias'))} | Imágenes OCR: {len(os.listdir('data/imagenes'))}")