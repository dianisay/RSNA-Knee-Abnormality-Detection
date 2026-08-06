# RSNA Knee - Guia Paso a Paso

Guia para correr el pipeline completo de la competencia RSNA Knee Abnormality Detection en Kaggle.
Escrita para que cualquier persona pueda seguirla sin conocimiento previo.

---

## Que es esto?

Un sistema que detecta 12 problemas de rodilla en resonancias magneticas (MRI).
Funciona en dos partes:

1. **Tu computadora** (con internet): genera las etiquetas de entrenamiento a partir de reportes medicos
2. **Kaggle** (sin internet): entrena el modelo de imagenes y genera predicciones

---

## Que necesitas antes de empezar

- Una cuenta de Kaggle: https://www.kaggle.com
- Python 3.10 o superior instalado en tu computadora
- Una cuenta de OpenAI (https://platform.openai.com) O Anthropic (https://console.anthropic.com) para las API keys (opcional, cuesta ~$10-30 USD)
- Aceptar las reglas de la competencia: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection

---

## PARTE 1: Preparar tu computadora (una sola vez)

### Paso 1.1 — Abrir PowerShell

Presiona la tecla Windows, escribe `PowerShell`, y abrelo.

### Paso 1.2 — Ir a la carpeta del proyecto

```powershell
cd C:\Users\droldan\Documents\diana-bioprinting-pipeline\rsna-knee
```

### Paso 1.3 — Instalar las dependencias

```powershell
pip install -r requirements.txt
```

Esto instala todas las librerias necesarias. Tarda unos minutos.

---

## PARTE 2: Descargar los datos de Kaggle

### Paso 2.1 — Instalar la herramienta de Kaggle

```powershell
pip install kaggle
```

### Paso 2.2 — Configurar tu API key de Kaggle

1. Ve a https://www.kaggle.com/settings
2. Busca la seccion "API" y haz click en "Create New Token"
3. Se descarga un archivo llamado `kaggle.json`
4. Muevelo a esta ubicacion:

```powershell
mkdir -Force "$env:USERPROFILE\.kaggle"
Move-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

### Paso 2.3 — Descargar SOLO el archivo train.csv (no necesitas las imagenes en tu PC)

```powershell
mkdir -Force C:\Users\droldan\Downloads\rsna-knee-data
kaggle competitions download -c rsna-knee-abnormality-detection -f train.csv -p C:\Users\droldan\Downloads\rsna-knee-data
```

Si te descarga un .zip, descomprimelo:

```powershell
Expand-Archive C:\Users\droldan\Downloads\rsna-knee-data\train.csv.zip -DestinationPath C:\Users\droldan\Downloads\rsna-knee-data -Force
```

Ahora deberias tener: `C:\Users\droldan\Downloads\rsna-knee-data\train.csv`

---

## PARTE 3: Generar etiquetas (esto se hace en TU computadora)

Hay dos formas de generar etiquetas. Puedes usar las dos juntas (mejor resultado) o solo la gratuita.

### Opcion A — Solo la gratuita (sin API key, sin costo)

Esto usa reglas de texto en 9 idiomas para leer los reportes medicos. No es tan preciso como el LLM, pero funciona bien.

```powershell
cd C:\Users\droldan\Documents\diana-bioprinting-pipeline\rsna-knee

python -m labels.rule_extractor --input C:\Users\droldan\Downloads\rsna-knee-data\train.csv --output C:\Users\droldan\Downloads\rsna-knee-data\labels_rules.parquet --validate
```

Si ves AUC scores por cada target al final, funciono correctamente.

Despues genera los folds (como se divide el dataset para entrenamiento):

```powershell
python -m labels.ensemble --rules C:\Users\droldan\Downloads\rsna-knee-data\labels_rules.parquet --llm C:\Users\droldan\Downloads\rsna-knee-data\labels_rules.parquet --train C:\Users\droldan\Downloads\rsna-knee-data\train.csv --output-labels C:\Users\droldan\Downloads\rsna-knee-data\labels_ensemble.parquet --output-folds C:\Users\droldan\Downloads\rsna-knee-data\folds.parquet
```

(Nota: en la opcion A, pasamos el mismo archivo de reglas como --llm y --rules. Funciona, solo no tendras el beneficio del LLM.)

Salta al Paso 4.


### Opcion B — Con LLM (mejor resultado, cuesta ~$10-30 USD)

#### Paso 3B.1 — Conseguir tu API key

**Si usas OpenAI:**
1. Ve a https://platform.openai.com/api-keys
2. Haz click en "Create new secret key"
3. Copia la key (empieza con `sk-proj-...`)
4. Necesitas agregar credito: https://platform.openai.com/settings/organization/billing

**Si usas Anthropic:**
1. Ve a https://console.anthropic.com/settings/keys
2. Haz click en "Create Key"
3. Copia la key (empieza con `sk-ant-...`)
4. Necesitas agregar credito en la seccion de Billing

#### Paso 3B.2 — Configurar la API key en PowerShell

**Para OpenAI:**
```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "sk-proj-TU-KEY-AQUI"
```

**Para Anthropic:**
```powershell
$env:LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "sk-ant-TU-KEY-AQUI"
```

IMPORTANTE: Reemplaza `TU-KEY-AQUI` con tu key real. Las comillas se quedan.

#### Paso 3B.3 — Correr el extractor LLM

```powershell
cd C:\Users\droldan\Documents\diana-bioprinting-pipeline\rsna-knee

python -m labels.llm_extractor --input C:\Users\droldan\Downloads\rsna-knee-data\train.csv --output C:\Users\droldan\Downloads\rsna-knee-data\labels_llm.parquet --validate
```

Esto tarda entre 30 minutos y 2 horas dependiendo del modelo y tu internet.
Veras una barra de progreso. Si se interrumpe, puedes volver a correrlo.

#### Paso 3B.4 — Correr tambien el extractor de reglas

```powershell
python -m labels.rule_extractor --input C:\Users\droldan\Downloads\rsna-knee-data\train.csv --output C:\Users\droldan\Downloads\rsna-knee-data\labels_rules.parquet --validate
```

#### Paso 3B.5 — Combinar las dos fuentes de etiquetas

```powershell
python -m labels.ensemble --llm C:\Users\droldan\Downloads\rsna-knee-data\labels_llm.parquet --rules C:\Users\droldan\Downloads\rsna-knee-data\labels_rules.parquet --train C:\Users\droldan\Downloads\rsna-knee-data\train.csv --output-labels C:\Users\drollan\Downloads\rsna-knee-data\labels_ensemble.parquet --output-folds C:\Users\droldan\Downloads\rsna-knee-data\folds.parquet
```

---

## PARTE 4: Subir las etiquetas a Kaggle como Dataset

Los archivos generados necesitan estar en Kaggle para que el notebook de competencia los use (porque el notebook no tiene internet).

### Paso 4.1 — Crear la carpeta del dataset

```powershell
mkdir -Force C:\Users\droldan\Downloads\rsna-knee-labels-dataset
```

### Paso 4.2 — Copiar los archivos generados

```powershell
Copy-Item C:\Users\droldan\Downloads\rsna-knee-data\labels_ensemble.parquet C:\Users\droldan\Downloads\rsna-knee-labels-dataset\
Copy-Item C:\Users\droldan\Downloads\rsna-knee-data\folds.parquet C:\Users\droldan\Downloads\rsna-knee-labels-dataset\
```

### Paso 4.3 — Crear el metadata del dataset

```powershell
@"
{
  "title": "RSNA Knee Pseudo Labels",
  "id": "TU-USUARIO-DE-KAGGLE/rsna-knee-pseudo-labels",
  "licenses": [{"name": "CC0-1.0"}]
}
"@ | Out-File -Encoding utf8 C:\Users\droldan\Downloads\rsna-knee-labels-dataset\dataset-metadata.json
```

IMPORTANTE: Reemplaza `TU-USUARIO-DE-KAGGLE` con tu nombre de usuario de Kaggle (ejemplo: `dianisay`).

### Paso 4.4 — Subir el dataset a Kaggle

```powershell
kaggle datasets create -p C:\Users\droldan\Downloads\rsna-knee-labels-dataset
```

Si ya lo subiste antes y quieres actualizarlo:

```powershell
kaggle datasets version -p C:\Users\droldan\Downloads\rsna-knee-labels-dataset -m "Updated labels"
```

---

## PARTE 5: Crear y enviar el notebook en Kaggle

### Paso 5.1 — Ir a Kaggle y crear un nuevo notebook

1. Ve a https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/code
2. Haz click en "New Notebook"

### Paso 5.2 — Agregar dependencias del notebook

En el panel derecho del notebook:

1. Haz click en "Add data" (o "Agregar datos")
2. Busca y agrega:
   - La competencia: `rsna-knee-abnormality-detection` (ya deberia estar)
   - Tu dataset de labels: `TU-USUARIO/rsna-knee-pseudo-labels`
   - El modelo DINOv2: busca `metaresearch/dinov2` y agrega la version PyTorch/small/1

### Paso 5.3 — Configurar el notebook

En el panel derecho:
- Accelerator: selecciona **GPU T4 x2** o **GPU P100**
- Internet: asegurate que diga **Off** (Kaggle lo fuerza de todas formas)

### Paso 5.4 — Copiar el codigo

Abre este archivo en tu computadora:
```
C:\Users\droldan\Documents\diana-bioprinting-pipeline\rsna-knee\notebook_template.py
```

Copia TODO el contenido y pegalo en una celda del notebook de Kaggle.

Tambien necesitas copiar el contenido de estos archivos en celdas ANTERIORES (una celda por archivo, en este orden):

1. `rsna-knee\labels\_common.py`
2. `rsna-knee\labels\rule_extractor.py`
3. `rsna-knee\labels\ensemble.py`
4. `rsna-knee\imaging\constants.py`
5. `rsna-knee\imaging\dicom_preprocessing.py`
6. `rsna-knee\imaging\encoder.py`
7. `rsna-knee\training\losses.py`
8. `rsna-knee\training\head.py`
9. `rsna-knee\training\trainer.py`
10. `rsna-knee\training\finetune.py`
11. `rsna-knee\ensemble\rank_ensemble.py`
12. `rsna-knee\notebook_template.py`

Alternativa mas facil: sube toda la carpeta `rsna-knee` como otro Kaggle Dataset y en el notebook agrega al inicio:

```python
import sys
sys.path.insert(0, "/kaggle/input/TU-USUARIO/rsna-knee-code")
```

### Paso 5.5 — Verificar las rutas en el notebook

El notebook busca automaticamente los archivos en las rutas de Kaggle. Pero verifica que las rutas de tus datasets coincidan. Busca estas lineas cerca del inicio del notebook y ajustalas si es necesario:

```python
# El notebook busca labels en estas rutas:
# /kaggle/input/rsna-knee-pseudo-labels/labels_ensemble.parquet
# /kaggle/input/rsna-knee-pseudo-labels/folds.parquet
# /kaggle/input/dinov2/pytorch/small/1/  (checkpoint DINOv2)
```

### Paso 5.6 — Para el track de eficiencia

Si quieres hacer un submission para el track de eficiencia (modelos rapidos), cambia esta linea en el notebook:

```python
TRACK: str = "EFFICIENCY"  # en vez de "MAIN"
```

### Paso 5.7 — Enviar

1. Haz click en "Save & Run All" (o "Guardar y Ejecutar Todo")
2. Espera a que termine (puede tardar hasta 9 horas)
3. Cuando termine, haz click en "Submit" a la derecha

---

## Resumen visual del flujo completo

```
TU COMPUTADORA                              KAGGLE
==============                              ======

train.csv (de Kaggle)
       |
       v
  rule_extractor.py -----> labels_rules.parquet
       |                          |
  llm_extractor.py  -----> labels_llm.parquet      (opcional, ~$10-30)
       |                          |
       v                          v
            ensemble.py
                |
                v
     labels_ensemble.parquet + folds.parquet
                |
                v
     Subir como Kaggle Dataset ------------>  /kaggle/input/rsna-knee-pseudo-labels/
                                                        |
                                                        v
                                              notebook_template.py
                                                        |
                                              1. Lee labels + DICOMs
                                              2. Codifica imagenes con DINOv2
                                              3. Entrena modelo (5-fold CV)
                                              4. (Opcional) Fine-tune DINOv2
                                              5. Genera predicciones
                                                        |
                                                        v
                                                 submission.csv
                                                        |
                                                        v
                                                   SUBMIT!
```

---

## Si algo falla

| Problema | Solucion |
|----------|----------|
| `pip` no se reconoce | Instala Python de https://www.python.org y asegurate de marcar "Add to PATH" |
| `kaggle` no se reconoce | Corre `pip install kaggle` |
| "OPENAI_API_KEY not set" | Corriste el LLM extractor sin configurar la key. Revisa el Paso 3B.2 |
| "Input file not found" | La ruta a train.csv esta mal. Verifica que el archivo exista en la ruta que diste |
| El notebook de Kaggle falla | Revisa que los datasets esten agregados correctamente (Paso 5.2) |
| "No module named labels" | Estas corriendo desde la carpeta equivocada. Haz `cd` a la carpeta rsna-knee primero |
| Se acaba el tiempo en Kaggle | Cambia `TRACK` a `"EFFICIENCY"` para que corra mas rapido |

---

## Archivos importantes y donde estan

| Archivo | Ubicacion | Para que es |
|---------|-----------|-------------|
| Todo el codigo | `C:\Users\droldan\Documents\diana-bioprinting-pipeline\rsna-knee\` | El proyecto completo |
| Esta guia | `C:\Users\droldan\Downloads\COMO_CORRER_RSNA_KNEE.md` | Lo que estas leyendo |
| train.csv | Lo descargas de Kaggle | Los datos de entrenamiento |
| labels_ensemble.parquet | Lo genera ensemble.py | Las etiquetas para entrenar |
| folds.parquet | Lo genera ensemble.py | Como dividir los datos para validacion |
| notebook_template.py | En rsna-knee\ | El codigo que se corre en Kaggle |
