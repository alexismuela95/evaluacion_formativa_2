# Deteccion de Anomalias y Valores Atipicos (LOF e Isolation Forest)

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2F4A43">
  <img alt="ML No Supervisado: Anomalias" src="https://img.shields.io/badge/ML-detecci%C3%B3n%20de%20anomal%C3%ADas-5A5650">
  <img alt="Pruebas: pytest" src="https://img.shields.io/badge/pruebas-pytest-007A5A">
  <img alt="Licencia: GPL-3.0" src="https://img.shields.io/badge/licencia-GPL--3.0-5A5650">
</p>

Implementacion y comparativa de metodos no supervisados para deteccion de valores atipicos (*outliers*) en series numericas y control de calidad de datos: **Local Outlier Factor (LOF)** basado en densidad local y **Isolation Forest** basado en particiones aleatorias.

## Aplicacion en ingenieria de datos

La identificacion automatica de lecturas anomalas es un paso critico previo a cualquier analisis o entrenamiento de modelos, tanto en limpieza de datasets tabulares como en validacion de telemetria de sensores.

## Estructura del repositorio

```text
evaluacion_formativa_2/
├── outliers.ipynb            # Notebook explicativo paso a paso con LOF
├── src/
│   └── anomaly_detector.py   # Modulo reproducible LOF vs Isolation Forest
├── tests/
│   └── test_anomaly_detector.py
└── requirements.txt
```

## Como usarlo

```bash
git clone https://github.com/alexismuela95/evaluacion_formativa_2.git
cd evaluacion_formativa_2
pip install -r requirements.txt
python -m src.anomaly_detector --neighbors 20 --contamination 0.05
```

Ejecutar pruebas unitarias:

```bash
python -m pytest -v
```
