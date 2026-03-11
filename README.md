# Robot Arm RL

> Entrenamiento de un brazo robótico planar de 2 articulaciones mediante **Proximal Policy Optimization (PPO)** implementado desde cero con PyTorch y Gymnasium.

**Resultado:** 98 % de tasa de éxito en 100 episodios de evaluación · ~10 min de entrenamiento en GPU

---

## Índice

1. [Descripción del proyecto](#descripción-del-proyecto)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Instalación](#instalación)
4. [Uso](#uso)
5. [El entorno](#el-entorno)
6. [Algoritmo PPO](#algoritmo-ppo)
7. [Red neuronal](#red-neuronal)
8. [Configuración](#configuración)
9. [Resultados](#resultados)

---

## Descripción del proyecto

Sistema completo de aprendizaje por refuerzo que entrena un agente para controlar un **brazo robótico planar de 2 articulaciones (2-DOF)**. El agente aprende a mover el extremo del brazo (*end-effector*) hasta posiciones objetivo generadas aleatoriamente dentro del espacio de trabajo.

- **Simulación**: entorno 2D personalizado y compatible con la API Gymnasium
- **Algoritmo**: PPO con GAE, normalización de observaciones online y *entropy annealing*
- **Implementación**: PyTorch puro, sin librerías RL externas (sin Stable-Baselines3 ni RLlib)
- **Hardware**: CPU o GPU con CUDA

---

## Estructura del proyecto

```
robot_arm_rl/
│
├── config/
│   └── config.py           # Fuente única de verdad para todos los hiperparámetros
│
├── env/
│   └── robot_arm_env.py    # Entorno Gymnasium: cinemática, recompensa, rendering
│
├── agent/
│   ├── policy_network.py   # Red neuronal Actor-Crítico (PyTorch)
│   └── rl_agent.py         # PPO: buffer de rollout, GAE, RunningMeanStd
│
├── training/
│   └── train.py            # Bucle de entrenamiento, logging y checkpointing
│
├── evaluation/
│   └── evaluate.py         # Evaluación determinista y métricas agregadas
│
├── utils/
│   ├── visualization.py    # Curvas de entrenamiento y trayectorias
│   └── demo_visual.py      # Demo visual con interfaz oscura y estadísticas en tiempo real
│
├── models/                 # Checkpoints guardados (.pt)
├── logs/                   # Métricas de entrenamiento (.csv)
├── plots/                  # Gráficas generadas (.png)
└── main.py                 # CLI unificado: train | eval | demo | plot
```

| Módulo | Responsabilidad |
|---|---|
| `config/config.py` | Hiperparámetros centralizados. Sin valores hardcodeados en otros módulos. |
| `env/robot_arm_env.py` | Cinemática directa, función de recompensa, espacio de estados/acciones, rendering con Matplotlib. |
| `agent/policy_network.py` | Red Actor-Crítico con cabezas separadas para política Gaussiana y valor escalar. |
| `agent/rl_agent.py` | Buffer de rollout, estimación GAE, normalización `RunningMeanStd`, loop de actualización PPO. |
| `training/train.py` | Loop principal: recolecta transiciones, lanza actualizaciones, guarda checkpoints. |
| `evaluation/evaluate.py` | Carga checkpoint, ejecuta episodios deterministas, calcula y muestra métricas. |
| `utils/visualization.py` | Curvas de recompensa/éxito/pérdidas/entropía y trayectorias del brazo. |
| `utils/demo_visual.py` | Visualización interactiva con tema oscuro, panel de estadísticas y trayectoria del end-effector. |
| `main.py` | CLI con subcomandos `train`, `eval`, `demo`, `plot`. |

---

## Instalación

**Requisitos:** Python 3.10+ · GPU NVIDIA con CUDA (opcional, recomendado)

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd robot_arm_rl

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# 3. Instalar dependencias
pip install torch gymnasium numpy matplotlib
```

> **Nota (Linux + Wayland):** el proyecto detecta Wayland automáticamente y configura el backend de Matplotlib. Si el rendering falla, exporta `export QT_QPA_PLATFORM=wayland` antes de ejecutar.

---

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto con el entorno virtual activo.

### Entrenar desde cero

```bash
python main.py train
python main.py train --timesteps 500000   # pasos personalizados
python main.py train --seed 42            # semilla reproducible
python main.py train --render             # renderizar durante entrenamiento (lento)
```

### Reanudar entrenamiento / fine-tuning

```bash
python main.py train --resume models/ppo_checkpoint_400000.pt --timesteps 300000
```

Carga pesos, optimizador y estadísticas de normalización del checkpoint, y continúa entrenando con learning rate reducido (≤ 1×10⁻⁴) para no desestabilizar una política ya convergida.

### Evaluar un modelo

```bash
python main.py eval --model models/ppo_final.pt --episodes 100
python main.py eval --model models/ppo_final.pt --episodes 50 --seed 42
python main.py eval --model models/ppo_final.pt --no-plots
```

Muestra por episodio: recompensa, distancia final y pasos. Al finalizar imprime métricas agregadas (tasa de éxito, recompensa media, distancia media, pasos medios hasta el objetivo).

### Demo visual

```bash
python main.py demo --model models/ppo_final.pt
python main.py demo --model models/ppo_final.pt --episodes 5 --speed 1.0
```

Renderiza el brazo en tiempo real con tema oscuro, panel lateral de estadísticas, trail del end-effector y overlay de éxito/timeout.

### Generar gráficas de entrenamiento

```bash
python main.py plot
python main.py plot --log logs/training_log.csv
```

Genera `plots/training_curves.png` con 4 subgráficas: recompensa por episodio, tasa de éxito, pérdidas (política + valor) y entropía.

---

## El entorno

### Geometría

```
Base (0,0) ──L₁=1.0 m──● articulación 2 ──L₂=0.8 m──◆ end-effector
              θ₁                θ₂                         ↑ objetivo
```

- Alcance máximo: 1.8 m · Alcance mínimo útil: 0.25 m
- Objetivos muestreados uniformemente en coordenadas polares dentro del espacio de trabajo alcanzable

### Cinemática directa

```
x_ee = L₁·cos(θ₁) + L₂·cos(θ₁ + θ₂)
y_ee = L₁·sin(θ₁) + L₂·sin(θ₁ + θ₂)
```

### Vector de estado (10 dimensiones)

| Dimensiones | Contenido | Motivo |
|---|---|---|
| 0–1 | `cos(θ₁), sin(θ₁)` | Codificación circular → sin discontinuidad en ±π |
| 2–3 | `cos(θ₂), sin(θ₂)` | Ídem para articulación 2 |
| 4–5 | `ω₁ / Δθ_max, ω₂ / Δθ_max` | Velocidades angulares normalizadas |
| 6–7 | `ee_x / R, ee_y / R` | Posición del end-effector (R = 1.8 m) |
| 8–9 | `tgt_x / R, tgt_y / R` | Posición del objetivo |

### Espacio de acciones (2D continuo)

```
a = [Δθ₁, Δθ₂]    con    Δθ ∈ [−0.5, 0.5] rad/paso
```

### Función de recompensa

```python
reward = -distancia / alcance_max    # señal densa: siempre negativa
       - 0.01                        # penalización temporal (incentiva eficiencia)
       + 50.0                        # bonus de éxito (si distancia < 0.1 m)
```

El término de progreso (`prev_dist − dist`) fue eliminado deliberadamente: puede ser explotado mediante oscilación sin alcanzar nunca el objetivo.

### Terminación del episodio

| Condición | Tipo |
|---|---|
| Distancia end-effector → objetivo < 0.1 m | Éxito (`terminated`) |
| 300 pasos sin alcanzar el objetivo | Timeout (`truncated`) |

---

## Algoritmo PPO

### Flujo de entrenamiento

```
Por cada iteración (buffer de 8 192 pasos):
  1. Recolectar transiciones
       select_action(s) → a, log_π, V(s)
       env.step(a) → s', r, done
       RunningMeanStd.update(s')

  2. Calcular retornos y ventajas (GAE)
       δₜ = rₜ + γ·V(sₜ₊₁)·(1−dₜ) − V(sₜ)
       Aₜ = δₜ + γ·λ·(1−dₜ)·Aₜ₊₁
       Normalizar ventajas (μ=0, σ=1)

  3. Actualizar política (10 épocas, mini-batches de 256)
       L = L_clip − 0.5·L_value + entropy_coef·H(π)
       ratio = exp(log_π_new − log_π_old)
       L_clip = −min(ratio·A, clip(ratio, 1±0.2)·A)
       Gradient clipping: ‖∇‖ ≤ 0.5

  4. Entropy annealing
       entropy_coef: 0.01 → 0.001 (lineal en 2M pasos)

  5. Checkpoint cada 200 000 pasos
```

### Normalización de observaciones (RunningMeanStd)

Estimador online de Welford que mantiene media y varianza de todas las observaciones. Se aplica antes de cada pasada por la red:

```
obs_norm = clip((obs − μ) / √(σ² + 1×10⁻⁸), −10, 10)
```

El estado del normalizador se guarda en el checkpoint y se restaura automáticamente en evaluación.

### Por qué entropy annealing

Con `entropy_coef` fijo, el optimizador puede maximizar la pérdida total aumentando entropía una vez que la política ha convergido, provocando una regresión del rendimiento. Decaer linealmente el coeficiente permite alta exploración al inicio y convergencia precisa al final.

---

## Red neuronal

### Arquitectura Actor-Crítico compartida

```
Entrada: s [10 dims]
         │
    Linear(10 → 256) + Tanh
         │
    Linear(256 → 256) + Tanh
         │
    ┌────┴────┐
    │         │
  Actor     Crítico
    │         │
Linear     Linear
(256 → 2)  (256 → 1)
    │         │
   μ(s)     V(s)
    +
  log_σ  ← parámetro aprendible, acotado a [−3.0, 0.5]

π(a|s) = 𝒩(μ(s), diag(σ²))
```

| Componente | Detalle |
|---|---|
| Activación | Tanh (acota activaciones, mejora estabilidad numérica) |
| `log_std` | Parámetro independiente del estado; σ ∈ [0.05, 1.65] rad |
| Inicialización | Ortogonal; cabeza actor con ganancia 0.01 (política inicial casi uniforme) |
| Optimizador | Adam, lr = 3×10⁻⁴ |

---

## Configuración

Todos los parámetros se definen en `config/config.py`. Ningún otro módulo contiene valores *hardcodeados*.

### `ENV_CONFIG`

| Parámetro | Valor | Descripción |
|---|---|---|
| `link_lengths` | `[1.0, 0.8]` | Longitud de los eslabones (m) |
| `max_angle_delta` | `0.5` | Máximo Δθ por paso (rad) |
| `max_steps` | `300` | Pasos máximos por episodio |
| `target_threshold` | `0.1` | Radio de éxito (m) |
| `success_bonus` | `50.0` | Recompensa al alcanzar el objetivo |
| `time_penalty` | `0.01` | Penalización por paso |

### `NETWORK_CONFIG`

| Parámetro | Valor |
|---|---|
| `state_dim` | `10` |
| `action_dim` | `2` |
| `hidden_dims` | `[256, 256]` |
| `log_std_init` | `-0.5` (σ₀ ≈ 0.6 rad) |
| `log_std_min / max` | `-3.0 / 0.5` |
| `obs_normalize` | `True` |

### `PPO_CONFIG`

| Parámetro | Valor |
|---|---|
| `learning_rate` | `3×10⁻⁴` |
| `gamma` | `0.99` |
| `gae_lambda` | `0.95` |
| `clip_epsilon` | `0.2` |
| `value_coef` | `0.5` |
| `entropy_coef / entropy_coef_end` | `0.01 → 0.001` |
| `ppo_epochs` | `10` |
| `batch_size` | `256` |
| `buffer_size` | `8 192` |
| `max_grad_norm` | `0.5` |

### `TRAINING_CONFIG`

| Parámetro | Valor |
|---|---|
| `total_timesteps` | `2 000 000` |
| `save_interval` | `200 000` pasos |
| `log_interval` | `8 192` pasos |

---

## Resultados

### Métricas finales (100 episodios de evaluación)

| Métrica | Valor |
|---|---|
| **Tasa de éxito** | **98 %** |
| Recompensa media | +23.61 ± 35.17 |
| Distancia media al objetivo | 0.077 ± 0.064 m |
| Pasos medios hasta el éxito | 55.7 / 300 |
| Tiempo de entrenamiento | ~10 min (GPU) |

### Evolución durante el desarrollo

| Versión | Cambio principal | Tasa de éxito |
|---|---|---|
| v1 | Config por defecto, `max_angle_delta=0.05` rad | ~20 % |
| v2 | `max_angle_delta=0.5` + recompensa simplificada + normalización | ~90 % |
| v2 + fine-tuning | Entropy annealing + reanudación desde 400 k pasos | **98 %** |

### Archivos generados

| Archivo | Descripción |
|---|---|
| `models/ppo_final.pt` | Modelo final |
| `models/ppo_checkpoint_*.pt` | Checkpoints intermedios (cada 200 k pasos) |
| `logs/training_log.csv` | Métricas por iteración: reward, success, losses, entropy |
| `plots/training_curves.png` | Curvas de entrenamiento (4 paneles) |
| `plots/evaluation_results.png` | Distribución de recompensas y distancias |
| `plots/example_trajectory.png` | Trayectoria del primer episodio de evaluación |
