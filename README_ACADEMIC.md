# Robot Arm RL — Documentación Técnica Académica

> Análisis detallado del sistema de aprendizaje por refuerzo para control de brazo robótico planar. Este documento explica el proyecto componente a componente, incluyendo fundamentos teóricos, decisiones de diseño y su implementación concreta en el código.

---

## Índice

1. [Visión general del sistema](#1-visión-general-del-sistema)
2. [Fundamentos de aprendizaje por refuerzo](#2-fundamentos-de-aprendizaje-por-refuerzo)
3. [El entorno simulado](#3-el-entorno-simulado)
4. [Algoritmo PPO — Fundamento teórico e implementación](#4-algoritmo-ppo--fundamento-teórico-e-implementación)
5. [La red neuronal Actor-Crítico](#5-la-red-neuronal-actor-crítico)
6. [Sistema de normalización de observaciones](#6-sistema-de-normalización-de-observaciones)
7. [Generalized Advantage Estimation (GAE)](#7-generalized-advantage-estimation-gae)
8. [Entropy annealing](#8-entropy-annealing)
9. [Pipeline de entrenamiento](#9-pipeline-de-entrenamiento)
10. [Pipeline de evaluación](#10-pipeline-de-evaluación)
11. [Sistema de configuración](#11-sistema-de-configuración)
12. [Visualización y demo interactiva](#12-visualización-y-demo-interactiva)
13. [Decisiones de diseño críticas](#13-decisiones-de-diseño-críticas)
14. [Resultados y análisis](#14-resultados-y-análisis)
15. [Stack tecnológico](#15-stack-tecnológico)

---

## 1. Visión general del sistema

Este proyecto implementa un sistema completo de *Deep Reinforcement Learning* (DRL) para resolver el problema de **control de un brazo robótico planar de 2 grados de libertad (2-DOF)**. El objetivo: dado un brazo articulado en una simulación 2D, aprender a mover su extremo (*end-effector*) hasta posiciones objetivo arbitrarias dentro del espacio de trabajo.

### ¿Qué hace exactamente el sistema?

1. **Simula** un brazo robótico con física simplificada (cinemática directa, sin dinámica de inercia)
2. **Entrena** un agente de RL mediante el algoritmo PPO durante 2 millones de pasos de interacción
3. **Evalúa** el modelo entrenado en episodios deterministas y computa métricas de rendimiento
4. **Visualiza** el comportamiento del agente en tiempo real con una interfaz gráfica

### Resultado obtenido

| Métrica | Valor |
|---|---|
| Tasa de éxito (100 episodios) | **98 %** |
| Distancia media final al objetivo | 0.077 m |
| Pasos medios hasta el éxito | 55.7 de 300 posibles |
| Tiempo de entrenamiento | ~10 minutos (GPU) |

### Mapa de dependencias entre módulos

```
config/config.py
     │
     ├──► env/robot_arm_env.py ◄──────────────────────┐
     │         │                                       │
     │         ▼                                       │
     ├──► agent/policy_network.py                      │
     │         │                                       │
     ├──► agent/rl_agent.py ──► (usa policy_network)   │
     │         │                                       │
     ├──► training/train.py ──► (usa env + rl_agent) ──┘
     │         │
     ├──► evaluation/evaluate.py ──► (usa env + rl_agent)
     │         │
     └──► utils/visualization.py + demo_visual.py
               │
               ▼
          main.py (CLI: train | eval | demo | plot)
```

---

## 2. Fundamentos de aprendizaje por refuerzo

### El problema de RL: MDP

Un problema de RL se formaliza como un **Proceso de Decisión de Markov (MDP)**, definido por la tupla `(S, A, P, R, γ)`:

| Símbolo | Significado | En este proyecto |
|---|---|---|
| `S` | Espacio de estados | Vector de 10 dimensiones (ángulos, velocidades, posiciones) |
| `A` | Espacio de acciones | Vector 2D continuo (Δθ₁, Δθ₂) |
| `P(s'|s,a)` | Dinámica del entorno | Cinemática directa determinista |
| `R(s,a)` | Función de recompensa | Señal densa + bonus de éxito |
| `γ` | Factor de descuento | 0.99 |

### El objetivo del agente

Encontrar una política `π(a|s)` que maximice la **recompensa acumulada esperada descontada**:

```
J(π) = E[Σₜ γᵗ · r(sₜ, aₜ)]
```

La política es **estocástica**: para un estado `s`, devuelve una **distribución de probabilidad sobre acciones**, no una acción determinista. Esto permite exploración durante el entrenamiento.

---

## 3. El entorno simulado

**Archivo:** `env/robot_arm_env.py` (263 líneas)

El entorno implementa la API estándar de Gymnasium (`reset()`, `step()`, `render()`, `close()`), lo que lo hace compatible con cualquier agente que use esta interfaz.

### 3.1 Física del brazo: cinemática directa

El brazo tiene **2 eslabones rígidos** y **2 articulaciones rotacionales**:

```
                         ● Articulación 2
                        /
              θ₁   L₁  /  θ₂   L₂
Base (0,0) ────────────          ──────── ◆ End-effector
```

La posición del end-effector se calcula mediante **cinemática directa** (Forward Kinematics, FK):

```python
# Ángulos acumulativos: θ₂ es relativo a θ₁
joint2_x = L₁ · cos(θ₁)
joint2_y = L₁ · sin(θ₁)

ee_x = joint2_x + L₂ · cos(θ₁ + θ₂)
ee_y = joint2_y + L₂ · sin(θ₁ + θ₂)
```

**No hay dinámica de inercia ni fricción**: es un modelo cinemático puro. Las acciones son **velocidades angulares** (Δθ), no pares de fuerza. Esto simplifica el problema y lo hace tratable para un primer sistema de RL.

### 3.2 Observación del estado (10 dimensiones)

El agente no observa los ángulos θ directamente, sino su **codificación circular**:

```python
obs = [
    cos(θ₁), sin(θ₁),       # Articulación 1 — representación en S¹
    cos(θ₂), sin(θ₂),       # Articulación 2
    ω₁ / Δθ_max,            # Velocidad angular 1 normalizada
    ω₂ / Δθ_max,            # Velocidad angular 2 normalizada
    ee_x / R,               # Posición x del end-effector (R = alcance máximo)
    ee_y / R,               # Posición y del end-effector
    tgt_x / R,              # Posición x del objetivo
    tgt_y / R               # Posición y del objetivo
]
```

**¿Por qué codificación circular `(cos θ, sin θ)` en lugar de `θ`?**

El ángulo θ tiene una **discontinuidad** en ±π: cuando el brazo cruza la posición π rad, el valor numérico salta de π a −π. Esta discontinuidad hace que la red neuronal tenga que aprender una función discontinua, lo cual es muy difícil. Con `(cos θ, sin θ)`, la representación es continua y suave en todo el círculo.

### 3.3 Espacio de acciones (2D continuo)

```
a = [Δθ₁, Δθ₂]    con    Δθ ∈ [−0.5, 0.5] rad/paso
```

En cada paso, el agente especifica el **cambio angular** de cada articulación. Los nuevos ángulos se calculan como:

```python
angles_new = angles_old + action
```

No hay restricciones de límite articular, pero el espacio de trabajo efectivo queda determinado por la geometría del brazo.

### 3.4 Función de recompensa

La función de recompensa es **densa** (se recibe señal en cada paso, no solo al llegar al objetivo):

```python
distancia = ‖ee_pos − target_pos‖₂

reward = -distancia / alcance_max    # Entre -1 y 0
       - time_penalty               # -0.01 (incentiva eficiencia)
       + success_bonus              # +50.0 solo si distancia < 0.1 m
```

**Análisis del diseño:**

- El término `-distancia / alcance_max` proporciona **gradiente de aprendizaje en cada paso**. Sin este término, la señal sería escasa y el agente tardaría mucho más en aprender.
- La `time_penalty` evita que el agente "espere" sin moverse.
- El `success_bonus` de 50.0 domina sobre cualquier penalización acumulada (~15 puntos en 300 pasos), garantizando que siempre sea beneficioso alcanzar el objetivo.

### 3.5 Generación de objetivos

Los objetivos se muestrean uniformemente en el espacio de trabajo alcanzable usando coordenadas polares:

```python
r = Uniform(0.25, 0.95 × 1.8)    # Radio: evita singularidades cerca de la base
θ = Uniform(-π, π)               # Ángulo: exploración completa del espacio

target_x = r · cos(θ)
target_y = r · sin(θ)
```

### 3.6 Rendering

El entorno usa **Matplotlib** con detección automática de backend:
- Intenta: `Qt5Agg`, `TkAgg`, `GTK3Agg`, `wxAgg` (en ese orden)
- Fallback: `Agg` (solo generación de imágenes, sin ventana)
- Detección automática de Wayland

---

## 4. Algoritmo PPO — Fundamento teórico e implementación

**Archivos:** `agent/rl_agent.py` (429 líneas), `training/train.py` (221 líneas)

### 4.1 ¿Qué es PPO?

**Proximal Policy Optimization** (Schulman et al., 2017) es un algoritmo de RL *on-policy* del tipo *policy gradient*. Su característica principal es que **limita cuánto puede cambiar la política en cada actualización**, evitando actualizaciones destructivas que degraden el rendimiento.

La motivación: en *policy gradient* clásico (REINFORCE), una actualización demasiado grande puede mover la política a una región del espacio de parámetros desde la que es difícil recuperarse. PPO previene esto mediante un mecanismo de *clipping*.

### 4.2 La función de pérdida de PPO

PPO optimiza una función de pérdida compuesta de tres términos:

```
L_total = L_clip − c₁ · L_value + c₂ · L_entropy
```

**Término 1 — L_clip (pérdida de la política):**

```
ratio = π_nueva(a|s) / π_vieja(a|s) = exp(log_π_nueva − log_π_vieja)

L_clip = −E[ min(ratio · A,  clip(ratio, 1−ε, 1+ε) · A) ]
```

- `A` es la **ventaja estimada** (cuánto mejor fue la acción vs. la media)
- `ε = 0.2`: radio de confianza. Si `ratio > 1.2` o `ratio < 0.8`, el gradiente se trunca
- El `min()` garantiza que siempre tomamos el **escenario más pesimista**, evitando actualizaciones demasiado optimistas

**Término 2 — L_value (pérdida del crítico):**

```
L_value = MSE(V(s), R_t)    donde R_t = A_t + V(s_t)
```

El crítico aprende a predecir los retornos esperados. `c₁ = 0.5`.

**Término 3 — L_entropy (regularización por entropía):**

```
L_entropy = −H(π) = −E[−log π(a|s)]
```

Añadir entropía a la función de pérdida penaliza las políticas demasiado deterministas, manteniendo la exploración. `c₂ = entropy_coef` (annealed de 0.01 a 0.001).

### 4.3 Implementación del loop PPO

```python
# En PPOAgent.update_policy():

# 1. Calcular retornos y ventajas con GAE
buffer.compute_returns_and_advantages(last_value, gamma=0.99, gae_lambda=0.95)

# 2. Normalizar ventajas (estabilidad numérica)
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

# 3. Iterar 10 épocas sobre el buffer completo
for epoch in range(ppo_epochs):           # 10 épocas
    for batch in get_mini_batches(256):   # batches de 256
        
        # Forward pass
        log_prob_new, entropy, value = policy(states, actions)
        
        # Calcular ratio de importancia
        ratio = torch.exp(log_prob_new - log_prob_old)
        
        # PPO clipping
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1-0.2, 1+0.2) * advantage
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Pérdida del valor
        value_loss = F.mse_loss(value, returns)
        
        # Pérdida total
        loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy.mean()
        
        # Actualizar
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, max_norm=0.5)
        optimizer.step()
```

### 4.4 ¿Por qué PPO para este problema?

| Alternativa | Limitación en este contexto |
|---|---|
| DQN | Solo funciona con acciones **discretas**; las articulaciones son continuas |
| REINFORCE | Alta varianza del gradiente, aprendizaje muy lento |
| DDPG/TD3 | Requiere replay buffer (off-policy); más sensible a hiperparámetros |
| SAC | Off-policy, más complejo; PPO es suficiente para este entorno determinista |
| **PPO** | ✅ Estable, on-policy, acciones continuas, fácil de depurar |

---

## 5. La red neuronal Actor-Crítico

**Archivo:** `agent/policy_network.py` (135 líneas)

### 5.1 Arquitectura

La red implementa un **Actor-Crítico con extractor de características compartido**:

```
Entrada: s ∈ ℝ¹⁰
         │
    ┌────▼────┐
    │ Linear  │  10 → 256
    │  Tanh   │
    ├─────────┤
    │ Linear  │  256 → 256
    │  Tanh   │
    └────┬────┘
         │ features ∈ ℝ²⁵⁶
    ┌────┴────┐
    │         │
  Actor     Crítico
    │         │
 Linear    Linear
 256 → 2   256 → 1
    │         │
   μ(s)     V(s)         ← valor escalar de estado
    +
 log_σ ∈ ℝ²              ← parámetro aprendible (no depende de s)

π(a|s) = 𝒩(μ(s), diag(exp(log_σ)²))
```

### 5.2 Por qué activación Tanh y no ReLU

| Propiedad | Tanh | ReLU |
|---|---|---|
| Rango de salida | (−1, +1), acotado | [0, ∞), no acotado |
| Gradiente | Suave, sin discontinuidades | Lineal pero con "muerte neuronal" |
| Estabilidad en RL | **Mejor**: previene explosión de activaciones | Puede causar inestabilidad en política |
| Uso estándar en PPO | ✅ Recomendado (Stable-Baselines3, implementaciones de referencia) | Menos común en policy gradient |

En control continuo con PPO, las activaciones acotadas de Tanh producen redes más estables.

### 5.3 La distribución Gaussiana como política

El **actor** no devuelve una acción directamente, sino los **parámetros de una distribución Normal**:

```python
mu = actor_head(features)          # Media de la distribución: μ(s) ∈ ℝ²
log_std = self.log_std.clamp(-3.0, 0.5)
std = torch.exp(log_std)           # Desviación estándar: σ ∈ [0.05, 1.65] rad

dist = Normal(mu, std)
action = dist.sample()             # Durante entrenamiento: muestreo estocástico
log_prob = dist.log_prob(action).sum(-1)   # Log-probabilidad de la acción
```

**El parámetro `log_std` es independiente del estado**: la misma desviación estándar se usa en todos los estados. Esto es un trade-off: más fácil de entrenar, pero no puede adaptar la exploración a regiones específicas del espacio.

### 5.4 Inicialización de pesos

```python
# Inicialización ortogonal (recomendada para PPO)
nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))

# Cabeza del actor: ganancia pequeña → política inicial casi uniforme
nn.init.orthogonal_(actor_head.weight, gain=0.01)

# Sesgos a cero
nn.init.constant_(layer.bias, 0.0)
```

La inicialización ortogonal preserva las normas de los gradientes a través de las capas, estabilizando el entrenamiento temprano.

---

## 6. Sistema de normalización de observaciones

**Clase:** `RunningMeanStd` en `agent/rl_agent.py` (90 líneas)

### 6.1 El problema

Sin normalización, el crítico recibe observaciones con escalas muy diferentes:

| Feature | Rango típico |
|---|---|
| cos(θ), sin(θ) | [−1, 1] |
| ω / Δθ_max | [−1, 1] |
| posiciones / R | [−1, 1] aprox. |

Aunque las features parecen similares en rango, sus **distribuciones empíricas durante el entrenamiento** son muy distintas. Normalizar a media≈0, std≈1 acelera significativamente el aprendizaje del crítico.

### 6.2 Algoritmo de Welford (estimador online)

En lugar de guardar todas las observaciones y calcular estadísticas al final, se usa el **algoritmo de Welford** para mantener una estimación en línea:

```python
def update(self, batch):
    batch_mean = batch.mean(axis=0)
    batch_var = batch.var(axis=0)
    batch_count = len(batch)
    
    # Actualización online de media y varianza
    delta = batch_mean - self.mean
    total_count = self.count + batch_count
    
    self.mean += delta * batch_count / total_count
    self.var = (self.var * self.count + batch_var * batch_count 
                + delta**2 * self.count * batch_count / total_count) / total_count
    self.count = total_count
```

### 6.3 Aplicación de la normalización

```python
def normalize(self, x):
    obs_normalized = (x - self.mean) / np.sqrt(self.var + 1e-8)
    return np.clip(obs_normalized, -10.0, 10.0)
```

El clip a ±10 previene valores extremos en los primeros pasos del entrenamiento, cuando la estimación de la varianza es todavía imprecisa.

### 6.4 Persistencia en checkpoints

El estado del normalizador (`mean`, `var`, `count`) se guarda junto con los pesos de la red en cada checkpoint:

```python
# En save():
torch.save({'policy_state_dict': ..., 'obs_rms': agent.obs_rms.state_dict()}, path)

# En load():
agent.obs_rms.load_state_dict(checkpoint['obs_rms'])
```

Esto garantiza que durante la evaluación, las observaciones se normalizan con las **mismas estadísticas** calculadas durante el entrenamiento. Sin esto, la red recibiría una distribución diferente y rendiría peor.

---

## 7. Generalized Advantage Estimation (GAE)

**Método:** `RolloutBuffer.compute_returns_and_advantages()` en `agent/rl_agent.py`

### 7.1 El problema de la estimación de ventaja

La **ventaja** `A(s,a)` mide cuánto mejor fue una acción concreta versus el valor promedio del estado:

```
A(s,a) = Q(s,a) − V(s)
```

Hay dos formas extremas de estimarla:

**Retorno de Monte Carlo** (`λ=1`): usa la recompensa real acumulada hasta el final del episodio.
- ✅ Sin sesgo
- ❌ Alta varianza (un solo episodio puede ser muy diferente del promedio)

**Diferencia temporal de 1 paso** (`λ=0`): usa `r + γ·V(s')`.
- ✅ Baja varianza
- ❌ Alto sesgo (depende de la precisión del crítico)

**GAE** es un promedio exponencialmente ponderado entre ambos extremos, controlado por `λ`:

### 7.2 Fórmula de GAE

```
δₜ = rₜ + γ · V(sₜ₊₁) · (1 − dₜ) − V(sₜ)     ← error TD de 1 paso

Aₜ^GAE = Σₗ (γλ)ˡ · δₜ₊ₗ
        = δₜ + γλ · δₜ₊₁ + (γλ)² · δₜ₊₂ + ...
```

Implementación eficiente hacia atrás:

```python
gae = 0.0
for t in reversed(range(buffer_size)):
    if t == buffer_size - 1:
        next_value = last_value
        next_done = 0.0
    else:
        next_value = values[t + 1]
        next_done = dones[t + 1]
    
    delta = rewards[t] + gamma * next_value * (1 - next_done) - values[t]
    gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
    advantages[t] = gae

returns = advantages + values    # R_t = A_t + V(s_t)
```

Con `γ=0.99, λ=0.95`, se obtiene un buen balance sesgo-varianza para episodios de hasta 300 pasos.

---

## 8. Entropy annealing

**Método:** `PPOAgent.update_entropy_coef()` en `agent/rl_agent.py`

### 8.1 El problema de la entropía fija

Con `entropy_coef` fijo (e.g., 0.003), se observó el siguiente comportamiento:

```
0–400k pasos: éxito asciende de 0% → 98%
400k–600k pasos: éxito cae de 98% → 64%   ← política "se olvida"
```

**¿Por qué ocurre esto?** Una vez que la política converge, `L_clip ≈ 0` (no hay gradiente de política). La única presión que queda es:

```
L ≈ −0.5 · L_value + entropy_coef · (−entropy)
```

El optimizador descubre que puede reducir `L` **aumentando la entropía** (haciendo la política más aleatoria), lo que reduce `L_value` al hacer que las predicciones del crítico sean más inciertas. Resultado: la política se aleatorizó sola.

### 8.2 La solución: decaimiento lineal

```python
def update_entropy_coef(self, progress: float):
    # progress: fracción del entrenamiento completada [0, 1]
    new_coef = self.entropy_coef_start + progress * (self.entropy_coef_end - self.entropy_coef_start)
    self.entropy_coef = max(new_coef, self.entropy_coef_end)
```

```
entropy_coef(t) = 0.01 − 0.009 · t/T

t=0:    entropy_coef = 0.010 → alta exploración
t=T/2:  entropy_coef = 0.005 → exploración moderada
t=T:    entropy_coef = 0.001 → política casi determinista
```

**Efecto:** al final del entrenamiento, la presión hacia la entropía es 10× menor, y la política puede converger a movimientos precisos sin el riesgo de re-aleatorización.

---

## 9. Pipeline de entrenamiento

**Archivo:** `training/train.py` (221 líneas)

### 9.1 Flujo completo

```
Inicialización
  ├─ Crear directorios (models/, logs/, plots/)
  ├─ Instanciar RobotArmEnv y PPOAgent
  ├─ Cargar checkpoint si --resume (fine-tuning)
  ├─ Abrir training_log.csv
  └─ env.reset() → estado inicial

Loop principal (t = 1 ... total_timesteps):
  │
  ├─ [Cada paso]
  │   ├─ obs_norm = agent.observe(state)
  │   ├─ action, log_prob, value = agent.select_action(obs_norm)
  │   ├─ next_state, reward, terminated, truncated = env.step(action)
  │   ├─ done = terminated OR truncated
  │   └─ agent.store_experience(obs_norm, action, log_prob, reward, done, value)
  │
  ├─ [Si done] → registrar métricas del episodio, env.reset()
  │
  ├─ [Si buffer lleno — cada 8 192 pasos]
  │   ├─ agent.update_entropy_coef(t / total_timesteps)
  │   ├─ stats = agent.update_policy(next_state)
  │   └─ Extraer policy_loss, value_loss, entropy
  │
  ├─ [Cada log_interval pasos]
  │   ├─ Imprimir en consola
  │   └─ Escribir fila en CSV
  │
  └─ [Cada 200 000 pasos]
      └─ agent.save(f"models/ppo_checkpoint_{t}.pt")

Post-entrenamiento:
  ├─ agent.save("models/ppo_final.pt")
  ├─ Cerrar CSV y entorno
  └─ Imprimir resumen de entrenamiento
```

### 9.2 CSV de métricas

El archivo `logs/training_log.csv` contiene por cada buffer completado:

| Columna | Descripción |
|---|---|
| `timestep` | Paso global acumulado |
| `episode` | Número de episodio |
| `ep_reward` | Recompensa media del episodio |
| `ep_length` | Longitud media del episodio (pasos) |
| `ep_distance` | Distancia final media al objetivo |
| `success` | Fracción de episodios exitosos (0.0–1.0) |
| `policy_loss` | Pérdida de la política |
| `value_loss` | Pérdida del crítico |
| `entropy` | Entropía media de la política |

### 9.3 Checkpointing

Cada checkpoint guarda:

```python
{
    'policy_state_dict': policy.state_dict(),    # Pesos de la red
    'optimizer_state_dict': optimizer.state_dict(), # Estado de Adam
    'obs_rms': obs_rms.state_dict(),             # Estadísticas de normalización
    'timestep': current_timestep
}
```

### 9.4 Fine-tuning / Reanudación

Al reanudar con `--resume`:

```python
agent.load(checkpoint_path)
# Reducir LR para no desestabilizar la política ya entrenada
if optimizer.param_groups[0]['lr'] > 1e-4:
    optimizer.param_groups[0]['lr'] = 1e-4
```

---

## 10. Pipeline de evaluación

**Archivo:** `evaluation/evaluate.py` (191 líneas)

### 10.1 Diferencias clave respecto al entrenamiento

| Aspecto | Entrenamiento | Evaluación |
|---|---|---|
| Modo de la red | `model.train()` | `model.eval()` |
| Exploración | Estocástica: `action = dist.sample()` | Determinista: se usa la media `μ(s)` |
| Semilla | Aleatoria | Fija (`seed + episode_number`) para reproducibilidad |
| Normalización | Se actualiza `RunningMeanStd` | Se usa la normalización del checkpoint, sin actualizar |

### 10.2 Métricas calculadas

```python
metrics = {
    'success_rate':   mean(successes),        # Fracción de episodios exitosos
    'mean_reward':    mean(episode_rewards),
    'std_reward':     std(episode_rewards),
    'mean_distance':  mean(final_distances),  # Distancia al objetivo al final
    'std_distance':   std(final_distances),
    'mean_steps':     mean(steps[successes]), # Pasos, solo en episodios exitosos
}
```

### 10.3 Gráficas generadas

1. **`plots/example_trajectory.png`**: trayectoria del end-effector en el primer episodio de evaluación (segmentos del brazo en cada paso)
2. **`plots/evaluation_results.png`**: histograma de recompensas, histograma de distancias finales, barra de tasa de éxito

---

## 11. Sistema de configuración

**Archivo:** `config/config.py` (94 líneas)

### Principio de diseño

Un único archivo centraliza **todos los hiperparámetros**. Ningún otro módulo contiene valores *hardcodeados*. Todos importan desde `config` y usan los valores definidos allí.

```python
from config.config import ENV_CONFIG, PPO_CONFIG, NETWORK_CONFIG, TRAINING_CONFIG
```

### Estructura

```python
ENV_CONFIG = {
    'num_joints': 2,
    'link_lengths': [1.0, 0.8],
    'max_angle_delta': 0.5,
    'max_steps': 300,
    'target_threshold': 0.1,
    'success_bonus': 50.0,
    'time_penalty': 0.01,
    'progress_weight': 0.0,    # Desactivado (previene gaming por oscilación)
}

NETWORK_CONFIG = {
    'state_dim': 10,
    'action_dim': 2,
    'hidden_dims': [256, 256],
    'log_std_init': -0.5,
    'log_std_min': -3.0,
    'log_std_max': 0.5,
    'obs_normalize': True,
}

PPO_CONFIG = {
    'learning_rate': 3e-4,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'value_coef': 0.5,
    'entropy_coef': 0.01,
    'entropy_coef_end': 0.001,
    'anneal_entropy': True,
    'max_grad_norm': 0.5,
    'ppo_epochs': 10,
    'batch_size': 256,
    'buffer_size': 8192,
    'target_kl': None,         # Eliminado (causaba política congelada)
    'anneal_lr': False,        # Eliminado (innecesario con PPO clipping)
}

TRAINING_CONFIG = {
    'total_timesteps': 2_000_000,
    'save_interval': 200_000,
    'log_interval': 8192,
    'eval_interval': 200_000,
    'eval_episodes': 20,
    'models_dir': 'models',
    'logs_dir': 'logs',
    'plots_dir': 'plots',
}
```

---

## 12. Visualización y demo interactiva

**Archivos:** `utils/visualization.py` (284 líneas), `utils/demo_visual.py` (700+ líneas)

### 12.1 Curvas de entrenamiento (`visualization.py`)

Genera `plots/training_curves.png` con 4 paneles a partir del CSV de métricas:

1. **Recompensa por episodio**: evolución de la recompensa media con banda de desviación estándar
2. **Tasa de éxito**: porcentaje de episodios exitosos (suavizado con media móvil)
3. **Pérdidas**: política y valor en la misma gráfica
4. **Entropía**: evolución del coeficiente de exploración

### 12.2 Demo visual (`demo_visual.py`)

Visualización interactiva de alta calidad con tema oscuro. Se divide en dos paneles:

**Panel izquierdo — Simulación del brazo:**
- Segmentos del brazo con gradiente de color
- Joints marcados como círculos
- End-effector con símbolo especial (`*`)
- Objetivo con símbolo de triángulo (`△`) y círculo de radio de éxito (línea discontinua)
- Trail de la trayectoria del end-effector (últimos N pasos)
- Overlay de éxito (verde) o timeout (rojo) al final del episodio

**Panel derecho — Estadísticas en tiempo real:**
- Número de episodio y paso actual
- Gauge visual de distancia al objetivo
- Historial de recompensa acumulada
- Indicador de tasa de éxito acumulada

---

## 13. Decisiones de diseño críticas

Esta sección documenta los problemas encontrados durante el desarrollo, sus causas raíz y las soluciones implementadas.

### 13.1 `max_angle_delta`: de 0.05 a 0.5 rad (impacto: 20% → 90%)

**El problema:** con `max_angle_delta=0.05` rad y una política inicial `π ~ 𝒩(0, 0.6²)`:

```
P(|a| < 0.05) = P(|𝒩(0,0.6)| < 0.05) ≈ 7%
```

Solo el 7% de las muestras de la política caía dentro del rango de acción válido. El 93% restante se recortaba (*clip*) al límite ±0.05, produciendo gradientes nulos en la función de pérdida para esas muestras. Con el 93% de gradientes cero, la política no podía aprender.

**La solución:** `max_angle_delta=0.5` rad → ~60% de muestras válidas desde el primer paso → gradientes útiles desde el inicio.

**Lección:** el espacio de acciones debe ser compatible con la distribución inicial de la política. Si el clip es más estricto que 1σ de la política inicial, el gradiente desaparece.

### 13.2 Eliminar `target_kl` (impacto: política congelada → aprendizaje completo)

**El problema:** con `target_kl=0.015`, el loop interno de PPO se detenía cuando la divergencia KL superaba el umbral. En la práctica, esto ocurría tras 1-2 mini-batches de los 10 epochs planificados. Síntoma observable: `policy_loss ≈ 0.0` a partir de los 300k pasos (política congelada).

**La solución:** eliminar `target_kl` y confiar en el mecanismo de clipping de PPO para controlar el tamaño de las actualizaciones. Los 10 epochs completos se ejecutan siempre, permitiendo que la política converja.

**Lección:** el clipping de PPO ya es suficiente para controlar actualizaciones. `target_kl` es una restricción adicional que puede ser demasiado conservadora.

### 13.3 Entropy annealing en lugar de `target_kl` (impacto: 64% → 98% estable)

Ya detallado en la sección 8. La clave es que con entropía fija, el optimizador puede "escapar" de una política buena hacia una aleatoria. El decaimiento lineal del coeficiente de entropía previene este comportamiento.

### 13.4 Función de recompensa sin término de progreso

**El problema:** el término `progress_reward = 10 × (prev_dist − dist) / max_reach` puede ser explotado mediante **oscilación**: el agente aprende a moverse hacia el objetivo y alejarse repetidamente, acumulando recompensa sin llegar nunca.

**La solución:** recompensa puramente basada en distancia (`−dist / max_reach`), que no puede ser "gamed" de esta forma. La señal densa garantiza gradiente en cada paso, y el bonus de éxito dirige al agente hacia el objetivo.

### 13.5 Desactivar `anneal_lr` (impacto: estabilidad al final del entrenamiento)

Con `anneal_lr=True`, el learning rate decae a cero en 2M pasos. Al final del entrenamiento, la política deja de actualizarse. PPO ya controla el tamaño de los pasos mediante el clipping; el annealing de LR adicional es redundante y causa que el entrenamiento se "congele" en los últimos pasos.

---

## 14. Resultados y análisis

### 14.1 Métricas finales

| Métrica | Valor |
|---|---|
| Tasa de éxito | **98 %** (98/100 episodios) |
| Recompensa media ± std | +23.61 ± 35.17 |
| Distancia final media ± std | 0.077 ± 0.064 m |
| Pasos medios hasta el éxito | 55.7 / 300 |
| Tiempo de entrenamiento | ~10 min (GPU) / ~60-90 min (CPU) |

La alta desviación estándar de la recompensa (+35.17) refleja la variabilidad natural entre episodios: algunos episodios el objetivo está cerca del end-effector inicial (pocos pasos, alta recompensa) y otros el objetivo está al otro lado del espacio de trabajo (más pasos, más penalización temporal).

### 14.2 Evolución durante el desarrollo

| Versión | Cambio clave | Éxito |
|---|---|---|
| v1 | `max_angle_delta=0.05` | ~20% |
| v2 | `max_angle_delta=0.5` + recompensa simplificada + normalización | ~90% |
| v2 + fine-tuning | Entropy annealing + reanudación desde checkpoint 400k | **98%** |

### 14.3 Interpretación del comportamiento aprendido

Con 55.7 pasos de media y un máximo de 300, el agente resuelve el problema en menos del 20% del tiempo permitido, lo que indica que ha aprendido trayectorias razonablemente directas (no necesariamente óptimas, pero eficientes).

La distancia media final de 0.077 m (< 0.1 m = umbral de éxito) en los episodios exitosos sugiere que el agente converge justo dentro del umbral, no en el centro exacto del objetivo. Esto es esperable dado que la recompensa solo distingue "dentro" vs "fuera" del radio de éxito.

---

## 15. Stack tecnológico

| Librería | Versión | Uso |
|---|---|---|
| **PyTorch** | ≥ 2.0 | Redes neuronales, autograd, optimizador Adam, GPU |
| **Gymnasium** | ≥ 0.26 | API estándar del entorno RL |
| **NumPy** | ≥ 1.24 | Operaciones numéricas, arrays, cinemática |
| **Matplotlib** | ≥ 3.7 | Rendering del entorno y generación de gráficas |

**Sin librerías RL externas**: el algoritmo PPO, el buffer de rollout, el estimador GAE y la normalización de observaciones están **implementados desde cero** en `agent/rl_agent.py`. Esto hace el código completamente auditable y permite modificar cualquier componente del algoritmo sin restricciones.

### Conteo de líneas de código

| Módulo | Líneas | Complejidad |
|---|---|---|
| `config/config.py` | 94 | Baja (estructuras de datos) |
| `env/robot_arm_env.py` | 263 | Media (cinemática, recompensa, rendering) |
| `agent/policy_network.py` | 135 | Baja (red neuronal estándar) |
| `agent/rl_agent.py` | 429 | Alta (PPO + normalizador + buffer) |
| `training/train.py` | 221 | Media (loop principal) |
| `evaluation/evaluate.py` | 191 | Baja (rollout + métricas) |
| `utils/visualization.py` | 284 | Media (Matplotlib) |
| `utils/demo_visual.py` | 700+ | Alta (UI interactiva) |
| `main.py` | 145 | Baja (CLI) |
| **Total** | **~2 500** | Sistema RL completo |
