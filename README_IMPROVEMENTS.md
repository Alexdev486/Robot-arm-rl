# Robot Arm RL — Mejoras, Extensiones y Aplicaciones Reales

> Este documento analiza las limitaciones actuales del sistema, propone mejoras técnicas concretas, y explora cómo transferir este trabajo a aplicaciones robóticas reales.

---

## Índice

1. [Limitaciones del sistema actual](#1-limitaciones-del-sistema-actual)
2. [Mejoras al entorno de simulación](#2-mejoras-al-entorno-de-simulación)
3. [Mejoras al algoritmo de RL](#3-mejoras-al-algoritmo-de-rl)
4. [Mejoras a la arquitectura de la red neuronal](#4-mejoras-a-la-arquitectura-de-la-red-neuronal)
5. [Escalado del problema](#5-escalado-del-problema)
6. [Transferencia a hardware real (Sim-to-Real)](#6-transferencia-a-hardware-real-sim-to-real)
7. [Aplicaciones industriales y de investigación](#7-aplicaciones-industriales-y-de-investigación)
8. [Integración con simuladores físicos avanzados](#8-integración-con-simuladores-físicos-avanzados)
9. [Hoja de ruta de mejoras priorizadas](#9-hoja-de-ruta-de-mejoras-priorizadas)

---

## 1. Limitaciones del sistema actual

Antes de proponer mejoras, es importante entender qué simplificaciones se tomaron y qué consecuencias tienen.

### 1.1 Cinemática sin dinámica

El entorno actual usa un **modelo cinemático puro**: las acciones son velocidades angulares instantáneas (Δθ), sin inercia, fricción, ni gravedad. En un robot real:

- Los brazos tienen **inercia**: no pueden detenerse instantáneamente
- Hay **fricción** en las articulaciones
- La **gravedad** afecta el torque necesario en cada posición
- Los **actuadores** (motores) tienen limitaciones de torque y velocidad

**Consecuencia:** la política entrenada no sería directamente transferible a un robot real sin reentrenamiento o adaptación.

### 1.2 Solo 2 grados de libertad en 2D

El brazo planar 2-DOF en 2D es un problema de juguete. Los robots industriales tienen:
- 6-DOF (mínimo para posicionamiento y orientación arbitrarios en 3D)
- Operación en espacio 3D con coordenadas cartesianas completas
- Restricciones de orientación del end-effector (no solo posición)

### 1.3 Observación del estado completa y sin ruido

El agente recibe el estado completo y exacto. En la realidad:
- Las mediciones de ángulo tienen **ruido** del sensor
- Los encoders tienen **resolución finita**
- Puede haber **retardo** en la comunicación sensor → controlador

### 1.4 Objetivo puntual estático

El objetivo es un único punto fijo durante cada episodio. Aplicaciones reales requieren:
- **Seguimiento de trayectorias** (el objetivo se mueve)
- **Restricciones de orientación** del end-effector
- **Evitación de obstáculos** en el espacio de trabajo

### 1.5 Sin restricciones de seguridad

No hay límites articulares ni colisiones con el propio brazo o el entorno. En robots reales, cruzar los límites articulares puede dañar el hardware.

---

## 2. Mejoras al entorno de simulación

### 2.1 Añadir dinámica física (torques y masas)

Reemplazar el modelo cinemático por uno **dinámico** donde las acciones son pares de fuerza (torques):

```python
# Estado actual (cinemático):
theta += action    # Δθ directo

# Con dinámica:
# τ = I·α + C·θ̇ + G(θ)    (ecuaciones de Lagrange)
# donde:
#   τ: torque aplicado (acción)
#   I: tensor de inercia
#   C: término de Coriolis/centrípeto
#   G: gravedad

# Integración numérica (e.g., Euler):
angular_acc = (torque - friction * velocity) / inertia
velocity += angular_acc * dt
theta += velocity * dt
```

**Impacto:** el problema se vuelve significativamente más difícil (control dinámico vs. cinemático), pero la política entrenada sería mucho más transferible a hardware real.

### 2.2 Añadir ruido sensorial

```python
# En robot_arm_env.py, método _get_obs():
noise_scale = 0.02    # 2% de ruido Gaussiano

obs = base_observation + np.random.normal(0, noise_scale, obs.shape)
```

Entrenar con ruido mejora la **robustez** de la política. El agente aprende a actuar bien incluso con mediciones imperfectas (domain randomization).

### 2.3 Objetivos dinámicos (seguimiento de trayectoria)

Cambiar el objetivo de posición fija a **objetivo móvil**:

```python
# En cada paso, el objetivo se mueve siguiendo una trayectoria:
def _update_target(self):
    t = self._step_count * self.dt
    # Trayectoria circular:
    self._target = np.array([
        0.8 * np.cos(0.5 * t),
        0.8 * np.sin(0.5 * t)
    ])
```

Este problema se denomina **seguimiento de trayectoria** (*trajectory tracking*) y es mucho más relevante industrialmente.

### 2.4 Obstáculos en el espacio de trabajo

Añadir obstáculos estáticos o dinámicos que el brazo debe evitar:

```python
# Penalización por colisión con obstáculo circular:
for obstacle in self.obstacles:
    dist_to_obstacle = np.linalg.norm(ee_pos - obstacle.center)
    if dist_to_obstacle < obstacle.radius:
        reward -= collision_penalty
        terminated = True    # O penalización fuerte sin terminar
```

### 2.5 Restricciones de orientación del end-effector

Para tareas de ensamblaje o manipulación, el end-effector debe llegar al objetivo con una **orientación específica**:

```python
# Añadir al espacio de observación:
obs = [..., cos(phi_ee), sin(phi_ee), cos(phi_target), sin(phi_target)]
# phi_ee: orientación actual del end-effector
# phi_target: orientación requerida en el objetivo

# Añadir a la recompensa:
angle_error = abs(phi_ee - phi_target)
reward -= orientation_weight * angle_error / np.pi
```

---

## 3. Mejoras al algoritmo de RL

### 3.1 Soft Actor-Critic (SAC) como alternativa

**SAC** (Haarnoja et al., 2018) es un algoritmo off-policy con entropía máxima que podría superar a PPO en este dominio:

| Aspecto | PPO | SAC |
|---|---|---|
| Tipo | On-policy | Off-policy |
| Replay buffer | No | Sí (experiencias pasadas) |
| Eficiencia de muestra | Media | **Alta** |
| Entropía | Annealed manualmente | **Temperatura automática** |
| Hiperparámetros | Muchos | Menos (temperatura α es automática) |
| Mejor para | Entornos rápidos de simular | Entornos caros de simular |

SAC aprende más rápido en términos de pasos de entorno, ideal si la simulación es costosa.

### 3.2 Curriculum Learning

Comenzar con objetivos fáciles (cerca del end-effector) y gradualmente aumentar la dificultad:

```python
# En el entorno, modular el radio de muestreo del objetivo:
def _sample_target(self, difficulty: float):    # difficulty: 0 → 1
    min_r = 0.1
    max_r = 0.25 + difficulty * (0.95 * self.max_reach - 0.25)
    r = np.random.uniform(min_r, max_r)
    theta = np.random.uniform(-np.pi, np.pi)
    return np.array([r * np.cos(theta), r * np.sin(theta)])

# En el training loop:
difficulty = min(1.0, timestep / curriculum_warmup_steps)
```

**Ventaja:** el agente aprende primero el concepto básico (moverse hacia el objetivo) y luego generaliza a objetivos lejanos. Puede reducir el tiempo de entrenamiento a la mitad.

### 3.3 Hindsight Experience Replay (HER)

HER (Andrychowicz et al., 2017) es una técnica para entornos con recompensa escasa. Cuando el agente falla en alcanzar el objetivo real, guarda la experiencia como si el objetivo hubiera sido donde realmente llegó:

```python
# Episodio real: objetivo = (1.2, 0.3), llegó a (0.8, 0.1) → fracaso
# HER añade al replay buffer: objetivo = (0.8, 0.1), llegó a (0.8, 0.1) → éxito

# Esto genera señal de aprendizaje incluso en episodios fallidos
```

HER es especialmente útil cuando el radio de éxito es pequeño y los episodios exitosos son raros al principio.

### 3.4 Multi-step returns

En lugar de retornos de 1 paso (TD), usar retornos de N pasos:

```python
# Retorno de N=5 pasos:
G_t^(5) = r_t + γ·r_{t+1} + γ²·r_{t+2} + γ³·r_{t+3} + γ⁴·r_{t+4} + γ⁵·V(s_{t+5})
```

Reduce el sesgo introducido por el crítico y puede acelerar el aprendizaje en entornos con recompensas densas como este.

### 3.5 Normalización de recompensas (PopArt)

En lugar de normalizar observaciones, normalizar también las recompensas usando su estadística corriente:

```python
class RewardNormalizer:
    def normalize(self, reward):
        self.update(reward)
        return (reward - self.mean) / (self.std + 1e-8)
```

Esto estabiliza el entrenamiento del crítico cuando la escala de recompensas cambia durante el entrenamiento.

---

## 4. Mejoras a la arquitectura de la red neuronal

### 4.1 Redes con atención (Transformer)

Para brazos con más DOF, las redes densas pueden no capturar eficientemente las **dependencias entre articulaciones**. Una arquitectura con *self-attention* puede modelar estas relaciones:

```python
class TransformerPolicy(nn.Module):
    def __init__(self, n_joints=6, d_model=64):
        super().__init__()
        # Cada articulación → embedding
        self.joint_embed = nn.Linear(per_joint_obs_dim, d_model)
        # Atención entre articulaciones
        self.attention = nn.TransformerEncoderLayer(d_model, nhead=4)
        self.actor = nn.Linear(d_model * n_joints, action_dim)
        self.critic = nn.Linear(d_model * n_joints, 1)
```

### 4.2 Redes recurrentes (LSTM/GRU) para observaciones parciales

Si el agente no puede observar el estado completo (observabilidad parcial), una red recurrente puede mantener memoria del historial:

```python
class RecurrentPolicy(nn.Module):
    def __init__(self):
        self.lstm = nn.LSTM(obs_dim, hidden_dim, batch_first=True)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, obs, hidden_state):
        features, new_hidden = self.lstm(obs.unsqueeze(1), hidden_state)
        return self.actor(features), self.critic(features), new_hidden
```

### 4.3 `log_std` dependiente del estado

En la implementación actual, la desviación estándar de la política es fija (independiente del estado). Una mejora es hacerla **dependiente del estado**, permitiendo más exploración en estados inciertos y más precisión en estados conocidos:

```python
# Actual:
log_std = self.log_std_param    # parámetro fijo

# Mejorado:
log_std = self.log_std_head(features)    # red que predice log_std
log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
```

### 4.4 Separar extractor de características para actor y crítico

En la implementación actual, actor y crítico **comparten** el extractor de características. Separar las redes puede mejorar el rendimiento cuando sus objetivos divergen:

```python
class SeparatedActorCritic(nn.Module):
    def __init__(self):
        self.actor_net = MLP(obs_dim, hidden_dims, action_dim)
        self.critic_net = MLP(obs_dim, hidden_dims, 1)
        # Cada uno aprende sus propias features independientemente
```

---

## 5. Escalado del problema

### 5.1 Más grados de libertad

| Configuración | DOF | Dificultad | Aplicación |
|---|---|---|---|
| Actual | 2 (planar) | Baja | Demostración educativa |
| Brazo planar 3D | 3 | Media | Introducción a 3D |
| Brazo con muñeca | 5 | Alta | Robots industriales simples |
| Brazo industrial completo | 6 | Muy alta | UR5, Kuka, Fanuc |
| Brazo + mano robótica | 6+16 | Extrema | Manipulación dextra |

Para 6-DOF, la misma arquitectura PPO funciona, pero requiere:
- Mayor tamaño de la red (256→512 neuronas por capa, más capas)
- Más tiempo de entrenamiento (~10-50M pasos)
- Mejor diseño de la función de recompensa

### 5.2 Entrenamiento paralelo multi-entorno

Una mejora inmediata de rendimiento: ejecutar **N entornos en paralelo** y recoger N rollouts simultáneamente.

```python
# Con Gymnasium VectorEnv:
from gymnasium.vector import AsyncVectorEnv

envs = AsyncVectorEnv([lambda: RobotArmEnv() for _ in range(16)])
obs, _ = envs.reset()    # shape: (16, 10)

# Cada paso recolecta 16 transiciones en paralelo
# El buffer se llena 16× más rápido
# Entrenamiento ~10× más rápido en CPUs multi-core
```

### 5.3 Aprendizaje multi-tarea

Entrenar un único agente para múltiples objetivos simultáneamente:

```python
# Goal-conditioned policy:
# La observación incluye el objetivo como parámetro
obs = [joint_obs..., goal_x / R, goal_y / R, goal_orientation / π]

# El agente puede entonces generalizar a cualquier objetivo
# con la misma política
```

---

## 6. Transferencia a hardware real (Sim-to-Real)

Este es el paso más importante y desafiante para usar el sistema en la práctica.

### 6.1 El problema del Sim-to-Real gap

La diferencia entre la simulación y la realidad hace que las políticas entrenadas en simulación fallen al transferirse a hardware:

| Factor | En simulación | En la realidad |
|---|---|---|
| Fricción | 0 | Variable, no lineal |
| Inercia | Simplificada | Compleja, dependiente de carga |
| Retardo sensorial | 0 ms | 5-50 ms (comunicación) |
| Ruido de sensor | 0 | Ruido de encoder, vibración |
| Deformación | No | Pequeñas deformaciones de los eslabones |

### 6.2 Domain Randomization

La técnica más efectiva: durante el entrenamiento, **aleatorizar los parámetros físicos** del entorno en cada episodio:

```python
def reset(self, seed=None):
    # En cada episodio, aleatorizar parámetros físicos
    self.friction = np.random.uniform(0.0, 0.1)
    self.mass = np.random.uniform(0.8, 1.2) * base_mass
    self.link_lengths = [
        1.0 + np.random.uniform(-0.05, 0.05),   # ±5% variación
        0.8 + np.random.uniform(-0.04, 0.04)
    ]
    self.sensor_noise_std = np.random.uniform(0.0, 0.02)
    # ...
```

Al entrenar con parámetros físicos aleatorios, la política aprende a ser **robusta** ante la variabilidad. Si los parámetros reales caen dentro del rango de aleatorización, la política funciona.

### 6.3 System Identification

Alternativamente, **medir los parámetros reales** del robot (masa, inercia, fricción) y usarlos directamente en la simulación:

```bash
# Proceso:
1. Mover el robot con señales conocidas
2. Registrar la respuesta (ángulos, velocidades)
3. Ajustar los parámetros del modelo para minimizar el error
4. Entrenar PPO con el modelo calibrado
```

### 6.4 Fine-tuning en el robot real

Después del preentrenamiento en simulación, hacer **fine-tuning con pocos episodios en el robot real**:

- Inicializar con la política simulada (buen punto de partida)
- Ejecutar PPO en el robot real con `lr` muy bajo (1e-5)
- Pocas horas de ejecución real suelen ser suficientes

**Precaución:** durante el fine-tuning real, implementar **restricciones de seguridad** estrictas (límites articulares, parada de emergencia).

### 6.5 Hardware compatible

Plataformas donde este enfoque es directamente aplicable:

| Hardware | DOF | Costo | Dificultad Sim2Real |
|---|---|---|---|
| **Poppy Ergo Jr** | 6 | ~300€ | Baja (bien documentado) |
| **Trossen PhantomX** | 6 | ~800€ | Media |
| **Franka Emika Panda** | 7 | ~15 000€ | Baja (interfaz oficial) |
| **UR5/UR10** | 6 | ~35 000€ | Baja (ROS2 + MoveIt) |
| **Brazo casero con Dynamixel** | 4-6 | ~500-2 000€ | Media-alta |

---

## 7. Aplicaciones industriales y de investigación

### 7.1 Pick and Place

La tarea más común en automatización industrial. El robot debe:
1. Moverse hasta la posición de un objeto
2. Agarrarlo (gripper)
3. Transportarlo hasta la posición de depósito
4. Soltarlo

El sistema actual resuelve el paso 1. Añadir un gripper (acción discreta adicional) y un segundo objetivo (posición de depósito) extiende el sistema a pick-and-place completo.

### 7.2 Control de brazos protésicos

Los brazos protésicos modernos (como los de Open Bionics) tienen múltiples articulaciones controlables. Un sistema de RL podría:
- Aprender de las **señales EMG** (electromiografía) del muñón del paciente
- Mapear intenciones musculares → movimientos del brazo
- Adaptarse a cada usuario individualmente

Este es un área de investigación activa con impacto directo en la calidad de vida.

### 7.3 Asistencia a personas con discapacidad

Brazos robóticos asistenciales que responden a comandos de voz o seguimiento ocular:
- El sistema de RL puede aprender a trasladar comandos de alto nivel ("lleva el vaso a mi boca") a trayectorias articulares
- La política puede adaptarse al espacio de trabajo específico del usuario

### 7.4 Exploración en entornos peligrosos

Robots de brazo manipulador para:
- **Desmantelamiento nuclear**: manipulación de materiales radiactivos
- **Minería submarina**: operación bajo presión y con visibilidad reducida
- **Firefighting robots**: manipulación en entornos de alta temperatura

En estos casos, la autonomía del RL es crítica porque la teleooperación humana tiene retardos inaceptables.

### 7.5 Ensamblaje de precisión

Industrias como la electrónica (PCBs) o aeroespacial requieren precisión submilimétrica:
- El umbral de éxito pasaría de 0.1 m a < 1 mm
- Requiere dinámica de alta precisión y retroalimentación visual (visión por computador)
- Posiblemente integrar **Aprendizaje por Imitación** (IL) para inicializar la política desde demostraciones humanas

---

## 8. Integración con simuladores físicos avanzados

### 8.1 MuJoCo

**MuJoCo** (Multi-Joint dynamics with Contact) es el simulador estándar en investigación de RL robótico:

```python
import gymnasium as gym

# Reemplazar RobotArmEnv con un entorno MuJoCo:
env = gym.make("Reacher-v4")    # Brazo 2-DOF en MuJoCo

# La API es idéntica a Gymnasium → el agente PPO funciona sin cambios
agent = PPOAgent(...)
# ... mismo código de entrenamiento
```

**Ventajas sobre el entorno actual:**
- Física completa (inercia, Coriolis, fricción, contacto)
- Rendering con OpenGL (calidad fotorrealista opcional)
- Validación académica (resultados comparables con literatura)

### 8.2 PyBullet

Alternativa open-source a MuJoCo, con soporte para carga de modelos URDF (el formato estándar de descripción de robots):

```python
import pybullet as pb

# Cargar modelo URDF del robot real:
robot_id = pb.loadURDF("robots/ur5/ur5.urdf")

# Leer ángulos articulares:
joint_states = pb.getJointStates(robot_id, joint_indices)
angles = [state[0] for state in joint_states]

# Aplicar velocidades (equivalente a las acciones del agente):
pb.setJointMotorControlArray(
    robot_id, joint_indices,
    pb.VELOCITY_CONTROL,
    targetVelocities=actions
)
```

### 8.3 Isaac Sim (NVIDIA)

Para entrenamiento masivamente paralelo en GPU:
- Simula **miles de entornos en paralelo** en una sola GPU
- 100-1000× más rápido que simuladores CPU
- Integración directa con Isaac Lab (framework RL de NVIDIA)

```python
# Con Isaac Lab, el mismo PPO puede entrenar en 4096 entornos paralelos:
# 2M pasos × 4096 envs = 8.2B interacciones equivalentes
# Tiempo de entrenamiento: horas → minutos
```

---

## 9. Hoja de ruta de mejoras priorizadas

Las mejoras se ordenan por **impacto vs. esfuerzo de implementación**:

### Prioridad Alta (alto impacto, esfuerzo razonable)

1. **Entornos vectorizados paralelos** — Implementar `gymnasium.vector.AsyncVectorEnv` con 4-16 entornos paralelos. Reduce el tiempo de entrenamiento 4-8×. Cambios mínimos en el código existente.

2. **Domain Randomization** — Añadir aleatoriedad en los parámetros del entorno (longitudes de eslabón, fricción, ruido sensorial). Base para Sim-to-Real.

3. **Seguimiento de trayectoria** — Cambiar el objetivo de punto fijo a objetivo móvil. Mucho más relevante para aplicaciones reales.

4. **Migración a MuJoCo** — Reemplazar el entorno personalizado por `Reacher-v4` o `HalfCheetah-v4` para validación comparativa con la literatura.

### Prioridad Media (alto impacto, más esfuerzo)

5. **Añadir dinámica física** — Pasar de cinemática a dinámica (torques). Requisito previo para Sim-to-Real serio.

6. **SAC como alternativa** — Implementar SAC para comparación. Puede ser más eficiente en entornos con dinámica.

7. **6-DOF en 3D** — Extender a 6 grados de libertad en espacio 3D. Primer paso hacia robots industriales reales.

8. **Aprendizaje por imitación** — Añadir Behavior Cloning o GAIL para inicializar desde demostraciones humanas. Acelera dramáticamente el aprendizaje en tareas complejas.

### Prioridad Baja (investigación avanzada)

9. **Transformer como política** — Arquitectura de atención para brazos multi-DOF. Investigación activa.

10. **Adaptación online** — La política se adapta en tiempo real durante la ejecución en el robot real (MAML, meta-RL).

11. **Integración con visión** — Usar imágenes RGB como observación en lugar del estado de las articulaciones. Requiere red convolucional o ViT.

12. **Aprendizaje de la función de recompensa** — En lugar de diseñar la recompensa manualmente, aprender qué comportamiento es deseable desde demostraciones (Inverse Reinforcement Learning).

---

### Resumen

Este proyecto demuestra un sistema RL funcional y bien diseñado que alcanza 98% de tasa de éxito en un problema de control robótico simplificado. La arquitectura es extensible y las abstracciones (entorno Gymnasium, agente PPO, configuración centralizada) facilitan la incorporación de las mejoras descritas.

El camino natural hacia una aplicación real pasa por:

```
Sistema actual (2-DOF, cinemática, 2D)
  → Añadir dinámica y ruido
  → Escalar a 6-DOF en 3D
  → Integrar con PyBullet/MuJoCo
  → Domain Randomization
  → Fine-tuning en hardware real
  → Aplicación específica (pick-and-place, asistencia, etc.)
```

Cada paso agrega complejidad pero acerca el sistema a una solución desplegable en el mundo real.
