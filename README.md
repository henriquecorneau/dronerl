# dronerl: drone de corrida com Reinforcement Learning

Projeto didático para ensinar um drone a correr por uma pista de portões usando
Reinforcement Learning (RL) com [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
e [Gymnasium](https://gymnasium.farama.org/).

Tudo roda em **notebooks Jupyter** e funciona no **Google Colab**, sem instalar nada localmente.
A complexidade sobe **um degrau por vez**, e cada degrau começa com testes: primeiro a cadeia de RL inteira
em 1D, depois 2D (alvo, portão, pista), depois o quadrotor planar e, por fim, o quadrotor 3D na pista de portões.

### Corrida de fantasmas: a mesma rede em diferentes momentos do treino (Etapa 3)

![Corrida de fantasmas](assets/corrida_de_fantasmas.gif)

### Os 8 drones de treino (mesma rede, com ruído de exploração), do início ao fim do treino (Etapa 3)

![Drones de treino](assets/drones_de_treino.gif)

## Roteiro

Abra no Colab pelo badge de cada linha. Cada notebook roda sozinho (instala o que precisa na primeira célula).

| Etapa | Notebook | O que você aprende | ⏱️ Colab | Status |
|---|---|---|---|---|
| **Parte A: 2D** | | | | |
| 1 | [`01_testes_basicos_1d`](notebooks/01_testes_basicos_1d.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/01_testes_basicos_1d.ipynb) | A cadeia de RL testada peça por peça num drone 1D: física vs. solução analítica, API do Gymnasium, sanidade da recompensa, linhas de base (aleatório e PD), PPO, salvar/carregar | ~2 min | 🧪 |
| 2 | [`02_ponto_de_massa_2d_alvo_e_portao`](notebooks/02_ponto_de_massa_2d_alvo_e_portao.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/02_ponto_de_massa_2d_alvo_e_portao.ipynb) | Alvo em 2D e waypoints, geometria do portão com testes, um portão aleatório, três portões em sequência com *warm start* | ~10 min | 🧪 |
| 3 | [`03_corrida_2d_ponto_de_massa`](notebooks/03_corrida_2d_ponto_de_massa.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/03_corrida_2d_ponto_de_massa.ipynb) | O ambiente de corrida escrito à mão numa pista fechada, recompensa de corrida, treino e avaliação do PPO, visualização do aprendizado com vários drones | ~5 min | ✅ |
| 4 | [`04_quadrotor_planar`](notebooks/04_quadrotor_planar.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/04_quadrotor_planar.ipynb) | Gravidade, atitude e subatuação no plano x-z; ação CTBR (empuxo coletivo + velocidade angular); controle em cascata; PPO para ir até o alvo e pairar | ~10 min | 🧪 |
| **Parte B: 3D** | | | | |
| 5 | [`05_ponto_de_massa_3d`](notebooks/05_ponto_de_massa_3d.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/05_ponto_de_massa_3d.ipynb) | Portões 3D com abertura quadrada, pista com subidas e descidas, corrida 3D com ponto de massa, fantasmas em 3D | ~8 min | 🧪 |
| 6 | [`06_dinamica_quadrotor_3d`](notebooks/06_dinamica_quadrotor_3d.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/06_dinamica_quadrotor_3d.ipynb) | Corpo rígido com quaternions, frames ENU/FLU, 9 testes numéricos (incluindo SciPy e consistência com o planar), controlador geométrico, seguidor de portões clássico | ~2 min | 🧪 |
| 7 | [`07_quadrotor_3d_alvo_ppo`](notebooks/07_quadrotor_3d_alvo_ppo.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/07_quadrotor_3d_alvo_ppo.ipynb) | PPO no quadrotor 3D: observação com matriz de rotação, checkpoints e Google Drive, waypoints, teste fora da distribuição | ~25 min | 🧪 |
| 8 | [`08_corrida_3d_quadrotor`](notebooks/08_corrida_3d_quadrotor.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/08_corrida_3d_quadrotor.ipynb) | Corrida 3D com quadrotor: *curriculum* de abertura dos portões, retomada de treino, comparação com o controlador clássico, fantasmas 3D com atitude | ~40–60 min | 🧪 |
| **Parte C: GPU** | | | | |
| 9 | [`09_gpu_corrida_massiva`](notebooks/09_gpu_corrida_massiva.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquecorneau/dronerl/blob/main/notebooks/09_gpu_corrida_massiva.ipynb) | A corrida da Etapa 8 com **16 mil quadrotores simulados juntos na GPU** (PyTorch, provado idêntico ao simulador numpy), benchmark CPU vs GPU, PPO escrito do zero com tudo na GPU (KL adaptativo, bootstrap no truncamento), enxame 3D | ~30 min (GPU T4) | 🧪 |
| **Próximas** | | | | |
| 10 | `10_avaliacao_e_comparacao` | PPO vs SAC, métricas de tempo de volta | | 🔜 |
| 11 | `11_robustez` | Domain randomization (massa, arrasto, latência, ruído de sensor) e pistas aleatórias | | 🔜 |

✅ validado com treino completo · 🧪 física, ambientes e controladores clássicos testados (veja `tests/`);
hiperparâmetros de treino ainda por validar num treino completo no Colab · 🔜 planejado

Os tempos são estimativas para o runtime padrão do Colab. As Etapas 1–8 usam SB3 com ambientes numpy e MLPs pequenas,
que treinam **mais rápido na CPU** que na GPU. A Etapa 9 muda a arquitetura (simulação e PPO inteiros em PyTorch)
justamente para aproveitar a GPU: use o runtime **GPU T4**.

### Como as etapas se conectam

Cada notebook **escreve e explica** o conceito novo da etapa. As versões finais ficam no pacote `dronerl`
(nesta pasta), que os notebooks seguintes importam. No Colab ele é instalado direto do GitHub pela primeira célula.

| Módulo | Conteúdo |
|---|---|
| `dronerl.physics` | ponto de massa (1D/2D/3D), quadrotor planar, quaternions, quadrotor 3D com CTBR |
| `dronerl.tracks` | portões 2D/3D, `gate_crossing`, pistas (elipse 2D, elipse 3D, sequências aleatórias) |
| `dronerl.envs` | `PointMassGoTo`, `PointMassRace`, `PlanarQuadGoTo`, `QuadGoTo3D`, `QuadRace3D`, `run_episode` |
| `dronerl.controllers` | linhas de base clássicas: PD, cascata planar, controlador geométrico 3D, seguidores de portões |
| `dronerl.training` | atalhos do SB3 (vetorização, PPO, `EvalCallback`, avaliação comparativa) |
| `dronerl.viz` | gráficos e animações 2D, do quadrotor planar e 3D com atitude |
| `dronerl.configs` | configuração padrão de cada etapa |
| `dronerl.gpu_env` | `VecQuadRace3D`: N quadrotores em lote na GPU (PyTorch), idêntico ao `QuadRace3D` |
| `dronerl.gpu_ppo` | PPO em PyTorch puro com rollout/GAE/atualização na GPU, avaliação e exportação para numpy |

## Como rodar

### No Google Colab (recomendado para treinar)

Clique no badge da etapa. A primeira célula instala as dependências e o pacote `dronerl`.
Para os treinos longos (Etapas 7 e 8) use `SAVE_TO_DRIVE = True` para não perder resultados se a sessão cair.

### Localmente, com ambiente virtual

```bash
git clone https://github.com/henriquecorneau/dronerl.git
cd dronerl
python3.12 -m venv .venv          # ou: uv venv --python 3.12 .venv
source .venv/bin/activate
pip install -r requirements.txt   # inclui o pacote dronerl em modo editável
pytest tests                      # física, pistas, ambientes, controladores e GPU vs numpy
jupyter lab
```

> O PyTorch ainda não publica wheels para Python muito novo. Use Python 3.10 a 3.12.
> Para baixar o PyTorch só com CPU (bem menor), instale-o antes com
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Estrutura

```
dronerl/
├── assets/             # GIFs usados no README
├── dronerl/            # pacote com o código das etapas (importado pelos notebooks)
├── notebooks/          # uma etapa por notebook (01 a 09)
├── tests/              # testes de física, pistas, ambientes e controladores clássicos
├── pyproject.toml
├── requirements.txt
└── runs/               # (gerado) logs do TensorBoard e modelos salvos, ignorado pelo git
```

## Referências

- Song, Y. et al. *Autonomous Drone Racing with Deep Reinforcement Learning*, IROS 2021.
- Kaufmann, E. et al. *A Benchmark Comparison of Learned Control Policies for Agile Quadrotor Flight*, ICRA 2022.
- Kaufmann, E. et al. *Champion-level drone racing using deep reinforcement learning*, Nature 2023.
- Lee, T., Leok, M., McClamroch, N. H. *Geometric tracking control of a quadrotor UAV on SE(3)*, CDC 2010.
- Mellinger, D., Kumar, V. *Minimum snap trajectory generation and control for quadrotors*, ICRA 2011.
- Schulman, J. et al. *Proximal Policy Optimization Algorithms*, 2017.
- [Spinning Up in Deep RL (OpenAI)](https://spinningup.openai.com/), uma boa introdução teórica.
