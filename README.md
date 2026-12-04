# Ewaluacja zaawansowanych metod optymalizacji stochastycznej w uczeniu maszynowym i uczeniu ze wzmacnianiem

Repozytorium pracy magisterskiej poświęconej samodzielnej implementacji (w środowisku **PyTorch**) oraz empirycznej ewaluacji zaawansowanych metod optymalizacji stochastycznej — w szczególności wariantów **stochastycznego L-BFGS**, **stochastycznych gradientów sprzężonych (SCG)** oraz **metod przeszukiwania w kierunku (Stochastic Line Search, SLS)** — w zadaniach uczenia nadzorowanego (regresja, klasyfikacja obrazów) oraz uczenia ze wzmacnianiem (**DQN**, **A2C** w Gymnasium i Atari).

---

## Struktura repozytorium

```text
Magisterka/
├── README.md                      # Opis projektu, literatury i architektury repozytorium
├── README2.md                     # Skrócony przewodnik: przegląd kodu, oczekiwane wyniki (hipotezy) i plan rozdziałów
├── pyproject.toml                 # Konfiguracja pakietu `stoch_opt` i zależności (PyTorch, Gymnasium, pytest)
├── .gitignore                     # Reguły ignorowania danych, checkpointów, logów i plików tymczasowych
│
├── docs/                          # Dokumentacja projektowa, notatki i gotowe wyniki (tabele + wykresy)
│   ├── Rozmowa_z_promotorem.txt   # Notatka/transkrypcja ze wstępnych ustaleń z promotorem
│   ├── notes/                     # Notatki matematyczne, plan pracy, podsumowania konsultacji
│   └── results/                   # Gotowe tabele (`tables/*.md,*.csv`) i wykresy akademickie (`figures/*.png,*.pdf`)
│
├── papers/                        # Literatura naukowa (PDF)
│   ├── core/                      # 5 głównych artykułów będących podstawą implementacji
│   └── reference/                 # 4 artykuły referencyjne (blueprint DQN L-BFGS, SLS, TRPO, RL)
│
├── src/
│   └── stoch_opt/                 # Główny pakiet Pythona (własne implementacje w PyTorch)
│       ├── optimizers/            # Podklasy `torch.optim.Optimizer` (Prox-DLmLBFGS, mL-BFGS, MBCG-DP, SCG, PoNoS/SLS, MultiBatchLBFGS)
│       ├── line_search/           # Współdzielone mechanizmy SLS (Armijo backtracking, Zhang–Hager PoNoS, krok Polaka/SPS, Wolfe)
│       ├── sampling/              # Dynamic Sampling (estymator wariancji S_k) oraz Data Persistency Sampler (50% overlap)
│       ├── proximal/              # Opcjonalny człon regularyzujący L1: solwer FISTA + zwarta reprezentacja macierzy B_k
│       ├── models/                # Architektury testowe (regresja logistyczna, MLP Swish/ReLU, CNN, sieci DQN/A2C)
│       ├── tasks/
│       │   ├── supervised/        # Pętle treningowe dla LIBSVM (reprodukcja), regresji, MNIST, Fashion-MNIST, CIFAR-10
│       │   └── rl/                # Agenci DQN i A2C + wrappery Atari (`envs.py`: 84×84×4, bufor uint8)
│       └── utils/                 # Ustawianie seedów, logowanie metryk (epoki / IFO / czas zegarowy), wykresy
│
├── configs/                       # Pliki konfiguracyjne YAML dla powtarzalnych eksperymentów
│   ├── reproduction/              # Konfiguracje odtwarzające eksperymenty z Zhang & Li (2025)
│   ├── supervised/                # Eksperymenty ML i badania ablacyjne (SLS, dynamic sampling, L1, Swish vs ReLU)
│   └── rl/                        # Eksperymenty DQN / A2C (CartPole, MountainCar, LunarLander, Atari Pong/Breakout)
│
├── scripts/                       # Skrypty CLI (`run_supervised.py`, `run_rl.py`, `run_benchmark.py`, `plot_results.py`)
├── tests/                         # 45 testów jednostkowych i sanity checks (`pytest`)
├── notebooks/                     # Gotowy notatnik GPU pod Google Colab (`run_on_gpu_colab.ipynb`)
├── data/                          # Pobierane zbiory danych (ignorowane przez Git)
└── results/                       # Surowe logi per przebieg z `run_benchmark.py` (ignorowane przez Git)
```

---

## Literatura w repozytorium

### Rdzeń implementacji (`papers/core/`)

| Plik | Publikacja | Algorytm / rola w pracy |
| :--- | :--- | :--- |
| `zhang_li_2025_prox_dlsqn.pdf` | Zhang & Li (2025), *J. Sci. Comput.* | **Filar główny (od promotora):** `Prox-DLmLBFGS` — zmodyfikowany `SmLBFGS` + dynamiczne zwiększanie paczki + Armijo SLS + opcjonalny człon proksymalny L1 (FISTA). |
| `lapucci_pucci_2026_mbcg_dp.pdf` | Lapucci & Pucci (2026), *COAP* (arXiv v4) | **Stochastic Nonlinear CG + SLS:** `MBCG-DP` (`MBCG_FR`) — nieliniowe gradienty sprzężone (FR/PPR/HS) na stałym batchu z 50% nakładką paczek (`data persistency`) i niemonotonicznym Armijo. |
| `galli_rauhut_schmidt_2023_ponos.pdf` | Galli, Rauhut & Schmidt (2023), *NeurIPS* (pełne arXiv v2 z dodatkami A–E) | **Stochastic Line Search na stałym batchu:** `PoNoS` (oraz `PoNoS_prec`) — niemonotoniczny Armijo SLS (Zhang–Hager) z inicjalizacją Polaka i szybkim resetem backtrackingu (dla `xi=0` odtwarza monotoniczny SLS). |
| `niu_et_al_2023_ml_bfgs.pdf` | Niu et al. (2023), *TMLR* | **Nowoczesny stałobatchowy L-BFGS:** `mL-BFGS` — blokowo-diagonalny L-BFGS wygładzający krzywiznę przez EMA przy jednym przebiegu `backward` (kontrapunkt dla `SmLBFGS`, dobrze skalujący się do CNN i RL). |
| `sato_izumi_iiduka_2024_scg.pdf` | Sato, Izumi & Iiduka (2024), *JMLR* | **Lekki SCG dla głębokich CNN i A2C:** `SCGAdam` / `SCGAMSGrad` — skalowany kierunek sprzężony o koszcie 1× `backward`, uzupełniający rodzinę CG w zadaniach on-policy RL. |

### Artykuły referencyjne (`papers/reference/`)

| Plik | Publikacja | Rola w pracy |
| :--- | :--- | :--- |
| `rafati_marcia_2019_dqn_lbfgs.pdf` | Rafati & Marcia (2019), *arXiv* | Praktyczny wzorzec adaptacji Multi-Batch L-BFGS + line search do **DQN na grach Atari** (nakładka paczek i zamrażanie celów TD). |
| `vaswani_et_al_2019_painless_sls.pdf` | Vaswani et al. (2019), *NeurIPS* | Fundament teorii monotonicznego Armijo SLS (`SGD+Armijo`) na stałym batchu — baza porównawcza dla `PoNoS`. |
| `schulman_et_al_2015_trpo.pdf` | Schulman et al. (2015), *ICML* | Klasyk metod II rzędu (CG + backtracking line search z ograniczeniem KL) w uczeniu ze wzmacnianiem — kontekst teoretyczny dla A2C. |
| `sharifnassab_et_al_2026_intentional_updates.pdf` | Sharifnassab et al. (2026), *arXiv/ICML* | Najnowszy kontekst badawczy w RL (funkcyjna kontrola kroku w streaming RL jako alternatywa dla pętli backtrackingu). |

---

## Planowane etapy realizacji

1. **Testy matematyczne i sanity checks (`tests/`):** weryfikacja `SmLBFGS`, `mL-BFGS`, `PoNoS/SLS`, `MBCG-DP`, `SCG` oraz solwera `FISTA` na deterministycznych funkcjach kwadratowych i funkcji Rosenbrocka.
2. **Reprodukcja artykułu bazowego (`configs/reproduction/`):** odtworzenie eksperymentów z Zhang & Li (2025) na zbiorach LIBSVM (`w8a`, `ijcnn1`, `rcv1.binary`) oraz MLP (Swish + L1) na MNIST.
3. **Ewaluacja w uczeniu nadzorowanym (`configs/supervised/`):** porównanie wszystkich metod z `SGD+Momentum`, `Adam` i `AdamW` (regresja, MNIST, Fashion-MNIST, lekki CNN) wraz z ablacjami (wrażliwość na `lr`, dynamic sampling, regularyzacja proksymalna L1, Swish vs ReLU).
4. **Adaptacja i ewaluacja w Deep RL (`configs/rl/`):** podmiana optymalizatorów w **DQN** i **A2C** (Gymnasium: `CartPole`, `MountainCar`/`LunarLander`, a następnie wybrane gry **Atari**), z porównaniem względem `Adam` i `RMSProp`.
5. **Analiza wieloosiowa (`notebooks/`):** zestawienie wyników dla wielu losowych ziaren (seeds) na trzech osiach: epoki/kroki środowiska, liczba wywołań gradientu (IFO) oraz rzeczywisty czas wykonania (wall-clock time).

---

## Instalacja środowiska (lokalnie)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,rl]"
pytest
```
