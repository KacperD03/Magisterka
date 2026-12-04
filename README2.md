# Przewodnik po pracy magisterskiej: kod, oczekiwane wyniki i plan rozdziałów (`README2`)

> **Cel tego dokumentu:** Proste, szybkie podsumowanie „co już jest w kodzie”, „jakich wyników się spodziewamy” oraz „co dokładnie znajdzie się w każdym rozdziale pracy magisterskiej” (który artykuł i które wyniki gdzie trafią).

---

## 1. Co już zostało zaimplementowane w repozytorium?

Wszystkie główne algorytmy z `papers/core/` (oraz wzorzec DQN L-BFGS i klasyczny SLS z `papers/reference/`) są już zakodowane od zera w PyTorch jako podklasy `torch.optim.Optimizer`:

| Algorytm (nazwa w kodzie) | Plik w `src/stoch_opt/` | Artykuł źródłowy | Co robi w skrócie |
| :--- | :--- | :--- | :--- |
| **`ProxDLmLBFGS`** (`prox_dlmlbfgs`, `dlmlbfgs`, `dmlbfgs`, `smlbfgs`) | `optimizers/prox_dlsqn.py` + `proximal/fista.py` + `sampling/dynamic_sampling.py` | `zhang_li_2025_prox_dlsqn.pdf` (**filar od promotora**) | Zmodyfikowany stochastyczny L-BFGS (`SmLBFGS`, modyfikacja Li–Fukushimy) + dynamiczny wzrost paczki (`S_k`) + backtracking Armijo SLS + opcjonalna regularyzacja L1 (FISTA + zwarta macierz `B_k`). |
| **`PoNoS`** (`ponos`, `ponos_prec`) | `optimizers/ponos.py` + `line_search/armijo.py` | `galli_rauhut_schmidt_2023_ponos.pdf` (pełne 41 str. z dodatkami) | Niemonotoniczny Armijo SLS (Zhang–Hager, `xi=1.0`, `c=0.5`, `delta=0.5`) + krok Polaka (`c_p=0.1`) + reset licznika cofnięć (prawie zero ekstra forwardów). Obsługuje też wariant `PoNoS_prec`. |
| **`ArmijoSLS`** (`sls`) | `optimizers/ponos.py` + `line_search/armijo.py` | `vaswani_et_al_2019_painless_sls.pdf` | Klasyczny monotoniczny Armijo SLS na stałym batchu (`xi=0`, reguła resetu `opt=0,1,2`). |
| **`MBCGDP`** (`mbcg_dp`) | `optimizers/mbcg_dp.py` + `sampling/overlap_sampler.py` | `lapucci_pucci_2026_mbcg_dp.pdf` | Nieliniowe stochastyczne gradienty sprzężone (`FR` / `PPR` / `HS`) na stałym batchu z 50% nakładką (`data persistency`), krokiem SPS i niemonotonicznym Armijo. Dwa pół-batchowe `backward` = brak dodatkowego kosztu gradientu. |
| **`mLBFGS`** (`ml_bfgs`) | `optimizers/ml_bfgs.py` | `niu_et_al_2023_ml_bfgs.pdf` | Blokowy L-BFGS wygładzający krzywiznę przez EMA (aktualizacja co `T` kroków z adaptacyjnym tłumieniem) — **tylko 1× `backward`**, brak line search. |
| **`SCG`** (`scg_adam`, `scg_amsgrad`, `scg_rmsprop`) | `optimizers/scg.py` | `sato_izumi_iiduka_2024_scg.pdf` | Skalowany kierunek sprzężony (`G_n = (1+gamma)g_n - delta*G_{n-1}`) wbudowany w Adam/AMSGrad/RMSProp — koszt jak zwykły Adam (1× `backward`), działa stabilnie również w A2C i CNN. |
| **`MultiBatchLBFGS`** (`multibatch_lbfgs`) | `optimizers/multibatch_lbfgs.py` + `sampling/overlap_sampler.py` | `rafati_marcia_2019_dqn_lbfgs.pdf` | Multi-Batch L-BFGS z nakładką `O_k`, ostrożnym pomijaniem złej krzywizny i line search Armijo/Wolfe z podłogą `alpha_min=0.1` — gotowy wzorzec pod DQN. |
| **Baseline'y** (`sgd`, `adam`, `adamw`, `rmsprop`) | `optimizers/factory.py` | Standardowe w PyTorch | Punkty odniesienia do wszystkich eksperymentów ML i RL. |

Gotowe są także:
* **Modele:** `LinearBinaryClassifier` (straty z równ. 5.1–5.2 Zhang & Li), `RegressionMLP`, `MNISTSwishMLP` (784→128→64→10), `SmallCNN` (bez BatchNorm), `QNetworkMLP`, `ActorCriticMLP`, `NatureCNN`, `ActorCriticCNN`.
* **Pętle treningowe i CLI:** `scripts/run_supervised.py` (obsługuje wszystkie 4 protokoły kroków i loguje 3 osie: epoki, IFO, czas zegarowy) oraz `scripts/run_rl.py` (DQN/Double DQN z zamrażaniem celów TD i resetem krzywizny + A2C z GAE).
* **Testy jednostkowe:** `tests/` (sprawdzają matematykę `B_k`/FISTA, próbkowanie, zbieżność wszystkich 6 rodzin na funkcji kwadratowej i Rosenbrocka oraz przebiegi end-to-end na ML i CartPole).

---

## 2. Oczekiwane wyniki (HIPOTEZY PRZED EKSPERYMENTAMI)

> **WAŻNE OZNACZENIE:** Wszystkie wartości i rankingi w poniższych tabelach to **OCZEKIWANE WYNIKI (hipotezy badawcze)** sformułowane na podstawie teorii i publikacji źródłowych — **NIE są to jeszcze zmierzone wyniki eksperymentów**. W trakcie badań w Rozdziale 5 zweryfikujesz, które z tych hipotez się potwierdzą, a gdzie rzeczywiste pomiary zaskoczą!

### Tabela A — Oczekiwane cechy i zachowanie metod (przekrój ogólny — OCZEKIWANE)

| Metoda | Koszt 1 kroku (względem SGD/Adam) | Wrażliwość na wybór `lr` *(oczekiwana)* | Zbieżność epokowa / próbkowa *(oczekiwana)* | Czas zegarowy wall-clock *(oczekiwany)* | Stabilność w RL: DQN / A2C *(oczekiwana)* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SGD + Momentum** | `1×` (baza) | Wysoka (wymaga strojenia) | Średnia | Bardzo szybki | Słaba (DQN/A2C) |
| **Adam / AdamW / RMSProp** | `1×` | Średnia (dość stabilny) | Wysoka | **Bardzo szybki (baza)** | **Bardzo wysoka (standard RL)** |
| **Prox-DLmLBFGS** *(Zhang & Li)* | `2.5–5×` (2× bwd + LS + `S_k` + ew. FISTA) | **Bardzo niska** (SLS sam dobiera krok) | **Bardzo wysoka** (regresja, LIBSVM, MLP) | Średni na małych modelach; **wolny na CNN** | Niska bez limitu `N_max`; średnia w DQN z resetem |
| **PoNoS** *(Galli et al.)* | `~1.3×` (często 0 cofnięć) | **Bardzo niska** (krok Polaka + LS) | **Bardzo wysoka** (MNIST, Fashion-MNIST, CNN) | **Bardzo szybki** (często bije Adama) | Średnia–Wysoka w DQN (MSE≥0); Średnia w A2C (bez Polaka) |
| **ArmijoSLS** *(Vaswani et al.)* | `~1.6–2×` | Niska | Wysoka (słabsza niż PoNoS) | Szybki–Średni | Niska–Średnia (brak interpolacji tnie krok) |
| **MBCG-DP** *(Lapucci & Pucci)* | `~1.4–1.8×` (2× pół-bwd + LS) | **Bardzo niska** (SPS + LS) | **Bardzo wysoka** (klasyfikacja, MLP/CNN) | Szybki (konkurencyjny wobec PoNoS) | Średnia–Wysoka w DQN (50% overlap); Słaba w A2C |
| **mL-BFGS** *(Niu et al.)* | `~1.05×` (tylko 1× bwd!) | Średnia (wymaga `lr` + `T`) | Wysoka (szczególnie na CNN) | **Bardzo szybki** (jak Adam/SGD) | **Wysoka w DQN i A2C** (EMA tłumi szum) |
| **SCG-Adam / AMSGrad** *(Sato et al.)* | `~1.05×` (tylko 1× bwd!) | Średnia (jak Adam) | Wysoka (nieco szybszy spadek straty niż Adam) | **Bardzo szybki** (jak Adam) | **Bardzo wysoka w DQN i A2C** |
| **MultiBatchLBFGS** *(Rafati & Marcia)* | `~2–3×` (2× bwd + LS) | Niska–Średnia | Średnia–Wysoka w DQN (przy większych paczkach) | Wolniejszy od Adama/mL-BFGS | Średnia–Wysoka w DQN; Słaba w A2C |

### Tabela B — Oczekiwane wyniki w poszczególnych blokach eksperymentalnych (HIPOTEZY — OCZEKIWANE)

| Blok eksperymentów | Zadanie / środowisko | Oczekiwany lider (epoki / kroki środowiska) *(OCZEKIWANE)* | Oczekiwany lider (czas zegarowy wall-clock) *(OCZEKIWANE)* | Oczekiwane obserwacje liczbowe / jakościowe *(OCZEKIWANE)* |
| :--- | :--- | :--- | :--- | :--- |
| **1. Reprodukcja Zhang & Li (2025)** | LIBSVM (`w8a`, `ijcnn1`, `rcv1.binary`, strata wypukła i niewypukła + L1) | `Prox-DLmLBFGS` | `Prox-DLmLBFGS` / `MBCG-DP` | Odtworzenie wyników z Rys. 1–4 i 10–13: `Prox-DLmLBFGS` osiąga najniższą lukę straty, jest odporny na dobór `alpha_init`, a paczka `N_k` rośnie umiarkowanie (ok. `0.01 N`). |
| **1. Reprodukcja Zhang & Li (2025)** | MNIST — 3-warstwowy MLP (Swish + L1) | `Prox-DLmLBFGS`, `PoNoS`, `MBCG-DP` | `PoNoS`, `SCG-Adam`, `Adam` | Dokładność testowa ok. `97.5–98.2%` dla czołowych metod; `Prox-DLmLBFGS` stabilniejszy od `Prox-SGD` i nie wybucha do `NaN` dla dużego `alpha_init=5`. |
| **2. Supervised ML (Regresja i CV)** | California Housing (`RegressionMLP`), Fashion-MNIST (`SmallCNN`), opcj. CIFAR-10 | `PoNoS` / `MBCG-DP` / `mL-BFGS` | `PoNoS` / `mL-BFGS` / `Adam` | Na Fashion-MNIST CNN: accuracy ok. `89–92%`; `PoNoS` i `MBCG-DP` bez ręcznego strojenia `lr` dorównują lub przewyższają strojonego `Adama`; `Prox-DLmLBFGS` z `Dynamic Sampling` traci w czasie zegarowym przez koszt `S_k` i 2× `backward`. |
| **2. Ablacje ML** | (a) Wrażliwość na `lr`, (b) L1 FISTA vs `h=0`, (c) `Swish` vs `ReLU` | (a) `PoNoS`, `MBCG-DP`, `DLmLBFGS` | (b) `DLmLBFGS` szybszy niż `Prox-DLmLBFGS` | (a) Adam/SGD załamują się dla `lr >= 0.5`, metody SLS dalej zbieżne; (b) L1 FISTA zwiększa rzadkość wag kosztem ~20–40% narzutu czasu; (c) metody L-BFGS działają stabilniej na gładkim `Swish` niż na `ReLU`. |
| **3. Deep RL — klasyczne (Gymnasium)** | `CartPole-v1`, `MountainCar-v0` (z shapingiem), `LunarLander-v3` (DQN i A2C) | DQN: `Adam`, `SCG-Adam`, `mL-BFGS`, `PoNoS` <br> A2C: `Adam`, `SCG-Adam`, `RMSProp`, `mL-BFGS` | `Adam`, `SCG-Adam`, `mL-BFGS` | `CartPole-v1` rozwiązane (`>= 450–500` pkt) przez większość metod; na `LunarLander-v3` (`>= 200` pkt) wyraźne zróżnicowanie: metody z 1× backward (`SCG`, `mL-BFGS`, `Adam`) stabilniejsze niż klasyczny Armijo SLS (`Vaswani`) i `Prox-DLmLBFGS`; reset historii L-BFGS przy synchronizacji target network wyraźnie poprawia stabilność DQN. |
| **4. Deep RL — skalowalność (Atari)** | `ALE/Pong-v5` (i opcjonalnie `ALE/Breakout-v5`), `NatureCNN` (DQN / A2C) | `Adam` / `RMSProp` / `SCG-Adam` / `mL-BFGS` | `Adam` / `RMSProp` / `SCG-Adam` | Najważniejszy wniosek badawczy pracy: na dużym CNN i niestacjonarnym Atari pełne metody II rzędu z line search (`Prox-DLmLBFGS`, `MultiBatchLBFGS`) są znacznie wolniejsze zegarowo i bardziej wrażliwe na szum celów TD, natomiast lekkie rozwinięcia stałobatchowe (`mL-BFGS`, `SCG-Adam`, `PoNoS`) potrafią dotrzymać kroku `Adam`/`RMSProp` lub lokalnie przyspieszyć uczenie. |

---

## 2b. Zmierzone wyniki eksperymentów z maszyny wirtualnej (CPU) vs hipotezy

> **Środowisko pomiarowe:** Poniższe liczby to **rzeczywiste, zmierzone wyniki** uzyskane na maszynie wirtualnej CPU (2 rdzenie, 7,8 GB RAM, bez GPU) w ramach pakietu `stoch_opt` (`45/45` testów jednostkowych zaliczonych). Wszystkie pełne tabele (`średnia ± odch. std.`) zapisano w `docs/results/tables/`, a 14 gotowych wykresów akademickich (`.png` + wektorowe `.pdf`, osie: epoki/kroki, IFO, czas zegarowy) w `docs/results/figures/`.
>
> **Co zostało do uruchomienia na GPU (Google Colab):** ciężkie sieci konwolucyjne (`Fashion-MNIST SmallCNN`, `CIFAR-10 SmallCNN`), pełny 50-epokowy bieg `MNIST 60k` oraz długie treningi Atari (`ALE/Pong-v5` i `ALE/Breakout-v5`, 400 tys. kroków) — wszystko spakowane w gotowym notatniku `notebooks/run_on_gpu_colab.ipynb` z automatycznym wznawianiem na Google Drive.

### Tabela C — Podsumowanie zmierzonych wyników (CPU VM, średnia ± odch. std. z 3 seedów)

| Zestaw (plik tabeli w `docs/results/tables/`) | Konfiguracja CPU | Najlepsza metoda (metryka główna) | Wynik baseline'ów (`SGD` / `Adam` / `RMSProp`) | Kluczowy wniosek (weryfikacja hipotez) |
| :--- | :--- | :--- | :--- | :--- |
| **Sanity checks** (`sanity_summary.md`) | Kwadratowa (`cond=50`, `d=20`) + Rosenbrock 2D | `DLmLBFGS`: **`2.58e-12`** (quad) i **`1.48e-12`** (Rosenbrock); `MBCG-DP`: **`4.27e-3`** (Rosenbrock) | `SGD`: `1.36e-2` / `0.102`; `Adam`: `3.27e-2` / `2.629` | **Potwierdzona:** poprawna superliniowa zbieżność metod II rzędu i sprzężonych na zadaniach deterministycznych (`ch4_sanity_checks.png`). |
| **Regresja: California Housing** (`regression_summary.md`) | `RegressionMLP` (Swish), 20 epok × 3 seedy | **`ArmijoSLS`**: Test MSE = **`0.2548 ± 0.0016`** (best `0.2541`) w `10.35s` | `Adam`: `0.2591 ± 0.0025` (`9.87s`); `SCG-Adam`: `0.2619`; `SGD`: `0.2635` | **Niespodzianka naukowa:** na zaszumionej regresji bez interpolacji (`f* ≈ 0.25 > 0`) monotoniczny `ArmijoSLS` bije `Adama`, natomiast `PoNoS` (`0.2979`, best `0.2593`) i `MBCG-DP` (`0.3548`) oscylują przez założenie `f*=0` kroku Polaka/SPS. `Prox-DLmLBFGS` uzyskał **`15.5%`** rzadkości wag (`0.2715`, `57.0s`). |
| **LIBSVM: `ijcnn1` & `w8a`** (`libsvm_summary.md`) | Reprodukcja Zhang & Li 5.1 (`bias=False`), 10 epok × 3 seedy | `ijcnn1` logistic: **`Prox-DLmLBFGS`** acc **`92.16%`** (best `92.80%`), **`PoNoS`** najniższy test loss `0.2110` (`3.22s`); `ijcnn1` sigmoid: `Adam` **`93.75%`**, `SCG-Adam` `91.46%`; `w8a` (pułap Bayesa bez biasu ~90.7%): `Adam` `90.64%`, `SCG-Adam` `90.61%`, `mL-BFGS` `90.51%`, `Prox-DLmLBFGS` `90.50%` | `SGD`: `92.08%` (`ijcnn1` log.), `90.50%` (`ijcnn1` sig.), `90.17–90.42%` (`w8a`) | **Częściowo potwierdzona:** `Prox-DLmLBFGS` wygrywa dokładnością na wypukłym `ijcnn1`, ale jest ~8× wolniejszy zegarowo (`25.1s` vs `3.2s` `PoNoS` i `2.7s` `Adam`). Na niezbalansowanym niewypukłym `ijcnn1` (90.5% klasy większościowej) diagonalne skalowanie `Adam`/`SCG-Adam` szybciej ucieka z płaskiego plateau. |
| **MNIST MLP (Swish)** (`mnist_summary.md`) | Podzbiór 20k × 10 epok × 3 seedy *(pełne 60k × 50 w Colabie)* | **`MBCG-DP`**: acc **`96.97 ± 0.08%`** (train loss `0.0033`, `14.6s`); **`PoNoS`**: **`96.88 ± 0.31%`** (`5.69s`); **`ArmijoSLS`**: **`96.79%`** (najniższy test loss `0.1117`, `5.15s`); `Prox-DLmLBFGS`: `96.64%` (`196.9s`) | `SGD+Mom` (strojony): **`97.11 ± 0.01%`** (`3.67s`); `Adam`/`AdamW`: `96.58%` (`4.4s`); `SCG-Adam`: `96.44%` (`4.75s`) | **Mocno potwierdzona:** wszystkie 4 metody z line search (`MBCG-DP`, `PoNoS`, `ArmijoSLS`, `Prox-DLmLBFGS`) **pokonały `Adama` bez ręcznego strojenia `lr`**! `PoNoS` i `ArmijoSLS` kosztowały zaledwie `1.2–1.3×` czasu `Adama`, podczas gdy pełny `Prox-DLmLBFGS` (FISTA + `vmap`) kosztował `~44×` czasu `Adama`. |
| **Ablacje MNIST** (`mnist_ablations_summary.md`) | Podzbiór 10k × 8 epok (LR: `{1e-3..5.0}`, `Swish` vs `ReLU`, `L1`: `{0, 1e-5, 1e-4}`) | (a) LR: **`MBCG-DP` (`95.1–95.5%`)**, **`PoNoS` (`93.0–95.2%`)**, **`DLmLBFGS` (`87.8–94.1%`)** stabilne aż do `5.0`; (b) `Swish` vs `ReLU`: `DLmLBFGS` **`+2.23 pp`**, `mL-BFGS` **`+1.59 pp`** na `Swish`; (c) `L1=1e-4`: rzadkość wag wzrosła **33×** (`0.26% → 8.47%`) przy spadku acc o zaledwie `0.13 pp` (`94.42% → 94.29%`) | `Adam` załamuje się do **`10.3%`** już od `lr=0.1`; `SGD` wybucha do **`NaN`** od `lr=1.0` | **100% potwierdzona (flagowe wykresy do Rozdziału 5):** idealne potwierdzenie przewagi SLS nad `Adam`/`SGD` pod kątem odporności na `lr`, wpływu gładkości `Swish` na metody quasi-Newtona oraz skuteczności operatora proksymalnego FISTA (`ch5_ablation_*.png`). |
| **RL: CartPole-v1 (DQN)** (`rl_cartpole_dqn_summary.md`) | Double DQN, 15k kroków × 3 seedy | **`ArmijoSLS`**: last **`325.2 ± 30.5`**, best MA-10 **`391.5 ± 29.7`** (`12.2s`); **`DLmLBFGS`**: **`240.5 ± 7.2`** (best `300.7`); **`SCG-Adam`**: **`234.2 ± 25.6`** (best `274.5`); **`PoNoS`**: best **`326.1 ± 69.4`** | `RMSProp`: `215.1` (best `264.3`); `Adam`: `182.9` (best `253.8`, `11.2s`) | **Zaskakująco dobry wynik SLS/L-BFGS w off-policy DQN:** z zamrażaniem celów TD i resetem krzywizny `ArmijoSLS`, `DLmLBFGS` i `SCG-Adam` wyraźnie pobiły `Adama` i `RMSProp`! `MultiBatch L-BFGS` miał wysoką wariancję między seedami (`139.4 ± 115.1`). |
| **RL: CartPole-v1 (A2C)** (`rl_cartpole_a2c_summary.md`) | On-policy A2C (GAE), 15k kroków × 3 seedy | **`RMSProp`**: best MA-10 **`145.1 ± 12.1`**; **`Adam`**: **`108.8 ± 6.6`**; **`SCG-Adam`**: **`106.2 ± 4.1`** | Metody SLS / L-BFGS (`PoNoS`, `SLS`, `mL-BFGS`, `DLmLBFGS`): utknęły w okolicach `25–63` pkt | **Kluczowy kontrast DQN vs A2C:** w on-policy A2C (wysoka wariancja gradientu polityki i nieograniczona z dołu strata aktora) metody SLS/L-BFGS nie potrafią dobrać kroku na krótkim 20-krokowym rolloucie — wygrywają wyłącznie lekkie metody diagonalne (`RMSProp`, `Adam`, `SCG-Adam`), co bezpośrednio motywuje TRPO / region zaufania KL. |
| **RL: MountainCar-v0 (DQN)** (`rl_mountaincar_summary.md`) | Double DQN + energy shaping, 20k kroków × 3 seedy | **`MBCG-DP`**: best MA-10 **`-183.4 ± 14.4`** (szczyty **`-175.0`**); `Adam`: `-188.2 ± 2.4`; `SCG-Adam`: `-192.8 ± 7.1` | Pozostałe metody (`RMSProp`, `PoNoS`, `mL-BFGS`, `DLmLBFGS`): `~ -200` (brak ucieczki w 20k krokach) | W zadaniu z rzadką nagrodą `MBCG-DP` z 50% nakładką paczek i `Adam`/`SCG-Adam` jako jedyne przekroczyły próg wspinaczki w krótkim budżecie CPU. |
| **RL: LunarLander-v3 (DQN)** (`rl_lunarlander_summary.md`) | Double DQN (Box2D), 25k kroków × 3 seedy | **`MBCG-DP`**: last **`-78.8 ± 11.5`**, best MA-10 **`+0.3 ± 26.8`** (szczyt `+29.1`, `28.7s`); **`SCG-Adam`**: last **`-88.9`**, best **`-28.1`** (szczyt **`+34.4`**, `21.7s`); `DLmLBFGS`: best `-38.5`; `PoNoS`: best `-50.7` | `Adam`: `-98.0` (best `-66.1`, `20.5s`); `RMSProp`: `-107.5` (best `-61.7`); `mL-BFGS`: degradacja (`-274.9`) | **Świetny wynik dla pracy:** w trudniejszym środowisku Box2D `MBCG-DP` (#1) oraz lekki `SCG-Adam` (#2) jako jedyne osiągnęły dodatnie szczyty MA-10 w budżecie 25k kroków, wyprzedzając `Adama` i `RMSProp`. |
| **RL: Atari Pong (smoke)** (`rl_atari_smoke_summary.md`) | `ALE/Pong-v5` + `NatureCNN` (`84×84×4`), 400 kroków CPU | Poprawna weryfikacja pipeline'u dla `Adam`, `SCG-Adam`, `mL-BFGS`, `PoNoS` (`3.0–5.9s` / przebieg) | — | Pełny trening `400k` kroków przygotowany w `notebooks/run_on_gpu_colab.ipynb` (komórki 5 i 6). |

### Gdzie leżą gotowe pliki wyników w repozytorium?
* **Tabele (`Markdown` + `CSV`):** `docs/results/tables/` (10 zestawów: `sanity`, `regression`, `libsvm`, `mnist`, `mnist_ablations`, `rl_cartpole_dqn`, `rl_cartpole_a2c`, `rl_mountaincar`, `rl_lunarlander`, `rl_atari_smoke`).
* **Wykresy (`PNG` 220 DPI + wektorowe `PDF` do LaTeX/Worda):** `docs/results/figures/` (14 wykresów: `ch4_sanity_checks`, 4× `ch5_libsvm_*`, `ch5_regression_housing`, `ch5_mnist_mlp`, 3× `ch5_ablation_*`, 4× `ch5_rl_*`).

---

## 3. Plan pracy magisterskiej (typowy układ, krótko i prosto)

Poniżej masz gotowy szkic 6-rozdziałowej pracy magisterskiej (typowo ok. 60–80 stron) z dokładnym przypisaniem **gdzie używamy którego artykułu** i **gdzie trafiają które wyniki**.

### Rozdział 1. Wstęp *(~4–5 stron)*
* **Co tu jest:** Dlaczego optymalizacja w ML/RL to wciąż głównie SGD/Adam z ręcznym doborem `lr`, dlaczego przeniesienie L-BFGS / CG / Line Search z matematyki deterministycznej na mini-batche jest trudne, cel pracy, **3–4 pytania badawcze** (np. czy metody z SLS eliminują strojenie `lr`, kiedy narzut L-BFGS/SLS się opłaca w czasie zegarowym, jak przenieść je do niestacjonarnego DQN/A2C) oraz krótki opis struktury pracy.
* **Artykuły:** Krótkie nawiązania motywacyjne do wszystkich nurtów (szczególnie `zhang_li_2025`).

### Rozdział 2. Podstawy teoretyczne optymalizacji stochastycznej i uczenia ze wzmacnianiem *(~12–15 stron)*
* **Co tu jest:**
  * 2.1. Problem minimalizacji ryzyka empirycznego (ERM) i problemy złożone z regularyzacją proksymalną ($\psi(x) = f(x) + h(x)$).
  * 2.2. Metody I rzędu (SGD, Momentum, RMSProp, Adam/AdamW) — skrótowo jako punkt odniesienia.
  * 2.3. Optymalizacja deterministyczna wyższego rzędu i kierunkowa: idea **L-BFGS** (dwupętlowa rekurencja), **gradientów sprzężonych (CG)** (FR, PPR, HS) oraz **przeszukiwania w kierunku** (warunki Armijo i Wolfe'a) — oraz dlaczego psują się przy szumie mini-batchy.
  * 2.4. Specyfika optymalizacji w **Deep RL** (funkcje celu DQN i A2C, niestacjonarne cele Bellmana, brak skończonego zbioru danych `N`, wysoka wariancja gradientu polityki).
* **Artykuły użyte w tym rozdziale:**
  * `zhang_li_2025_prox_dlsqn.pdf` (sekcje 1–2: sformułowanie ERM + operator proksymalny + klasyczne cytowania Bottou/Nocedal/Wright).
  * `vaswani_et_al_2019_painless_sls.pdf` (warunek interpolacji i idea SLS w sieciach nadparametryzowanych).
  * `schulman_et_al_2015_trpo.pdf` oraz `sharifnassab_et_al_2026_intentional_updates.pdf` (kontekst teoretyczny RL: dlaczego zwykły krok euklidesowy zawodzi w politykach i TD — region zaufania KL vs funkcyjna kontrola kroku).

### Rozdział 3. Analiza wybranych zaawansowanych metod optymalizacji stochastycznej *(~14–16 stron)*
* **Co tu jest (serce części teoretycznej — po jednym podrozdziale na każdą badaną rodzinę):**
  * 3.1. **Stochastyczny L-BFGS z dynamicznym próbkowaniem i SLS — `Prox-DLmLBFGS`** (`zhang_li_2025_prox_dlsqn.pdf`): `SmLBFGS` (modyfikacja Li–Fukushimy), test wariancji `S_k`, Armijo SLS, podproblem FISTA + zwarta macierz `B_k`.
  * 3.2. **Stałobatchowe alternatywy L-BFGS — `mL-BFGS` i `Multi-Batch L-BFGS`** (`niu_et_al_2023_ml_bfgs.pdf` + `rafati_marcia_2019_dqn_lbfgs.pdf`): wygładzanie krzywizny przez EMA i blokowość vs nakładka `O_k` i ostrożne pomijanie.
  * 3.3. **Stochastyczne gradienty sprzężone — `MBCG-DP` i `SCG`** (`lapucci_pucci_2026_mbcg_dp.pdf` + `sato_izumi_iiduka_2024_scg.pdf`): 50% trwałość paczek z regułami FR/PPR/HS vs lekki skalowany kierunek sprzężony w Adam/AMSGrad.
  * 3.4. **Stochastyczne przeszukiwanie w kierunku — `ArmijoSLS` i `PoNoS`** (`vaswani_et_al_2019_painless_sls.pdf` + `galli_rauhut_schmidt_2023_ponos.pdf`): od monotonicznego Armijo do niemonotonicznego Zhang–Hager z krokiem Polaka i resetem cofnięć.
  * 3.5. **Autorska adaptacja metod do DQN i A2C**: granica $N \to \infty$ z limitem `N_max`, zamrażanie celów TD podczas backtrackingu, reset historii krzywizny przy synchronizacji sieci docelowej, wyłączenie kroku Polaka dla ujemnej straty aktora w A2C (z odniesieniem do `rafati_marcia_2019`, `schulman_et_al_2015`, `sharifnassab_et_al_2026`).
* **Tabela podsumowująca rozdział 3:** Zestawienie złożoności pamięciowej, liczby przebiegów `backward` i założeń wszystkich metod (podobna do Tabeli A powyżej).

### Rozdział 4. Projekt i implementacja biblioteki optymalizatorów w PyTorch *(~10–12 stron)*
* **Co tu jest:**
  * 4.1. Architektura pakietu `stoch_opt` (wspólny interfejs `torch.optim.Optimizer`, moduły `line_search`, `sampling`, `proximal`, fabryka eksperymentów YAML i runner `scripts/run_benchmark.py`).
  * 4.2. Kluczowe wyzwania inżynieryjne i ich rozwiązania: wektoryzacja per-sample gradients przez `torch.func.vmap`, bezpieczny krok FISTA przez metodę potęgową dla $\lambda_{\max}(B_k)$, dwa pół-batchowe `backward` w `MBCG-DP`, rezygnacja z `BatchNorm` na rzecz `GroupNorm`, bufor `uint8` i wrappery Atari `84×84×4` dla DQN/A2C.
  * 4.3. **Weryfikacja poprawności implementacji (Sanity Checks):**
    * **Gotowe wyniki:** `docs/results/figures/ch4_sanity_checks.pdf` + `docs/results/tables/sanity_summary.md` + `45/45` testów w `tests/` (zgodność `B_k` z dokładnością `O(1e-9)`, warunki KKT w FISTA).

### Rozdział 5. Badania eksperymentalne i analiza wyników *(~20–25 stron — najważniejszy rozdział pracy!)*
* **5.1. Metodologia badań:** opis sprzętu (CPU VM + Google Colab GPU T4), powtórzenia (3 seedy, `średnia ± odch. std.`), dobór hiperparametrów i **3 osie porównawcze** (epoki/kroki, IFO, czas zegarowy).
* **5.2. Reprodukcja artykułu bazowego (`zhang_li_2025`):**
  * **Gotowe wyniki CPU:** `docs/results/figures/ch5_libsvm_*.pdf` (`ijcnn1`, `w8a` — wypukła + niewypukła) + `ch5_mnist_mlp.pdf` (+ pełny bieg 60k × 50 epok w Colabie).
* **5.3. Ewaluacja w uczeniu nadzorowanym (ML) i ablacje:**
  * **Gotowe wyniki CPU:** `ch5_regression_housing.pdf` (California Housing), `ch5_ablation_lr_sensitivity.pdf`, `ch5_ablation_swish_vs_relu.pdf`, `ch5_ablation_l1_prox.pdf`.
  * **Do uzupełnienia z Colaba GPU:** `Fashion-MNIST SmallCNN` (`ch5_fashion_mnist_cnn.pdf`) oraz opcjonalnie `CIFAR-10 SmallCNN` (`ch5_cifar10_cnn.pdf`).
* **5.4. Ewaluacja w uczeniu ze wzmacnianiem — środowiska klasyczne (Gymnasium):**
  * **Gotowe wyniki CPU:** `ch5_rl_cartpole_dqn.pdf`, `ch5_rl_cartpole_a2c.pdf`, `ch5_rl_mountaincar_dqn.pdf`, `ch5_rl_lunarlander_dqn.pdf` (wyraźny kontrast off-policy DQN vs on-policy A2C).
* **5.5. Test skalowalności w Deep RL — gry Atari:**
  * **Do uzupełnienia z Colaba GPU:** `ALE/Pong-v5` i opcjonalnie `ALE/Breakout-v5` na `NatureCNN` (gotowe komórki 5–6 w `notebooks/run_on_gpu_colab.ipynb`).
* **5.6. Dyskusja zbiorcza:** zestawienie „kiedy zaawansowane metody wygrywają z Adamem/SGD, a kiedy przegrywają” + praktyczne rekomendacje (wykorzystujące wnioski z Tabeli C + wyniki GPU).

### Rozdział 6. Podsumowanie i wnioski *(~3–4 strony)*
* **Co tu jest:** Zwięzłe odpowiedzi na pytania badawcze z Rozdziału 1, podsumowanie wkładu pracy (własna, przetestowana biblioteka PyTorch + przekrojowa ewaluacja ML i RL), ograniczenia (budżet GPU, brak BatchNorm w wariantach z `vmap`) i pomysły na dalsze badania.

---

## 4. Aktualny status i co jeszcze zostało do zrobienia (checklista)

- [x] **Krok 1 — Implementacja i testy jednostkowe:** wszystkie 6 rodzin optymalizatorów, wrappery RL/Atari, wektorowy loader LIBSVM/MNIST i `45/45` testów `pytest` + `0` błędów `ruff`.
- [x] **Krok 2 — Eksperymenty CPU wykonane i zwizualizowane:** `sanity`, `regression`, `libsvm` (`ijcnn1` + `w8a`), `mnist` (20k × 10 epok), `mnist_ablations` (LR / Swish vs ReLU / L1 FISTA), `rl_cartpole` (DQN + A2C), `rl_mountaincar`, `rl_lunarlander`, `rl_atari_smoke` — gotowe tabele i wykresy w `docs/results/`.
- [ ] **Krok 3 — Uruchomienie eksperymentów GPU w Google Colab:** otwórz `notebooks/run_on_gpu_colab.ipynb` w Google Colab (Runtime → **T4 GPU**), włącz Google Drive i wykonaj kolejno komórki:
  1. **Fashion-MNIST `SmallCNN`** (~15–25 min) — najważniejszy brakujący eksperyment ML (skalowalność CNN),
  2. **CIFAR-10 `SmallCNN`** (~25–40 min, opcjonalnie) oraz **pełny MNIST 60k × 50 epok** (~15–25 min, opcjonalnie),
  3. **Atari `ALE/Pong-v5`** (i opcjonalnie `ALE/Breakout-v5`, ~1,5–2,5 godz. na 3 seedy — można puszczać po 1 seedzie dzięki auto-resume!),
  4. **Komórka 7** automatycznie wygeneruje brakujące wykresy `.png`/`.pdf` i paczkę `.zip` do dorzucenia do `docs/results/`.
- [ ] **Krok 4 — Pisanie pracy (kolejność: Rozdziały 2 → 4 → 5 → 3 → 1 → 6):** gotowe wektorowe pliki `.pdf` z `docs/results/figures/` możesz wstawiać bezpośrednio do LaTeX-a (`\includegraphics`), a `.png` do Worda.

