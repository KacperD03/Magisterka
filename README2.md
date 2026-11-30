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
  * 4.1. Architektura pakietu `stoch_opt` (wspólny interfejs `torch.optim.Optimizer`, moduły `line_search`, `sampling`, `proximal`, fabryka eksperymentów YAML).
  * 4.2. Kluczowe wyzwania inżynieryjne i ich rozwiązania: wektoryzacja per-sample gradients przez `torch.func.vmap`, bezpieczny krok FISTA przez metodę potęgową dla $\lambda_{\max}(B_k)$, dwa pół-batchowe `backward` w `MBCG-DP`, rezygnacja z `BatchNorm` na rzecz `GroupNorm`, integracja z DQN i A2C.
  * 4.3. **Weryfikacja poprawności implementacji (Sanity Checks):**
    * **Wyniki z `tests/`:** wykresy zbieżności na funkcji kwadratowej i Rosenbrocka, test zgodności zwartej macierzy `B_k` z jawną macierzą `O(1e-9)` oraz spełnienie warunków KKT przez FISTA.

### Rozdział 5. Badania eksperymentalne i analiza wyników *(~20–25 stron — najważniejszy rozdział pracy!)*
* **5.1. Metodologia badań:** opis sprzętu (CPU/GPU), powtórzenia (min. 3–5 seedów, średnia ± odchylenie standardowe), dobór hiperparametrów i **3 osie porównawcze** (epoki/kroki, IFO, czas zegarowy).
* **5.2. Reprodukcja artykułu bazowego (`zhang_li_2025`):**
  * **Wyniki:** wykresy straty i dokładności na LIBSVM (`w8a`, `ijcnn1`, `rcv1.binary`) + wykres wzrostu `N_k / N` + MNIST MLP (Swish + L1) — potwierdzenie zgodności Twojego kodu z artykułem promotora.
* **5.3. Ewaluacja w uczeniu nadzorowanym (ML):**
  * **Wyniki:** tabele i krzywe uczenia dla regresji (`California Housing`), `MNIST` i `Fashion-MNIST` (`SmallCNN`, opcjonalnie `CIFAR-10`) — wszystkie 6 rodzin vs `SGD+Momentum`, `Adam`, `AdamW`.
  * **Ablacje (duży plus na obronie!):** (1) wrażliwość na `lr` / `alpha_init`, (2) `Prox-DLmLBFGS` z L1 vs gładki `DLmLBFGS` (rzadkość wag i narzut czasu), (3) gładkie `Swish` vs niegładkie `ReLU`, (4) monotoniczny `SLS` vs niemonotoniczny `PoNoS`.
* **5.4. Ewaluacja w uczeniu ze wzmacnianiem — środowiska klasyczne (Gymnasium):**
  * **Wyniki:** krzywe zwrotu epizodu (vs kroki środowiska, IFO i czas) dla **DQN** (`CartPole-v1`, `MountainCar-v0`, `LunarLander-v3`) oraz **A2C** (`CartPole-v1`, `LunarLander-v3`) + ablacja: wpływ resetu historii L-BFGS przy synchronizacji target network.
* **5.5. Test skalowalności w Deep RL — gry Atari:**
  * **Wyniki:** `ALE/Pong-v5` (i opcjonalnie `ALE/Breakout-v5`) na `NatureCNN` dla czołówki metod (np. `Adam`, `RMSProp`, `SCG-Adam`, `mL-BFGS`, `PoNoS`, `MultiBatchLBFGS` / `DLmLBFGS`).
* **5.6. Dyskusja zbiorcza:** zestawienie „kiedy zaawansowane metody wygrywają z Adamem/SGD, a kiedy przegrywają” + praktyczne rekomendacje.

### Rozdział 6. Podsumowanie i wnioski *(~3–4 strony)*
* **Co tu jest:** Zwięzłe odpowiedzi na pytania badawcze z Rozdziału 1, podsumowanie wkładu pracy (własna, przetestowana biblioteka PyTorch + przekrojowa ewaluacja ML i RL), ograniczenia (budżet GPU, brak BatchNorm w wariantach z `vmap`) i pomysły na dalsze badania.

---

## 4. Jak to teraz zaplanować krok po kroku (prosta checklista)

1. **Krok 1 — Odpal testy lokalnie (5 min):**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,rl]"
   pytest -v
   ```
2. **Krok 2 — Zrób reprodukcję artykułu promotora (Tydzień 1–2):**
   Pobierz pliki `w8a`, `ijcnn1` do `data/libsvm/` i uruchom:
   ```bash
   python scripts/run_supervised.py --config configs/reproduction/libsvm_zhang_li.yaml
   python scripts/run_supervised.py --config configs/reproduction/mnist_zhang_li.yaml
   ```
   Pokaż pierwsze wykresy promotorowi — dostaniesz potwierdzenie, że kod działa wzorcowo.
3. **Krok 3 — Puść eksperymenty ML i ablacje na 3–5 seedach (Tydzień 3–5):**
   Użyj `scripts/run_supervised.py` na `configs/supervised/regression_housing.yaml` i `configs/supervised/fashion_mnist_cnn.yaml`, podmieniając `--optimizer` (`sgd`, `adam`, `adamw`, `prox_dlmlbfgs`, `dlmlbfgs`, `ponos`, `sls`, `mbcg_dp`, `ml_bfgs`, `scg_adam`) oraz `--seed 0,1,2`.
4. **Krok 4 — Puść eksperymenty RL: najpierw klasyczne, potem Atari na GPU (Tydzień 6–9):**
   ```bash
   python scripts/run_rl.py --config configs/rl/cartpole_dqn.yaml --optimizer ml_bfgs --seed 0
   python scripts/run_rl.py --config configs/rl/cartpole_a2c.yaml --optimizer scg_adam --seed 0
   ```
   Po `CartPole` przejdź na `LunarLander-v3` / `MountainCar-v0`, a na koniec (na GPU / Colab / klastrze) na `ALE/Pong-v5` i `ALE/Breakout-v5`.
5. **Krok 5 — Wygeneruj wykresy w `notebooks/` i napisz rozdziały 2→4→5→3→1→6 (Tydzień 10–14):**
   Wszystkie logi z `scripts/` zapisują się automatycznie do `results/` jako `.csv` i `.json` z kolumnami `epoch`/`env_steps`, `ifo_samples` i `wall_time_s`, więc łatwo wygenerujesz spójne wykresy do całej pracy.
