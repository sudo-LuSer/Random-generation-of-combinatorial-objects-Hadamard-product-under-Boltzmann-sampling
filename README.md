# Random generation of combinatorial objects: Hadamard product under Boltzmann sampling

[Français](#français) | [English](#english)

This repository contains the research code accompanying the report:

**Nasr-allah Hitar**, *Random generation of combinatorial objects: Hadamard product under Boltzmann distributions*, LaBRI, 2025.  
HAL identifier: [hal-05170185](https://hal.science/hal-05170185).

The project studies exact random generation of pairs of combinatorial objects with equal size. It compares the classical rejection method with the Poissonized black-box construction of Sportiello, and illustrates both methods with recursive Boltzmann samplers.

## Français

### Présentation

Soient deux classes combinatoires (A) et (B), munies d'une fonction taille à valeurs dans (mathbb{N}). On cherche à générer des paires ((a,b) in A 	imes B) telles que (|a|=|b|), en conservant la loi de Boltzmann conditionnée par cette égalité.

Si (a_n=|A_n|) et (b_n=|B_n|), le produit de Hadamard des séries génératrices est

[
H(z) = (A odot B)(z) = sum_{ngeq 0} a_n b_n z^n.
]

Le paramètre de Boltzmann contrôle la distribution des tailles. Pour des paramètres (x_A) et (x_B) utilisés respectivement par les deux générateurs, la probabilité d'une paire de même taille (n), conditionnée par l'égalité des tailles, est proportionnelle à

[
a_n b_n (x_A x_B)^n.
]

La loi obtenue est donc la loi de Boltzmann du produit de Hadamard au paramètre (x_Ax_B). Dans le cas (x_A=x_B=x), ce paramètre est (x^2).

### Méthodes étudiées

#### Rejet classique

À chaque tentative, on génère indépendamment (a sim Gamma_A(x_A)) et (b sim Gamma_B(x_B)). On conserve la paire lorsque les tailles coïncident et on recommence sinon.

La probabilité de succès d'une tentative est

[
P_{mathrm{succ}} = sum_{ngeq 0} p_n q_n,
]

où (p_n) et (q_n) sont les distributions des tailles produites par les deux générateurs de Boltzmann. Le nombre moyen de tentatives avant acceptation vaut (1/P_{mathrm{succ}}). Cette méthode est exacte, mais peut devenir coûteuse lorsque les distributions de tailles se recouvrent peu.

#### Rejet poissonisé de Sportiello

La méthode de Sportiello travaille sur les distributions de tailles comme sur une boîte noire. Pour un essai :

1. Tirer (N_A sim mathrm{Poisson}(lambda)) et (N_B sim mathrm{Poisson}(mu)).
2. Générer (N_A) tailles indépendantes selon (p), et (N_B) tailles indépendantes selon (q).
3. Construire les fréquences (A_n) et (B_n) de chaque taille observée.
4. Identifier une unique taille candidate dont le couple de fréquences appartient à
   [
   {(1,1),(1,2),(2,1),(3,1),(1,3)}.
   ]
5. Vérifier que toutes les autres tailles présentent l'un des motifs de suppression
   [
   {(0,0),(0,1),(1,0),(0,2),(2,0)}.
   ]
6. Accepter la taille candidate avec la probabilité (1/3) pour ((1,1)), (2/3) pour ((1,2)) ou ((2,1)), et (1) pour ((3,1)) ou ((1,3)).

L'algorithme répète les essais jusqu'à acceptation. La loi de la taille retournée est exactement

[
Pr(N=n mid 	ext{acceptation})
  = rac{p_n q_n}{sum_{kgeq 0} p_k q_k}.
]

Les paramètres (lambda) et (mu) modifient la probabilité de succès et donc le coût moyen, mais pas la loi de sortie conditionnelle. Dans le rapport, la probabilité de succès est exprimée par

[
P_{mathrm{succ}}(lambda,mu)
=
e^{-lambda-mu}rac{lambdamu S}{3}
prod_{ngeq 0}
left(
1+lambda p_n+mu q_n
+rac{lambda^2p_n^2+mu^2q_n^2}{2}
ight),
qquad
S=sum_{ngeq 0}p_nq_n.
]

Le nombre moyen d'essais est (1/P_{mathrm{succ}}(lambda,mu)). Le fichier `python_code/grad_boltzmann.py` évalue cette formule pour des distributions à support fini et propose une optimisation numérique locale des paramètres de Poisson. Pour les distributions à support infini, une troncature et une renormalisation doivent être choisies explicitement avant d'utiliser cet outil.

Au niveau des objets, après acceptation d'une taille (n), le générateur choisit uniformément un objet de taille (n) parmi les objets générés du côté (A), et de même du côté (B). Cette étape conserve la loi conditionnelle recherchée.

### Générateurs de Boltzmann disponibles

Les exemples implémentés dans `python_code/boltzmann_samplers.py` sont :

| Classe | Spécification / série génératrice | Domaine du paramètre |
|---|---|---|
| Arbres binaires | (B(z)=1+zB(z)^2) | (0leq z<1/4) |
| Mots de Fibonacci | ((bmid ab)^*(amidarepsilon)), (F(z)=\frac{1+z}{1-z-z^2}) | (0leq z<(\sqrt{5}-1)/2) |
| Marches sur (mathbb{Z}^2) | (W(z)=\frac{1}{1-4z}) | (0leq z<1/4) |
| Mots de Dyck | (D(z)=1+z^2D(z)^2), où (z) marque chaque parenthèse | (0leq z<1/2) |

Les fonctions de génération acceptent un `numpy.random.Generator` facultatif. En lui passant un générateur initialisé avec une graine, les simulations sont reproductibles.

### Organisation du dépôt

```text
.
├── .github/
│   └── workflows/
│       └── research-code.yml
├── cpp_code/
│   └── simu_boltzmann.cpp
├── python_code/
│   ├── __init__.py
│   ├── boltzmann_samplers.py
│   ├── hadamard_sampler.py
│   ├── sportiello_algorithm.py
│   ├── Sportellio_algorithm.py
│   ├── sportellio_algo.py
│   ├── grad_boltzmann.py
│   └── figures/
│       (figures historiques conservées dans python_code/)
├── reports/
│   ├── Stage_CombAlog-3.pdf
│   └── StageL3_2025_Duchon.pdf
├── tests/
│   ├── test_boltzmann_samplers.py
│   ├── test_grad_boltzmann.py
│   └── test_hadamard_sampler.py
├── requirements.txt
└── requirements-optional.txt
```

Les deux scripts historiques `Sportellio_algorithm.py` et `sportellio_algo.py` sont conservés comme points d'entrée de compatibilité. Le code maintenu se trouve dans `sportiello_algorithm.py`.

### Installation

Python 3.10 ou plus récent est requis.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Les dépendances facultatives pour les outils d'analyse, de visualisation ou d'optimisation sont listées dans `requirements-optional.txt` :

```bash
python -m pip install -r requirements-optional.txt
```

### Exécution

Depuis la racine du dépôt :

```bash
# Générer une paire arbre binaire / marche aléatoire
python -m python_code.sportiello_algorithm \
  --example tree-walk --count 5 --seed 2025

# Générer une paire arbre binaire / mot de Fibonacci
python -m python_code.sportiello_algorithm \
  --example tree-fibonacci --count 5 --seed 2025

# Évaluer et optimiser les paramètres de Poisson sur une loi géométrique tronquée
python -m python_code.grad_boltzmann
```

Les options `--lam`, `--mu`, `--z-a` et `--z-b` permettent de modifier les paramètres des expériences. `--max-attempts` borne le nombre d'essais par paire et provoque une erreur explicite si aucun échantillon n'est accepté dans cette limite.

#### Simulation C++

L'implémentation C++ est spécialisée dans le cas où les deux distributions de tailles sont géométriques identiques :

[
p_n=q_n=q(1-q)^n,qquad ngeq 0.
]

La loi cible normalisée est alors

[
r_n = \bigl(1-(1-q)^2\bigr)(1-q)^{2n}.
]

Compilation avec un compilateur compatible C++17 :

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  cpp_code/simu_boltzmann.cpp -o simu_boltzmann

# Arguments : nombre d'échantillons, graine, q, lambda, mu
./simu_boltzmann 10000 2025 0.4 5.0 5.0
```

Le programme affiche la distribution empirique, la distribution théorique, le nombre de tentatives et le taux d'acceptation observé.

### Tests et intégration continue

Les tests unitaires sont exécutés avec :

```bash
python -m unittest discover -s tests -v
```

Ils couvrent notamment :
- la distribution de tailles du produit de Hadamard sur un exemple fini ;
- l'égalité des tailles dans les paires d'objets retournées ;
- la prise en charge de la taille zéro et les contrôles d'entrée ;
- les domaines des paramètres et les invariants des générateurs de Boltzmann ;
- la formule de probabilité de succès et son gradient analytique.

Le workflow GitHub Actions compile les sources Python, exécute les tests unitaires, compile le programme C++17 et lance un test de fonctionnement reproductible.

### Références et documents

- **Article associé au dépôt :** [HAL-05170185 — Random generation of combinatorial objects: Hadamard product under Boltzmann distributions](https://hal.science/hal-05170185).
- **Rapport de recherche :** [reports/Stage_CombAlog-3.pdf](reports/Stage_CombAlog-3.pdf).
- **Proposition de stage :** [reports/StageL3_2025_Duchon.pdf](reports/StageL3_2025_Duchon.pdf).

Le rapport discute notamment les générateurs de Boltzmann, le rejet classique, le mécanisme de poissonisation de Sportiello, les distributions de tailles et les exemples d'arbres binaires, de mots de Fibonacci et de marches aléatoires.

---

## English

### Overview

Let (A) and (B) be combinatorial classes equipped with a size function taking values in (mathbb{N}). The objective is to generate pairs ((a,b)\in A\times B) satisfying (|a|=|b|), while preserving the Boltzmann law conditioned on this equality.

Writing (a_n=|A_n|) and (b_n=|B_n|), the Hadamard product of the ordinary generating functions is

[
H(z)=(A\odot B)(z)=\sum_{n\geq 0}a_nb_nz^n.
]

For Boltzmann parameters (x_A) and (x_B) used by the two samplers, a pair of common size (n), conditioned on equal sizes, receives weight proportional to

[
a_nb_n(x_Ax_B)^n.
]

The resulting distribution is therefore the Boltzmann distribution of the Hadamard product at parameter (x_Ax_B). When (x_A=x_B=x), the parameter is (x^2).

### Sampling methods

#### Classical rejection

Each attempt independently generates (a\sim\Gamma_A(x_A)) and (b\sim\Gamma_B(x_B)). The pair is retained when the sizes match; otherwise, the attempt is repeated.

If (p_n) and (q_n) are the size distributions of the two Boltzmann samplers, the per-attempt success probability is

[
P_{\mathrm{succ}}=\sum_{n\geq 0}p_nq_n.
]

The expected number of attempts is (1/P_{\mathrm{succ}}). This method is exact, but can become expensive when the two size distributions have little overlap.

#### Sportiello's Poissonized rejection sampler

Sportiello's construction treats the size distributions as black-box samplers. A single attempt proceeds as follows:

1. Draw (N_A\sim\mathrm{Poisson}(\lambda)) and (N_B\sim\mathrm{Poisson}(\mu)).
2. Draw (N_A) independent sizes from (p), and (N_B) independent sizes from (q).
3. Build the frequency counts (A_n) and (B_n) for each observed size.
4. Identify a unique candidate size whose frequency pair belongs to
   [
   \{(1,1),(1,2),(2,1),(3,1),(1,3)\}.
   ]
5. Require every other observed size to have one of the suppression patterns
   [
   \{(0,0),(0,1),(1,0),(0,2),(2,0)\}.
   ]
6. Accept the candidate with probability (1/3) for ((1,1)), (2/3) for ((1,2)) or ((2,1)), and (1) for ((3,1)) or ((1,3)).

Attempts are repeated until acceptance. The accepted size follows the exact distribution

[
\Pr(N=n\mid\mathrm{accept})
=\frac{p_nq_n}{\sum_{k\geq 0}p_kq_k}.
]

The Poisson parameters (lambda) and (mu) affect the acceptance probability and expected runtime, but not the conditional output distribution. The success probability derived in the report is

[
P_{\mathrm{succ}}(\lambda,\mu)
=
e^{-\lambda-\mu}\frac{\lambda\mu S}{3}
\prod_{n\geq 0}
\left(
1+\lambda p_n+\mu q_n
+\frac{\lambda^2p_n^2+\mu^2q_n^2}{2}
\right),
\qquad
S=\sum_{n\geq 0}p_nq_n.
]

The expected number of attempts is (1/P_{\mathrm{succ}}(\lambda,\mu)). The module `python_code/grad_boltzmann.py` evaluates this formula for finite-support distributions and provides a local numerical optimization of the Poisson parameters. For infinite-support distributions, truncation and renormalization must be specified explicitly before using this tool.

At the object level, once a size (n) is accepted, one object of size (n) is chosen uniformly from the generated objects on side (A), and one from side (B). This preserves the target conditional law.

### Available Boltzmann samplers

The examples in `python_code/boltzmann_samplers.py` include:

| Class | Specification / generating function | Parameter domain |
|---|---|---|
| Binary trees | (B(z)=1+zB(z)^2) | (0\leq z<1/4) |
| Fibonacci words | ((b\mid ab)^*(a\mid\varepsilon)), (F(z)=\frac{1+z}{1-z-z^2}) | (0\leq z<(\sqrt{5}-1)/2) |
| Walks on (mathbb{Z}^2) | (W(z)=\frac{1}{1-4z}) | (0\leq z<1/4) |
| Dyck words | (D(z)=1+z^2D(z)^2), where (z) marks each parenthesis | (0\leq z<1/2) |

Sampler functions optionally accept a `numpy.random.Generator`. Passing a generator initialized with a fixed seed makes experiments reproducible.

### Repository layout

```text
.
├── .github/workflows/research-code.yml
├── cpp_code/simu_boltzmann.cpp
├── python_code/
│   ├── __init__.py
│   ├── boltzmann_samplers.py
│   ├── hadamard_sampler.py
│   ├── sportiello_algorithm.py
│   ├── Sportellio_algorithm.py
│   ├── sportellio_algo.py
│   ├── grad_boltzmann.py
│   └── SimuHad.png, SimuPois.png, Unknown-1.png
├── reports/
│   ├── Stage_CombAlog-3.pdf
│   └── StageL3_2025_Duchon.pdf
├── tests/
│   ├── test_boltzmann_samplers.py
│   ├── test_grad_boltzmann.py
│   └── test_hadamard_sampler.py
├── requirements.txt
└── requirements-optional.txt
```

The two historical scripts `Sportellio_algorithm.py` and `sportellio_algo.py` remain as compatibility entry points. The maintained implementation is `sportiello_algorithm.py`.

### Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional dependencies for analysis, plotting, or optimization are listed in `requirements-optional.txt`:

```bash
python -m pip install -r requirements-optional.txt
```

### Running experiments

From the repository root:

```bash
# Generate binary-tree / random-walk pairs
python -m python_code.sportiello_algorithm \
  --example tree-walk --count 5 --seed 2025

# Generate binary-tree / Fibonacci-word pairs
python -m python_code.sportiello_algorithm \
  --example tree-fibonacci --count 5 --seed 2025

# Evaluate and optimize Poisson parameters for a truncated geometric law
python -m python_code.grad_boltzmann
```

The options `--lam`, `--mu`, `--z-a`, and `--z-b` control the sampling parameters. `--max-attempts` bounds the number of attempts per pair and raises an explicit error if no pair is accepted within the limit.

#### C++ simulation

The C++ implementation specializes in the case where both size distributions are identical geometric distributions,

[
p_n=q_n=q(1-q)^n,\qquad n\geq 0.
]

The normalized target distribution is

[
r_n=\bigl(1-(1-q)^2\bigr)(1-q)^{2n}.
]

Compile with a C++17-compatible compiler:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  cpp_code/simu_boltzmann.cpp -o simu_boltzmann

# Arguments: sample count, seed, q, lambda, mu
./simu_boltzmann 10000 2025 0.4 5.0 5.0
```

The program prints the empirical and theoretical distributions, the number of attempts, and the observed acceptance rate.

### Tests and continuous integration

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover:
- the Hadamard-product size distribution on a finite-support example;
- equal sizes in returned object pairs;
- support at size zero and input validation;
- parameter domains and invariants of the Boltzmann samplers;
- the success-probability expression and its analytic gradient.

The GitHub Actions workflow compiles the Python sources, runs the unit tests, compiles the C++17 program, and performs a reproducible smoke test.

### References and reports

- **Associated paper:** [HAL-05170185 — Random generation of combinatorial objects: Hadamard product under Boltzmann distributions](https://hal.science/hal-05170185).
- **Research report:** [reports/Stage_CombAlog-3.pdf](reports/Stage_CombAlog-3.pdf).
- **Original internship proposal:** [reports/StageL3_2025_Duchon.pdf](reports/StageL3_2025_Duchon.pdf).

The report discusses Boltzmann samplers, classical rejection, Sportiello's Poissonization, size distributions, and examples involving binary trees, Fibonacci words, and random walks.
