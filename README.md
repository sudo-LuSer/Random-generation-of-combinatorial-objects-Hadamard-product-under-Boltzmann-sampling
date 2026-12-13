# Random generation of combinatorial objects: Hadamard product under Boltzmann sampling

[Version française](#version-française) | [English version](#english-version)

Research code associated with **Nasr-allah Hitar**, *Random generation of combinatorial objects: Hadamard product under Boltzmann distributions*, LaBRI, 2025.

**Paper:** [HAL-05170185](https://hal.science/hal-05170185)

The project investigates exact random generation of pairs of combinatorial objects having the same size. It studies classical rejection sampling and the Poissonized black-box construction of Sportiello, and provides Boltzmann samplers for several combinatorial classes.

---

## Version française

### 1. Objectif et cadre mathématique

Soient deux classes combinatoires $A$ et $B$, munies d'une fonction taille à valeurs dans $\mathbb{N}$. On note $A_n$ et $B_n$ les sous-classes des objets de taille $n$, et :

$$
a_n = |A_n|, \qquad b_n = |B_n|.
$$

Le produit de Hadamard des séries génératrices ordinaires est défini par :

$$
(A \odot B)(z)
= \sum_{n \geq 0} a_n b_n z^n.
$$

L'objectif est de générer une paire $(a,b) \in A \times B$ conditionnée par l'égalité des tailles :

$$
|a| = |b|.
$$

Si les deux objets sont générés selon des lois de Boltzmann de paramètres respectifs $x_A$ et $x_B$, alors, conditionnellement à l'égalité des tailles, la taille commune suit une loi proportionnelle à :

$$
a_n b_n (x_A x_B)^n.
$$

La paire obtenue suit donc la loi de Boltzmann du produit de Hadamard au paramètre $x_A x_B$. En particulier, lorsque $x_A=x_B=x$, le paramètre du produit vaut $x^2$.

### 2. Méthodes d'échantillonnage

#### 2.1 Rejet classique

À chaque tentative, on génère indépendamment un objet $a$ selon $\Gamma_A(x_A)$ et un objet $b$ selon $\Gamma_B(x_B)$. On accepte la paire lorsque $|a|=|b|$ ; sinon, on recommence.

En notant $p_n$ et $q_n$ les distributions de tailles induites par les deux générateurs, la probabilité de succès d'une tentative vaut :

$$
P_{\mathrm{succ}} = \sum_{n \geq 0} p_n q_n.
$$

Le nombre moyen de tentatives avant acceptation est donc :

$$
\mathbb{E}[T] = \frac{1}{P_{\mathrm{succ}}}.
$$

Cette méthode est exacte, mais elle peut être coûteuse lorsque les distributions de tailles se recouvrent peu.

#### 2.2 Rejet poissonisé de Sportiello

La méthode de Sportiello utilise les deux générateurs de tailles comme des boîtes noires. Au lieu de fixer le nombre d'objets générés de chaque côté, elle utilise deux variables de Poisson indépendantes :

$$
N_A \sim \operatorname{Poisson}(\lambda),
\qquad
N_B \sim \operatorname{Poisson}(\mu).
$$

Pour un essai :

1. Générer $N_A$ tailles indépendantes selon $p$ et $N_B$ tailles indépendantes selon $q$.
2. Pour chaque taille $n$, compter ses occurrences $A_n$ dans le premier échantillon et $B_n$ dans le second.
3. Rechercher une unique taille candidate dont le couple de fréquences appartient à :

   $$
   \mathcal{C}
   = \{(1,1),(1,2),(2,1),(3,1),(1,3)\}.
   $$

4. Pour toutes les autres tailles observées, imposer un motif de suppression appartenant à :

   $$
   \mathcal{S}
   = \{(0,0),(0,1),(1,0),(0,2),(2,0)\}.
   $$

5. Accepter la taille candidate avec la probabilité suivante :

   | Fréquences $(A_n,B_n)$ | Probabilité d'acceptation |
   |---|---:|
   | $(1,1)$ | $1/3$ |
   | $(1,2)$ ou $(2,1)$ | $2/3$ |
   | $(3,1)$ ou $(1,3)$ | $1$ |

Si aucun candidat unique ne satisfait ces conditions, l'essai est rejeté. On répète les essais jusqu'à acceptation.

La loi de la taille acceptée est exactement le produit normalisé des deux distributions :

$$
\Pr(N=n \mid \text{acceptation})
= \frac{p_n q_n}
       {\displaystyle\sum_{k \geq 0} p_k q_k}.
$$

Les paramètres de Poisson $\lambda$ et $\mu$ influencent la probabilité d'acceptation, donc le temps de calcul, mais pas la loi conditionnelle de la taille retournée.

La probabilité de succès d'un essai poissonisé s'écrit :

$$
\begin{aligned}
P_{\mathrm{succ}}(\lambda,\mu)
&= \frac{\lambda\mu}{3}
   e^{-\lambda-\mu}
   \left(\sum_{n\geq 0}p_nq_n\right) \\
&\quad\times
   \prod_{n\geq 0}
   \left(
      1+\lambda p_n+\mu q_n
      +\frac{\lambda^2p_n^2+\mu^2q_n^2}{2}
   \right).
\end{aligned}
$$

Le nombre moyen d'essais est $1/P_{\mathrm{succ}}(\lambda,\mu)$. Le module `python_code/grad_boltzmann.py` évalue cette formule pour des distributions de probabilité à support fini et propose une optimisation numérique locale des paramètres de Poisson. Pour des distributions à support infini, il faut choisir explicitement une troncature et renormaliser les probabilités avant d'utiliser ce module.

#### 2.3 Retour aux objets combinatoires

Une fois la taille commune $n$ acceptée, on choisit uniformément un objet de taille $n$ parmi les objets générés du côté $A$, puis uniformément un objet de taille $n$ du côté $B$.

L'interface objet du module `python_code/hadamard_sampler.py` applique ce principe directement à deux fonctions de génération de Boltzmann. Les fonctions de taille fournies par l'utilisateur doivent retourner des entiers naturels.

### 3. Générateurs de Boltzmann disponibles

Les exemples sont regroupés dans `python_code/boltzmann_samplers.py`.

| Classe | Spécification combinatoire | Série génératrice | Domaine du paramètre |
|---|---|---|---|
| Arbres binaires | $B = \{\varepsilon\} + \mathcal{Z}\times B^2$ | $B(z)=1+zB(z)^2$ | $0\leq z<1/4$ |
| Mots de Fibonacci | $F = (b\mid ab)^*(\varepsilon\mid a)$ | $F(z)=\frac{1+z}{1-z-z^2}$ | $0\leq z<\frac{\sqrt{5}-1}{2}$ |
| Marches sur $\mathbb{Z}^2$ | Suite de pas parmi quatre directions | $W(z)=\frac{1}{1-4z}$ | $0\leq z<1/4$ |
| Mots de Dyck | $D=\{\varepsilon\}\cup (D)D$ ; $z$ marque chaque parenthèse | $D(z)=1+z^2D(z)^2$ | $0\leq z<1/2$ |

Les fonctions de génération acceptent un objet `numpy.random.Generator` facultatif. En fournissant une graine, les expériences peuvent être reproduites.

Les fonctions de visualisation des arbres binaires et des marches aléatoires sont séparées dans `python_code/visualization.py`. Elles nécessitent les dépendances facultatives `matplotlib` et `networkx`.

### 4. Organisation du dépôt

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
│   ├── visualization.py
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

Les fichiers `Sportellio_algorithm.py` et `sportellio_algo.py` sont conservés comme points d'entrée de compatibilité. Le code maintenu est dans `sportiello_algorithm.py`.

### 5. Installation

Python 3.10 ou plus récent est requis.

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
# .venv\\Scripts\\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Les dépendances facultatives pour les outils d'analyse, de visualisation et d'optimisation sont listées dans `requirements-optional.txt` :

```bash
python -m pip install -r requirements-optional.txt
```

### 6. Exécution

Toutes les commandes suivantes sont à lancer depuis la racine du dépôt.

```bash
# Générer des paires arbre binaire / marche aléatoire
python -m python_code.sportiello_algorithm --example tree-walk --count 5 --seed 2025

# Générer des paires arbre binaire / mot de Fibonacci
python -m python_code.sportiello_algorithm --example tree-fibonacci --count 5 --seed 2025

# Évaluer et optimiser les paramètres de Poisson
python -m python_code.grad_boltzmann
```

Les options `--lam`, `--mu`, `--z-a` et `--z-b` permettent de modifier les paramètres des expériences. L'option `--max-attempts` borne le nombre d'essais par paire et déclenche une erreur explicite si aucun échantillon n'est accepté dans cette limite.

#### Simulation C++

L'implémentation C++ est spécialisée dans le cas où les deux distributions de tailles sont géométriques identiques :

$$
p_n=q_n=q(1-q)^n,\qquad n\geq 0.
$$

La distribution cible normalisée est alors :

$$
r_n=\bigl(1-(1-q)^2\bigr)(1-q)^{2n}.
$$

Compilation avec un compilateur compatible C++17 :

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \\
  cpp_code/simu_boltzmann.cpp -o simu_boltzmann

# Arguments : nombre d'échantillons, graine, q, lambda, mu
./simu_boltzmann 10000 2025 0.4 5.0 5.0
```

Le programme affiche la distribution empirique, la distribution théorique, le nombre de tentatives et le taux d'acceptation observé.

### 7. Tests et intégration continue

Lancer les tests unitaires avec :

```bash
python -m unittest discover -s tests -v
```

Les tests couvrent :
- la distribution de tailles du produit de Hadamard sur un exemple fini non uniforme ;
- l'égalité des tailles dans les paires d'objets retournées ;
- la prise en charge de la taille zéro et la validation des entrées ;
- les domaines des paramètres et les invariants des générateurs de Boltzmann ;
- la formule de probabilité de succès et son gradient analytique.

Le workflow GitHub Actions compile les sources Python, exécute les tests unitaires, lance les deux démonstrations Python, compile le programme C++17 et effectue un test d'exécution déterministe.

### 8. Références et documents

- **Article associé au dépôt :** [HAL-05170185 — Random generation of combinatorial objects: Hadamard product under Boltzmann distributions](https://hal.science/hal-05170185).
- **Rapport de recherche :** [reports/Stage_CombAlog-3.pdf](reports/Stage_CombAlog-3.pdf).
- **Proposition de stage :** [reports/StageL3_2025_Duchon.pdf](reports/StageL3_2025_Duchon.pdf).

---

## English version

### 1. Objective and mathematical setting

Let $A$ and $B$ be combinatorial classes equipped with a size function taking values in $\mathbb{N}$. Let $A_n$ and $B_n$ denote the subclasses of size $n$, with cardinalities:

$$
a_n=|A_n|,\qquad b_n=|B_n|.
$$

The Hadamard product of the ordinary generating functions is:

$$
(A\odot B)(z)=\sum_{n\geq 0}a_nb_nz^n.
$$

The objective is to generate a pair $(a,b)\in A\times B$ conditioned on equal sizes:

$$
|a|=|b|.
$$

If the two objects are generated according to Boltzmann distributions with respective parameters $x_A$ and $x_B$, then the common size $n$, conditioned on equality, has weight proportional to:

$$
a_nb_n(x_Ax_B)^n.
$$

The resulting pair therefore follows the Boltzmann distribution of the Hadamard product at parameter $x_Ax_B$. If $x_A=x_B=x$, the product parameter is $x^2$.

### 2. Sampling methods

#### 2.1 Classical rejection

Each attempt independently generates an object $a$ according to $\Gamma_A(x_A)$ and an object $b$ according to $\Gamma_B(x_B)$. The pair is accepted when $|a|=|b|$; otherwise, the attempt is repeated.

Let $p_n$ and $q_n$ be the size distributions induced by the two samplers. The success probability of one attempt is:

$$
P_{\mathrm{succ}}=\sum_{n\geq 0}p_nq_n.
$$

The expected number of attempts is:

$$
\mathbb{E}[T]=\frac{1}{P_{\mathrm{succ}}}.
$$

This method is exact, but can be expensive when the two size distributions have little overlap.

#### 2.2 Sportiello's Poissonized rejection sampler

Sportiello's method treats the two size generators as black boxes. Instead of fixing the number of generated objects, it draws two independent Poisson random variables:

$$
N_A\sim\operatorname{Poisson}(\lambda),
\qquad
N_B\sim\operatorname{Poisson}(\mu).
$$

One attempt proceeds as follows:

1. Generate $N_A$ independent sizes according to $p$ and $N_B$ independent sizes according to $q$.
2. For each size $n$, count its occurrences $A_n$ in the first sample and $B_n$ in the second.
3. Identify a unique candidate size whose frequency pair belongs to:

   $$
   \mathcal{C}=\{(1,1),(1,2),(2,1),(3,1),(1,3)\}.
   $$

4. For every other observed size, require a suppression pattern in:

   $$
   \mathcal{S}=\{(0,0),(0,1),(1,0),(0,2),(2,0)\}.
   $$

5. Accept the candidate according to the following probability:

   | Frequency pair $(A_n,B_n)$ | Acceptance probability |
   |---|---:|
   | $(1,1)$ | $1/3$ |
   | $(1,2)$ or $(2,1)$ | $2/3$ |
   | $(3,1)$ or $(1,3)$ | $1$ |

If no unique candidate satisfies these conditions, the attempt is rejected. Attempts are repeated until acceptance.

The accepted size follows the exact normalized pointwise product:

$$
\Pr(N=n\mid\text{accept})
=\frac{p_nq_n}{\displaystyle\sum_{k\geq 0}p_kq_k}.
$$

The Poisson parameters $\lambda$ and $\mu$ change the acceptance probability, and hence the expected runtime, but not the conditional output distribution.

The success probability of one Poissonized attempt is:

$$
\begin{aligned}
P_{\mathrm{succ}}(\lambda,\mu)
&=\frac{\lambda\mu}{3}e^{-\lambda-\mu}
  \left(\sum_{n\geq 0}p_nq_n\right)\\
&\quad\times
  \prod_{n\geq 0}
  \left(
    1+\lambda p_n+\mu q_n
    +\frac{\lambda^2p_n^2+\mu^2q_n^2}{2}
  \right).
\end{aligned}
$$

The expected number of attempts is $1/P_{\mathrm{succ}}(\lambda,\mu)$. The module `python_code/grad_boltzmann.py` evaluates this expression for finite-support probability distributions and provides a local numerical optimization of the Poisson parameters. For infinite-support distributions, a truncation and renormalization strategy must be explicitly specified before using this module.

#### 2.3 Returning combinatorial objects

After a common size $n$ has been accepted, one object of size $n$ is selected uniformly among the generated objects on side $A$, and one is selected uniformly on side $B$.

The object-level interface in `python_code/hadamard_sampler.py` applies this procedure directly to two Boltzmann object generators. The supplied size functions must return non-negative integers.

### 3. Available Boltzmann samplers

The examples are implemented in `python_code/boltzmann_samplers.py`.

| Class | Combinatorial specification | Generating function | Parameter domain |
|---|---|---|---|
| Binary trees | $B=\{\varepsilon\}+\mathcal{Z}\times B^2$ | $B(z)=1+zB(z)^2$ | $0\leq z<1/4$ |
| Fibonacci words | $F=(b\mid ab)^*(\varepsilon\mid a)$ | $F(z)=\frac{1+z}{1-z-z^2}$ | $0\leq z<\frac{\sqrt{5}-1}{2}$ |
| Walks on $\mathbb{Z}^2$ | Sequences of steps in four directions | $W(z)=\frac{1}{1-4z}$ | $0\leq z<1/4$ |
| Dyck words | $D=\{\varepsilon\}\cup(D)D$; $z$ marks each parenthesis | $D(z)=1+z^2D(z)^2$ | $0\leq z<1/2$ |

Sampler functions optionally accept a `numpy.random.Generator`. Supplying a generator initialized with a fixed seed makes experiments reproducible.

Plotting helpers for binary trees and random walks are kept separately in `python_code/visualization.py`. They require the optional `matplotlib` and `networkx` dependencies.

### 4. Repository layout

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
│   ├── visualization.py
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

The historical scripts `Sportellio_algorithm.py` and `sportellio_algo.py` remain as compatibility entry points. The maintained implementation is `sportiello_algorithm.py`.

### 5. Installation

Python 3.10 or later is required.

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
# .venv\\Scripts\\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional dependencies for analysis, plotting, and optimization are listed in `requirements-optional.txt`:

```bash
python -m pip install -r requirements-optional.txt
```

### 6. Running experiments

Run the following commands from the repository root:

```bash
# Generate binary-tree / random-walk pairs
python -m python_code.sportiello_algorithm --example tree-walk --count 5 --seed 2025

# Generate binary-tree / Fibonacci-word pairs
python -m python_code.sportiello_algorithm --example tree-fibonacci --count 5 --seed 2025

# Evaluate and optimize Poisson parameters
python -m python_code.grad_boltzmann
```

The `--lam`, `--mu`, `--z-a`, and `--z-b` options configure the experiments. The `--max-attempts` option bounds the number of attempts per pair and raises an explicit error if no sample is accepted within the limit.

#### C++ simulation

The C++ implementation specializes in the case where both size distributions are identical geometric distributions:

$$
p_n=q_n=q(1-q)^n,\qquad n\geq 0.
$$

The normalized target distribution is then:

$$
r_n=\bigl(1-(1-q)^2\bigr)(1-q)^{2n}.
$$

Compile with a C++17-compatible compiler:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \\
  cpp_code/simu_boltzmann.cpp -o simu_boltzmann

# Arguments: sample count, seed, q, lambda, mu
./simu_boltzmann 10000 2025 0.4 5.0 5.0
```

The program prints the empirical and theoretical distributions, the number of attempts, and the observed acceptance rate.

### 7. Tests and continuous integration

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover:
- the Hadamard-product size distribution on a non-uniform finite-support example;
- equal sizes in returned object pairs;
- support at size zero and input validation;
- parameter domains and invariants of the Boltzmann samplers;
- the success-probability formula and its analytic gradient.

The GitHub Actions workflow compiles the Python sources, runs the unit tests, executes both Python demonstrations, compiles the C++17 program, and performs a deterministic smoke test.

### 8. References and reports

- **Associated paper:** [HAL-05170185 — Random generation of combinatorial objects: Hadamard product under Boltzmann distributions](https://hal.science/hal-05170185).
- **Research report:** [reports/Stage_CombAlog-3.pdf](reports/Stage_CombAlog-3.pdf).
- **Original internship proposal:** [reports/StageL3_2025_Duchon.pdf](reports/StageL3_2025_Duchon.pdf).
