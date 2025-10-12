import math
import numpy as np
import random
import matplotlib.pyplot as plt
import time
import networkx as nx
import sys


def sample_x(k , par):
    return np.random.geometric(p = par, size = k);

def sample_y(k , par):
    return np.random.poisson(lam = par , size = k);

def rejet(lm = 5.0 , mu = 5.0):

    kx = np.random.poisson(lam = lm);
    ky = np.random.poisson(lam = mu);

    X = sample_x(kx , 0.9) - 1;
    Y = sample_y(ky , 10);

    A = dict();
    B = dict();

    for i in X:
        A[i] = A.get(i , 0) + 1;

    for i in Y:
        B[i] = B.get(i , 0) + 1;

    S = list(set((A | B).keys()))
    Candidates = []
    for i in S:
        a = A.get(i , 0);
        b = B.get(i , 0);

        if ((a,b) in [(1 , 1) , (1 , 2) , (2 , 1) , (3 , 1) , (1 , 3)]):
            Candidates.append(i);


    if len(Candidates) != 1:
        return None

    S.remove(Candidates[0]);
    for i in S:
        a = A.get(i , 0);
        b = B.get(i , 0);

        if ((a,b) in [(0, 0) , (0 , 1) , (1 , 0) , (2 , 0) , (0 , 2)]) :
            continue;
        else:
            return None;

    a = A.get(Candidates[0] , 0);
    b = B.get(Candidates[0] , 0);

    if (a,b) == (1 , 1):
        if(random.uniform(0,1) < (1.0 / 3.0)):
            return Candidates[0];
        return None;
    elif (a,b) in [(1 , 2) , (2 , 1)]:
        if(random.uniform(0,1) < (2.0 / 3.0)):
            return Candidates[0];
        return None;
    else :
        return Candidates[0];

def sportellio_random(lam = 5.0, mu = 5.0):
    x = rejet(lam , mu)
    while (x == None):
        x = rejet(lam , mu)
    return x

def Boltzmann_arbre_binaire(z):
    B_z = (1.0 - math.sqrt(1.0 - 4*z))/(2.0*z)
    u = np.random.uniform(0 , 1)
    if(u < 1.0 / B_z):
        return None
    return ["." , Boltzmann_arbre_binaire(z) , Boltzmann_arbre_binaire(z)]

def Boltzmann_grammaire_de_fibonacci(z):
    F_z = (1 + z) / (1 - z - z**2)
    u = np.random.uniform(0, 1)
    seuil_vide = 1.0 / F_z
    seuil_a = (1 + z) / F_z
    seuil_b = seuil_a + z
    if u < seuil_vide:
        return ""
    elif u < seuil_a:
        return "a"
    elif u < seuil_b:
        return "b" + Boltzmann_grammaire_de_fibonacci(z)
    else:
        return "ab" + Boltzmann_grammaire_de_fibonacci(z)

def Boltzmann_random_walk_iterative(z):
    M_z = 1.0 / (1 - 4*z)
    walk = []
    while True:
        u = np.random.uniform(0, 1)
        if u < 1.0 / M_z:
            return "".join(walk)
        dir_choice = np.random.choice(["R","L","U","D"])
        walk.append(dir_choice)

def Word_to_walk(word):
  RES = [[] , []]
  for i in word:
    if(i == "U"):
      RES[0].append(0)
      RES[1].append(1)
    elif(i == "D"):
      RES[0].append(0)
      RES[1].append(-1)
    elif(i == "R"):
      RES[0].append(1)
      RES[1].append(0)
    else:
      RES[0].append(-1)
      RES[1].append(0)
  return RES

def plot_random_walk(word):

    coords = Word_to_walk(word)
    x_moves, y_moves = coords

    x_pos = np.cumsum([0] + x_moves)
    y_pos = np.cumsum([0] + y_moves)


    plt.figure(figsize=(10, 6))
    plt.plot(x_pos, y_pos, 'o-', lw=1, markersize=3)


    plt.scatter(0, 0, c='green', s=100, label='Start')
    if len(x_pos) > 1:
        plt.scatter(x_pos[-1], y_pos[-1], c='red', s=100, label='End')

    plt.title("2D Random Walk")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.axis('equal')
    plt.show()
def Boltzmann_grammaire_de_dyck(z):
  B_z = (1.0 - math.sqrt(1.0 - 4*z*z))/(2.0*z*z)
  u = np.random.uniform(0 , 1)
  if(u < 1.0 / B_z):
        return ""
  return "("+Boltzmann_grammaire_de_dyck(z)+")"+Boltzmann_grammaire_de_dyck(z)

def uniform_sampling(n , L , len_):
    X = []
    for i in L:
        if(len_(i) == n):
            X.append(i)
    return X[np.random.randint(0,len(X))]

def adapt_sportiello(len1 , len2 , alea1 , alea2 , z1 , z2 , lm = 5.0 , mu = 5.0):
    kx = np.random.poisson(lam = lm);
    ky = np.random.poisson(lam = mu);

    X_ = [alea1(z1) for i in range(kx)]
    Y_ = [alea2(z2) for i in range(ky)]

    X = [len1(x) for x in X_]
    Y = [len2(y) for y in Y_]

    A = dict();
    B = dict();

    for i in X:
        A[i] = A.get(i , 0) + 1;

    for i in Y:
        B[i] = B.get(i , 0) + 1;

    S = list(set((A | B).keys()))
    Candidates = []
    for i in S:
        a = A.get(i , 0);
        b = B.get(i , 0);

        if ((a,b) in [(1 , 1) , (1 , 2) , (2 , 1) , (3 , 1) , (1 , 3)]):
            Candidates.append(i);


    if len(Candidates) != 1:
      return None

    if(Candidates[0] == 0):
      return None

    S.remove(Candidates[0]);
    for i in S:
        a = A.get(i , 0);
        b = B.get(i , 0);

        if ((a,b) in [(0, 0) , (0 , 1) , (1 , 0) , (2 , 0) , (0 , 2)]) :
            continue;
        else:
            return None;

    a = A.get(Candidates[0] , 0);
    b = B.get(Candidates[0] , 0);

    if (a,b) == (1 , 1):
        if(random.uniform(0,1) < (1.0 / 3.0)):
          RES = [uniform_sampling(Candidates[0] , X_ , len1) , uniform_sampling(Candidates[0] , Y_ , len2)]
          return RES;
        return None;
    elif (a,b) in [(1 , 2) , (2 , 1)]:
        if(random.uniform(0,1) < (2.0 / 3.0)):
          RES = [uniform_sampling(Candidates[0] , X_ , len1) , uniform_sampling(Candidates[0] , Y_ , len2)]
          return RES;
        return None;
    else :
      RES = [uniform_sampling(Candidates[0] , X_ , len1) , uniform_sampling(Candidates[0] , Y_ , len2)]
      return RES;

def Boltzmann_Sportiello_Random(len1 , len2 , alea1 , alea2 , z1 , z2 ,lam = 5.0, mu = 5.0):
    x = adapt_sportiello(len1 , len2 , alea1 , alea2 , z1 , z2 ,lam , mu)
    while (x == None):
        x = adapt_sportiello(len1 , len2 , alea1 , alea2 , z1 , z2 ,lam , mu)
    return x

def len1(tree):
  if(tree == None):
    return 0;
  return 1 + len1(tree[1])+len1(tree[2])
def len2(mot):
  return len(mot)

def binary_tree_pos(G, root, x=0, y=0, dx=1.0, pos=None, level_gap=1.0):
    if pos is None:
        pos = {}
    pos[root] = (x, y)
    children = list(G.successors(root))
    if len(children) >= 1:
        pos = binary_tree_pos(G, children[0], x - dx, y - level_gap, dx / 2, pos, level_gap)
    if len(children) == 2:
        pos = binary_tree_pos(G, children[1], x + dx, y - level_gap, dx / 2, pos, level_gap)
    return pos


def plot_binary_tree(tree, mot):
    G = nx.DiGraph()
    counter = {'idx': 0}

    def recurse(node):
        if node is None:
            return None

        idx = counter['idx']
        counter['idx'] += 1

        label = node[0]
        G.add_node(idx, label=label)

        left, right = node[1], node[2]
        lidx = recurse(left)
        if lidx is not None:
            G.add_edge(idx, lidx)
        ridx = recurse(right)
        if ridx is not None:
            G.add_edge(idx, ridx)
        return idx

    root_idx = recurse(tree)
    if root_idx is None:
        print("Arbre vide (None)")
        return

    pos = binary_tree_pos(G, root_idx, x=0, y=0, dx=1.5, level_gap=1.5)
    labels = nx.get_node_attributes(G, 'label')
    plt.figure(figsize=(10, 8))
    nx.draw(G, pos, labels=labels, with_labels=True, arrows=False, node_size=50, font_size=10)
    plt.title(mot)
    plt.axis('off')
    plt.show()




sys.setrecursionlimit(10000)

tree_word = Boltzmann_Sportiello_Random(len1 , len2 , Boltzmann_arbre_binaire , Boltzmann_random_walk_iterative , 0.24999 , 0.248988)
plot_binary_tree(tree_word[0] , tree_word[1])
plot_random_walk(tree_word[1])

#plot_random_walk(Boltzmann_random_walk_iterative(0.2))

#for i in range(100):
#  print(Boltzmann_Sportiello_Random(len1 , len2 , Boltzmann_arbre_binaire , Boltzmann_grammaire_de_fibonacci , 0.2499 , 0.61))
"""for lam in range(1 , 10):
  for mu in range(1 , 10):
      start = start = time.mime();
      for i in range(100000):
        Y.append(sportellio_random(lam , mu))
      print("time of execution for the couple (" , lam , mu , ") : ")
      print(time.ctime(time.time() - start)[11:19])"""