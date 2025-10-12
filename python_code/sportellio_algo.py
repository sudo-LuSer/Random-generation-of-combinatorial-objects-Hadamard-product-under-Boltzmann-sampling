import math 
import numpy as np  
import random 

def sample_x(k , par):
    return np.random.geometric(p = par , size = k); 
    
def sample_y(k , par):
    return np.random.geometric(p = par , size = k);

def rejet():
    lm = 5.0
    mu = 5.0
    
    kx = np.random.poisson(lam = lm);
    ky = np.random.poisson(lam = mu);
    
    X = sample_x(kx , 0.5);
    Y = sample_y(ky , 0.5);
    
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
        continue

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

x = rejet();

print(x);