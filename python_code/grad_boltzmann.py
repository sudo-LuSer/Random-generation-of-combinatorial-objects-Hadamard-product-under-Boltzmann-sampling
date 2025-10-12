import numpy as np

def compute_expression(p, q, lam, mu):
    """Compute the expression: A(λ, μ) = (λμ/3) * exp(-λ-μ) * product."""
    product = 1.0
    for i in range(len(p)):
        term = 1 + lam * p[i] + mu * q[i] + ( (lam * p[i])**2 + (mu * q[i])**2 ) / 2
        product *= term
    return (lam * mu / 3) * np.exp(-lam - mu) * product

def gradient_descent(p, q, lr=0.01, max_iter=1000, tol=1e-6):
    """Gradient descent to optimize λ and μ."""
    S = np.sum(p * q)  # Target sum
    lam, mu = 1.0, 1.0  # Initial guess
    
    for _ in range(max_iter):
        # Compute expression and error
        A = compute_expression(p, q, lam, mu)
        error = A - S
        
        # Finite differences for gradients
        eps = 1e-5
        A_dlam = compute_expression(p, q, lam + eps, mu)
        A_dmu = compute_expression(p, q, lam, mu + eps)
        dA_dlam = (A_dlam - A) / eps
        dA_dmu = (A_dmu - A) / eps
        
        # Gradients of squared error
        df_dlam = 2 * error * dA_dlam
        df_dmu = 2 * error * dA_dmu
        
        # Update parameters
        lam_new = lam - lr * df_dlam
        mu_new = mu - lr * df_dmu
        
        # Check convergence
        if np.abs(lam_new - lam) < tol and np.abs(mu_new - mu) < tol:
            break
        lam, mu = lam_new, mu_new
    
    return lam, mu

# Example usage:
if __name__ == "__main__":
    # Example 1: Delta distributions (both peaked at n=0)
    p_delta = np.array([1.0] + [0.0] * 9)
    q_delta = np.array([1.0] + [0.0] * 9)
    lam_opt, mu_opt = gradient_descent(p_delta, q_delta)
    print(f"Delta case: λ = {lam_opt:.4f}, μ = {mu_opt:.4f}")
    
    # Example 2: Uniform distributions over 3 states
    p_uniform = np.array([1/3, 1/3, 1/3] + [0.0] * 7)
    q_uniform = np.array([1/3, 1/3, 1/3] + [0.0] * 7)
    lam_opt, mu_opt = gradient_descent(p_uniform, q_uniform)
    print(f"Uniform case: λ = {lam_opt:.4f}, μ = {mu_opt:.4f}")
    
    # Example 3: Non-overlapping distributions
    p_non = np.array([1.0] + [0.0] * 9)
    q_non = np.array([0.0, 1.0] + [0.0] * 8)
    lam_opt, mu_opt = gradient_descent(p_non, q_non)
    print(f"Non-overlapping case: λ = {lam_opt:.4f}, μ = {mu_opt:.4f}")