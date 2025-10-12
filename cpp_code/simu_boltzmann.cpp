#include <bits/stdc++.h>
using namespace std; 
pair<int, double> hadamard_sampler(std::mt19937& rng, double q, 
                                        double lambda = 1.0, double mu = 1.0) {
    // Poisson distributions for token counts
    std::poisson_distribution<int> poissonA(lambda);
    std::poisson_distribution<int> poissonB(mu);
    std::geometric_distribution<int> geom(q);  // P(k) = (1-q)^k * q for k≥0

    // Frequency dictionaries
    std::unordered_map<int, int> A, B;
    
    // Generate tokens for p-process
    int N_A = poissonA(rng);
    for (int i = 0; i < N_A; ++i) {
        int x = geom(rng);
        A[x]++;
    }
    
    // Generate tokens for q-process
    int N_B = poissonB(rng);
    for (int i = 0; i < N_B; ++i) {
        int x = geom(rng);
        B[x]++;
    }

    // Build key set S
    std::set<int> S;
    for (const auto& kv : A) S.insert(kv.first);
    for (const auto& kv : B) S.insert(kv.first);

    // Allowed suppression patterns
    const std::set<std::pair<int, int> > allowed_suppression = {
        std::make_pair{0,0}, std::make_pair{0,1}, std::make_pair{1,0}, std::make_pair{0,2}, std::make_pair{2,0}
    };
    
    // Precompute invalid atoms
    std::vector<int> invalid_y;
    for (int y : S) {
        int ay = A.count(y) ? A[y] : 0;
        int by = B.count(y) ? B[y] : 0;
        if (!allowed_suppression.count(std::make_pair{ay , by})) {
            invalid_y.push_back(y);
        }
    }

    // Reservoir sampling variables
    double total_weight = 0.0;
    int selected_x = -1;  // -1 indicates no valid sample
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);

    // Process each atom
    for (int x : S) {
        int a = A.count(x) ? A[x] : 0;
        int b = B.count(x) ? B[x] : 0;
        
        // Determine pattern weight
        double w_x = 0.0;
        if (a == 1 && b == 1)        w_x = 1.0/3.0;
        else if (a == 2 && b == 1)   w_x = 2.0/3.0;
        else if (a == 1 && b == 2)   w_x = 2.0/3.0;
        else if (a == 3 && b == 1)   w_x = 1.0;
        else if (a == 1 && b == 3)   w_x = 1.0;
        
        if (w_x == 0.0) continue;
        
        // Check suppression conditions
        bool valid = invalid_y.empty() || 
                    (invalid_y.size() == 1 && invalid_y[0] == x);
        if (!valid) continue;
        
        // Reservoir update
        total_weight += w_x;
        double u = uniform01(rng) * total_weight;
        if (u < w_x) {
            selected_x = x;
        }
    }
    
    return {selected_x, total_weight};
}

// Theoretical distribution for verification
double geometric_hadamard(double q, int x) {
    double base = (1 - q) * (1 - q);
    double norm = 1.0 / (1 - base);  // Sum of geometric series
    return norm * std::pow(base, x) * q * q;
}

int main() {
    mt19937 rng(std::random_device{}());
    double q = 0.4;
    const int n_samples = 10000;
    
    // Collect samples
    vector<int> samples;
    for (int i = 0; i < n_samples; ) {
        auto [x, wt] = hadamard_sampler(rng, q);
        if (x != -1) {
            samples.push_back(x);
            ++i;
        }
    }
    
    // Compute empirical distribution
    unordered_map<int, int> counts;
    int max_x = 0;
    for (int x : samples) {
        counts[x]++;
        if (x > max_x) max_x = x;
    }
    
    // Output results
    cout << "x\tEmpirical\tTheoretical\n";
    for (int x = 0; x <= max_x; ++x) {
        double empirical = counts.count(x) ? counts[x] / static_cast<double>(n_samples) : 0.0;
        double theoretical = geometric_hadamard(q, x);
        std::cout << x << "\t" << empirical << "\t\t" << theoretical << "\n";
    }
    
    return 0;
}