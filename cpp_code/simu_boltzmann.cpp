#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct FrequencyPair {
    int count_a;
    int count_b;
};

double candidate_acceptance_probability(const FrequencyPair& frequency) {
    if (frequency.count_a == 1 && frequency.count_b == 1) {
        return 1.0 / 3.0;
    }
    if ((frequency.count_a == 1 && frequency.count_b == 2) ||
        (frequency.count_a == 2 && frequency.count_b == 1)) {
        return 2.0 / 3.0;
    }
    if ((frequency.count_a == 3 && frequency.count_b == 1) ||
        (frequency.count_a == 1 && frequency.count_b == 3)) {
        return 1.0;
    }
    return 0.0;
}

bool is_suppression_pattern(const FrequencyPair& frequency) {
    return (frequency.count_a == 0 && frequency.count_b == 0) ||
           (frequency.count_a == 0 && frequency.count_b == 1) ||
           (frequency.count_a == 1 && frequency.count_b == 0) ||
           (frequency.count_a == 0 && frequency.count_b == 2) ||
           (frequency.count_a == 2 && frequency.count_b == 0);
}

// One Poissonized Sportiello attempt for two geometric size distributions.
// std::geometric_distribution returns the number of failures before success,
// so its support is {0, 1, 2, ...}, matching the shifted geometric law.
std::optional<int> hadamard_sampler_attempt(
    std::mt19937_64& rng,
    double q,
    double lambda,
    double mu
) {
    std::poisson_distribution<int> poisson_a(lambda);
    std::poisson_distribution<int> poisson_b(mu);
    std::geometric_distribution<int> geometric(q);
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);

    std::unordered_map<int, int> frequencies_a;
    std::unordered_map<int, int> frequencies_b;

    const int count_a = poisson_a(rng);
    const int count_b = poisson_b(rng);

    for (int i = 0; i < count_a; ++i) {
        ++frequencies_a[geometric(rng)];
    }
    for (int i = 0; i < count_b; ++i) {
        ++frequencies_b[geometric(rng)];
    }

    std::vector<int> support;
    support.reserve(frequencies_a.size() + frequencies_b.size());
    for (const auto& entry : frequencies_a) {
        support.push_back(entry.first);
    }
    for (const auto& entry : frequencies_b) {
        support.push_back(entry.first);
    }
    std::sort(support.begin(), support.end());
    support.erase(std::unique(support.begin(), support.end()), support.end());

    std::optional<int> candidate;
    double candidate_weight = 0.0;

    for (const int size : support) {
        const auto it_a = frequencies_a.find(size);
        const auto it_b = frequencies_b.find(size);
        const FrequencyPair frequency{
            it_a == frequencies_a.end() ? 0 : it_a->second,
            it_b == frequencies_b.end() ? 0 : it_b->second
        };

        const double weight = candidate_acceptance_probability(frequency);
        if (weight > 0.0) {
            if (candidate.has_value()) {
                return std::nullopt;
            }
            candidate = size;
            candidate_weight = weight;
        }
    }

    if (!candidate.has_value()) {
        return std::nullopt;
    }

    for (const int size : support) {
        if (size == *candidate) {
            continue;
        }

        const auto it_a = frequencies_a.find(size);
        const auto it_b = frequencies_b.find(size);
        const FrequencyPair frequency{
            it_a == frequencies_a.end() ? 0 : it_a->second,
            it_b == frequencies_b.end() ? 0 : it_b->second
        };
        if (!is_suppression_pattern(frequency)) {
            return std::nullopt;
        }
    }

    if (uniform01(rng) >= candidate_weight) {
        return std::nullopt;
    }

    return candidate;
}

double geometric_hadamard_probability(double q, int size) {
    const double ratio = (1.0 - q) * (1.0 - q);
    const double normalizer = 1.0 - ratio;
    return (q * q / normalizer) * std::pow(ratio, size);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int sample_count = argc > 1 ? std::stoi(argv[1]) : 10000;
        const std::uint64_t seed =
            argc > 2 ? std::stoull(argv[2]) : std::uint64_t{2025};
        const double q = argc > 3 ? std::stod(argv[3]) : 0.4;
        const double lambda = argc > 4 ? std::stod(argv[4]) : 5.0;
        const double mu = argc > 5 ? std::stod(argv[5]) : 5.0;

        if (sample_count <= 0) {
            throw std::invalid_argument("sample_count must be positive.");
        }
        if (!std::isfinite(q) || q <= 0.0 || q > 1.0) {
            throw std::invalid_argument("q must satisfy 0 < q <= 1.");
        }
        if (!std::isfinite(lambda) || lambda <= 0.0 ||
            !std::isfinite(mu) || mu <= 0.0) {
            throw std::invalid_argument("lambda and mu must be finite and positive.");
        }

        std::mt19937_64 rng(seed);
        std::vector<int> samples;
        samples.reserve(static_cast<std::size_t>(sample_count));

        std::uint64_t attempts = 0;
        const std::uint64_t max_attempts =
            static_cast<std::uint64_t>(sample_count) * 100000ULL;

        while (static_cast<int>(samples.size()) < sample_count &&
               attempts < max_attempts) {
            ++attempts;
            const auto result =
                hadamard_sampler_attempt(rng, q, lambda, mu);
            if (result.has_value()) {
                samples.push_back(*result);
            }
        }

        if (static_cast<int>(samples.size()) != sample_count) {
            throw std::runtime_error(
                "Sampling limit reached before collecting the requested number "
                "of accepted samples. Try different lambda and mu values."
            );
        }

        const int max_size = *std::max_element(samples.begin(), samples.end());
        std::vector<int> frequencies(static_cast<std::size_t>(max_size) + 1U, 0);
        for (const int size : samples) {
            ++frequencies[static_cast<std::size_t>(size)];
        }

        std::cout << "Sportiello Hadamard sampler: geometric / geometric\n"
                  << "samples=" << sample_count
                  << ", seed=" << seed
                  << ", q=" << q
                  << ", lambda=" << lambda
                  << ", mu=" << mu << "\n"
                  << "attempts=" << attempts
                  << ", empirical acceptance rate="
                  << std::setprecision(8)
                  << static_cast<double>(sample_count) /
                         static_cast<double>(attempts)
                  << "\n\n";

        std::cout << "size\tempirical\ttheoretical\n";
        for (int size = 0; size <= max_size; ++size) {
            const double empirical =
                static_cast<double>(frequencies[static_cast<std::size_t>(size)]) /
                static_cast<double>(sample_count);
            const double theoretical =
                geometric_hadamard_probability(q, size);
            std::cout << size << '\t' << empirical << '\t' << theoretical << '\n';
        }

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        std::cerr << "Usage: " << argv[0]
                  << " [sample_count] [seed] [q] [lambda] [mu]\n";
        return EXIT_FAILURE;
    }
}
