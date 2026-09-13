#include "model.h"
#include "weight_loader.h"

#include <iomanip>
#include <iostream>

int main() {
    std::cout << "Loading weights...\n";

    Qwen3Weights weights = load_qwen_weights("weights");
    Qwen3Model model(std::move(weights));

    // Start with ONE token.
    std::vector<int> token_ids = {1};

    std::cout << "Running forward...\n";

    Tensor logits = model.forward(token_ids);

    std::cout << "Logits shape: "
              << logits.shape[0] << " x "
              << logits.shape[1] << "\n";

    std::cout << std::setprecision(9);

    // Print first 10 logits
    for (int i = 0; i < 10; ++i) {
        std::cout << i << ": "
                  << logits.data[i]
                  << "\n";
    }

    return 0;
}
